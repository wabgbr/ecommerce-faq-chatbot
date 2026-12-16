# -*- coding: utf-8 -*-
"""
主模型：BERT 双塔（共享编码器）对比学习，FAQ 检索

结构：
  问题/库条目共用同一个 BERT 编码器（双塔共享权重），mean-pooling 或 CLS 取句向量，
  可选加一层投影，L2 归一化后余弦相似度检索。

训练：
  - 正样本：模板增强训练对（train_pairs）+ 挖掘的硬正样本（hard_pos_pairs，仅训练分割）
  - 负样本：批内其他正样本（in-batch negatives）+ 每个查询采 1 条挖掘的硬负样本
    （hard_neg_pairs 中与该查询问法相似、答案不同的库条目，仅训练分割）
  - 损失：InfoNCE（温度 τ 的交叉熵）

评估（与两个基线完全同口径）：
  对 3000 条标准库检索排序，Recall@k / MRR / Acc@1，报告 valid/test/hard 三套指标；
  按 valid MRR 存最优 checkpoint。

用法（本机 CPU 或服务器 GPU 均可，自动探测；项目根目录）：
  python -m src.dual_tower.train_dual_tower --data data/processed --results results
"""
import argparse
import json
import os
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from ..eval.utils import compute_metrics, load_jsonl

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass


# ---------------- 模型 ----------------

class DualTower(nn.Module):
    def __init__(self, backbone, pool="mean", proj_dim=0, grad_checkpoint=False):
        super().__init__()
        from transformers import AutoModel
        self.bert = AutoModel.from_pretrained(backbone)
        if grad_checkpoint:
            self.bert.gradient_checkpointing_enable()
        self.pool = pool
        self.proj = (nn.Sequential(nn.Linear(self.bert.config.hidden_size, proj_dim),
                                   nn.Tanh()) if proj_dim else None)

    def encode(self, input_ids, mask):
        out = self.bert(input_ids, attention_mask=mask)
        h = out.last_hidden_state  # [B, L, d]
        if self.pool == "mean":
            v = (h * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp(min=1)
        elif self.pool == "cls":
            v = h[:, 0]
        else:
            raise ValueError(self.pool)
        if self.proj is not None:
            v = self.proj(v)
        return F.normalize(v, dim=-1)


# ---------------- 数据 ----------------

def rebuild_splits(base):
    """从产物反推 70/15/15 分割（按 qid），避免改动 preprocess。"""
    valid_qids = {q["qid"] for q in load_jsonl(base / "valid_queries.jsonl")}
    test_qids = {q["qid"] for q in load_jsonl(base / "test_queries.jsonl")}
    all_qids = {b["id"] for b in load_jsonl(base / "faq_bank.jsonl")}
    train_qids = all_qids - valid_qids - test_qids
    return train_qids, valid_qids, test_qids


def load_train_data(base, train_qids):
    """训练正样本对 + 按查询组织的硬负样本。只取训练分割，防泄漏。"""
    question_of = {b["id"]: b["question"] for b in load_jsonl(base / "faq_bank.jsonl")}
    valid_test_queries = {q["query"] for q in load_jsonl(base / "valid_queries.jsonl")}
    valid_test_queries |= {q["query"] for q in load_jsonl(base / "test_queries.jsonl")}
    valid_test_queries |= {q["query"] for q in load_jsonl(base / "hard_test_queries.jsonl")}

    pos_pairs = []  # (query, pos_question)
    seen = set()
    # 正样本来源：模板增强 + 挖掘改写对（原口径 + 宽口径）+ 同义词替换
    sources = ["train_pairs.jsonl", "hard_pos_pairs.jsonl"]
    if (base / "hard_pos_pairs_wide.jsonl").exists():
        sources.append("hard_pos_pairs_wide.jsonl")
    if (base / "augment_synonym_pairs.jsonl").exists():
        sources.append("augment_synonym_pairs.jsonl")
    for src in sources:
        for p in load_jsonl(base / src):
            if p["qid"] not in train_qids:
                continue
            if p["query"] in valid_test_queries:
                continue
            if (p["query"], p["qid"]) not in seen:
                seen.add((p["query"], p["qid"]))
                pos_pairs.append((p["query"], question_of[p["qid"]]))

    # 硬负样本：query -> [负样本问题]（问法相似、答案不同）
    hard_neg = defaultdict(list)
    hn_file = base / "hard_neg_train.jsonl"  # 逐查询挖掘（覆盖所有训练查询）
    if hn_file.exists():
        for p in load_jsonl(hn_file):
            if p["qid"] in train_qids:
                hard_neg[p["query"]] = [question_of[n["qid"]] for n in p["negs"]]
    else:  # 无逐查询硬负文件（旧版两两挖掘文件已移除）：退回仅批内负样本
        print("  未找到 hard_neg_train.jsonl，训练退化为仅批内负样本")

    # 仅保留出现在正样本对里的查询的硬负列表
    hard_neg = {q: hard_neg[q] for q, _ in pos_pairs if hard_neg.get(q)}
    return pos_pairs, hard_neg


class PairDataset(Dataset):
    """(query, positive, [hard_negatives]) 批采样。"""

    def __init__(self, pos_pairs, hard_neg, n_hard_neg=1, rng=None):
        self.pos = pos_pairs
        self.hard_neg = hard_neg
        self.n_hard_neg = n_hard_neg
        self.rng = rng or random.Random(42)

    def __len__(self):
        return len(self.pos)

    def __getitem__(self, i):
        q, p = self.pos[i]
        hs = self.hard_neg.get(q, [])
        if hs and self.n_hard_neg:
            negs = self.rng.sample(hs, min(self.n_hard_neg, len(hs)))
        else:
            negs = []
        return {"q": q, "p": p, "negs": negs}


def collate(batch, tok, max_len, n_hard_neg):
    qs = [b["q"] for b in batch]
    ps = [b["p"] for b in batch]
    # 负侧文本：先放各行正样本（批内负），再追加每行最多 n_hard_neg 条硬负；
    # labels[i] 指向第 i 行正样本在负侧的位置（对角线）
    neg_texts, labels = [], []
    for i, b in enumerate(batch):
        neg_texts.append(b["p"])
        labels.append(len(neg_texts) - 1)
        for t in b["negs"][:n_hard_neg]:
            neg_texts.append(t)
    ids = tok(qs, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
    nid = tok(neg_texts, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
    return ids, nid, torch.tensor(labels)


# ---------------- 训练 ----------------

@torch.no_grad()
def evaluate(model, tok, bank, split_files, device, batch_size, max_len):
    question_of = {b["id"]: b["question"] for b in bank}
    answer_of = {b["id"]: b["answer"] for b in bank}
    bank_texts = [b["question"] for b in bank]
    ids = [b["id"] for b in bank]
    X = encode_all(model, tok, bank_texts, device, batch_size, max_len)
    out = {}
    for split, qpath in split_files:
        queries = load_jsonl(qpath)
        qs = [q["query"] for q in queries]
        gold = [set(q["gold"]) if "gold" in q
                else {b["id"] for b in bank if b["answer"] == answer_of.get(q["qid"])}
                for q in queries]
        Xq = encode_all(model, tok, qs, device, batch_size, max_len)
        sim = (Xq @ X.T).cpu().numpy()
        order = [[ids[j] for j in row.argsort()[::-1]] for row in sim]
        out[split] = compute_metrics(order, gold)
    return out


@torch.no_grad()
def encode_all(model, tok, texts, device, batch_size, max_len):
    model.eval()
    outs = []
    for i in range(0, len(texts), batch_size):
        chunk = texts[i:i + batch_size]
        enc = tok(chunk, padding=True, truncation=True, max_length=max_len,
                  return_tensors="pt")
        v = model.encode(enc["input_ids"].to(device), enc["attention_mask"].to(device))
        outs.append(v.cpu())
    return torch.cat(outs, dim=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--results", default="results")
    ap.add_argument("--backbone", default="hfl/rbt6",
                    help="本机 CPU 用 hfl/rbt6（6 层）；GPU 可换 hfl/chinese-roberta-wwm-ext")
    ap.add_argument("--hf-endpoint", default="https://hf-mirror.com",
                    help="HF 镜像地址，留空 '' 用官方源")
    ap.add_argument("--init-checkpoint", default="",
                    help="预训练权重（如 SimCSE 产物 rbt6_simcse.pt），训练前载入编码器")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--warmup-ratio", type=float, default=0.1)
    ap.add_argument("--tau", type=float, default=0.05)
    ap.add_argument("--pool", choices=["mean", "cls"], default="mean")
    ap.add_argument("--proj-dim", type=int, default=0, help="0=不加投影层")
    ap.add_argument("--max-len", type=int, default=32)
    ap.add_argument("--n-hard-neg", type=int, default=2, help="每查询采几条硬负样本，0=关")
    ap.add_argument("--eval-every", type=int, default=1, help="每 N 个 epoch 评估一次")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--max-steps", type=int, default=0, help=">0 时冒烟测试：只跑几步不评估")
    ap.add_argument("--out", default="dual_tower_metrics.json")
    ap.add_argument("--ckpt", default="models/dual_tower_best.pt")
    args = ap.parse_args()

    if args.hf_endpoint:
        os.environ["HF_ENDPOINT"] = args.hf_endpoint

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    print("设备:", device)

    base = Path(args.data)
    print("[1/5] 准备数据")
    train_qids, _, _ = rebuild_splits(base)
    pos_pairs, hard_neg = load_train_data(base, train_qids)
    print("  训练正样本对: {}（其中查询带硬负样本的 {} 个）".format(
        len(pos_pairs), len(hard_neg)))

    print("[2/5] 加载编码器:", args.backbone)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.backbone)
    model = DualTower(args.backbone, pool=args.pool, proj_dim=args.proj_dim).to(device)
    if args.init_checkpoint:
        ck = torch.load(args.init_checkpoint, map_location="cpu", weights_only=False)
        miss, unexp = model.bert.load_state_dict(ck["bert"], strict=False)
        print("  载入预训练权重:", args.init_checkpoint,
              "| missing {} unexpected {}".format(len(miss), len(unexp)))
    n_params = sum(p.numel() for p in model.parameters())
    print("  参数量: {:.1f}M".format(n_params / 1e6))

    ds = PairDataset(pos_pairs, hard_neg, n_hard_neg=args.n_hard_neg,
                     rng=random.Random(args.seed))
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                        collate_fn=lambda b: collate(b, tok, args.max_len, args.n_hard_neg))

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    total_steps = len(loader) * args.epochs
    warmup = int(total_steps * args.warmup_ratio)

    def lr_lambda(step):
        if step < warmup:
            return step / max(1, warmup)
        return max(0.0, 1 - (step - warmup) / max(1, total_steps - warmup))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    bank = load_jsonl(base / "faq_bank.jsonl")
    split_files = [(n, base / f) for n, f in
                   (("valid", "valid_queries.jsonl"), ("test", "test_queries.jsonl"),
                    ("hard", "hard_test_queries.jsonl"))]

    print("[3/5] 训练开始（epochs={}, batch={}, tau={}, pool={}, hard_neg={}）".format(
        args.epochs, args.batch_size, args.tau, args.pool, args.n_hard_neg))
    history = []
    best_valid_mrr, step = -1.0, 0
    ckpt_dir = Path(args.ckpt).parent
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss, nb = 0.0, 0
        for q_enc, n_enc, labels in loader:
            ids_q = q_enc["input_ids"].to(device)
            mask_q = q_enc["attention_mask"].to(device)
            ids_n = n_enc["input_ids"].to(device)
            mask_n = n_enc["attention_mask"].to(device)

            vq = model.encode(ids_q, mask_q)              # [B, d]
            vn = model.encode(ids_n, mask_n)              # [B+Σn_neg, d]
            # 负侧 = 各行正样本(批内负) + 每行硬负样本；labels 对角线
            logits = vq @ vn.T / args.tau                 # [B, B+Σn_neg]
            loss = F.cross_entropy(logits, labels.to(device))

            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            epoch_loss += loss.item()
            nb += 1
            step += 1
            if args.max_steps and step >= args.max_steps:
                print("  冒烟测试结束（--max-steps={}）".format(args.max_steps))
                return
            if nb % 50 == 0:
                print("    step {} loss {:.4f}".format(step, epoch_loss / nb))

        avg_loss = epoch_loss / max(1, nb)
        print("  epoch {}/{} 完成，平均 loss {:.4f}".format(epoch, args.epochs, avg_loss))

        if args.eval_every and epoch % args.eval_every == 0:
            m = evaluate(model, tok, bank, split_files, device, args.batch_size, args.max_len)
            m["epoch"] = epoch
            m["train_loss"] = avg_loss
            history.append(m)
            print("    [eval] valid {0} | test {1} | hard {2}".format(
                {k: round(v, 3) for k, v in m["valid"].items()},
                {k: round(v, 3) for k, v in m["test"].items()},
                {k: round(v, 3) for k, v in m["hard"].items()}))
            if m["valid"]["mrr"] > best_valid_mrr:
                best_valid_mrr = m["valid"]["mrr"]
                torch.save({"model": model.state_dict(),
                            "args": vars(args),
                            "best_valid_mrr": best_valid_mrr}, args.ckpt)
                print("    已存最优 checkpoint（valid MRR {:.4f}）→ {}".format(
                    best_valid_mrr, args.ckpt))

    outdir = Path(args.results)
    outdir.mkdir(parents=True, exist_ok=True)
    outfile = outdir / args.out
    outfile.write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
    print("已保存:", outfile.resolve(), "| 最优 valid MRR {:.4f}".format(best_valid_mrr))


if __name__ == "__main__":
    main()
