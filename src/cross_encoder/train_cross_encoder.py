# -*- coding: utf-8 -*-
"""
交叉编码器精排：query 与候选条目拼接后全注意力交互打分

架构：TF-IDF 粗召回 top-K → 交叉编码器对 K 个候选打分重排
模型：rbt6 + 二分类头，输入 [CLS] query [SEP] 条目问题 [SEP]
训练：正样本对 + 每查询 3 条 TF-IDF 强负样本（动态重采样），二分类交叉熵
评估：三测试集，严格/语义双口径；每 epoch 后评估，按 valid MRR 存最优

用法（Python 3.12，项目根目录）：
  py -3.12 -m src.cross_encoder.train_cross_encoder --epochs 5 --batch-size 32
"""
import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from ..eval.utils import compute_metrics, load_jsonl

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

TH = 0.30  # 语义 gold 阈值


class CrossEncoder(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        from transformers import AutoModel
        self.bert = AutoModel.from_pretrained(backbone)
        self.head = nn.Linear(self.bert.config.hidden_size, 1)

    def score(self, input_ids, mask):
        out = self.bert(input_ids, attention_mask=mask)
        return self.head(out.last_hidden_state[:, 0]).squeeze(-1)


class CEDS(Dataset):
    """(query, pos 条目问题) 正例 + (query, neg 条目问题) 负例。"""

    def __init__(self, rows, question_of, n_neg, rng):
        self.items = [(r["query"], r["pos_qid"]) for r in rows]
        self.question_of = question_of
        self.neg_lists = {r["query"]: r["neg_qids"] for r in rows}
        self.n_neg = n_neg
        self.rng = rng

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        q, pos = self.items[i]
        negs = self.neg_lists.get(q, [])
        if negs:
            negs = self.rng.sample(negs, min(self.n_neg, len(negs)))
        out = [(q, self.question_of[pos], 1.0)]
        for n in negs:
            out.append((q, self.question_of[n], 0.0))
        return out


def collate(batch, tok, max_len):
    flat = [x for b in batch for x in b]
    pairs = [[q, d] for q, d, _ in flat]
    labels = torch.tensor([x[2] for x in flat])
    enc = tok(pairs, padding=True, truncation=True, max_length=max_len,
              return_tensors="pt")
    return enc, labels


def eval_ce(model, tok, bank, qpath, vec, Xt, device, top_k, batch, max_len):
    """TF-IDF 召回 top-K → 交叉编码器重排。返回 (order, golds_exact, golds_sem)。"""
    ids = [b["id"] for b in bank]
    bank_qs = [b["question"] for b in bank]
    answer_of = {b["id"]: b["answer"] for b in bank}
    queries = load_jsonl(qpath)
    qtexts = [q["query"] for q in queries]
    sim_t = cosine_similarity(vec.transform(qtexts), Xt)
    golds_exact, golds_sem = [], []
    for q in queries:
        g = set(q["gold"]) if "gold" in q else {b["id"] for b in bank if b["answer"] == answer_of.get(q["qid"])}
        golds_exact.append(g)
        golds_sem.append(expand_sem(g, bank))
    order = []
    with torch.no_grad():
        for i, q in enumerate(qtexts):
            cand_idx = sim_t[i].argsort()[::-1][:top_k]
            cand_qs = [bank_qs[j] for j in cand_idx]
            scores = []
            for s in range(0, len(cand_qs), batch):
                chunk = cand_qs[s:s + batch]
                enc = tok([[q, c] for c in chunk], padding=True, truncation=True,
                          max_length=max_len, return_tensors="pt")
                scores.append(model.score(enc["input_ids"].to(device),
                                          enc["attention_mask"].to(device)).cpu())
            scores = torch.cat(scores)
            order.append([ids[cand_idx[j]] for j in scores.argsort(descending=True)])
    return order, golds_exact, golds_sem


def expand_sem(gold, bank):
    """语义 gold：与 gold 答案相似度 ≥TH 的条目也算对（预计算矩阵）。"""
    out = set(gold)
    for gid in gold:
        out |= sem_neighbors.get(gid, set())
    return out


sem_neighbors = {}  # gold_id -> {near ids}（主流程里填充）


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--results", default="results")
    ap.add_argument("--backbone", default="hfl/rbt6")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--warmup-ratio", type=float, default=0.1)
    ap.add_argument("--max-len", type=int, default=48)
    ap.add_argument("--n-neg", type=int, default=3)
    ap.add_argument("--top-k", type=int, default=50, help="评估时粗召回候选数")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--hf-endpoint", default="https://hf-mirror.com")
    ap.add_argument("--max-steps", type=int, default=0, help=">0 冒烟测试")
    ap.add_argument("--out", default="ce_metrics.json")
    ap.add_argument("--ckpt", default="models/cross_encoder_best.pt")
    ap.add_argument("--eval-only", action="store_true", help="只评估已有 checkpoint，不训练")
    args = ap.parse_args()

    if args.hf_endpoint:
        os.environ["HF_ENDPOINT"] = args.hf_endpoint
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cpu"
    base = Path(args.data)

    bank = load_jsonl(base / "faq_bank.jsonl")
    ids = [b["id"] for b in bank]
    bank_qs = [b["question"] for b in bank]
    bank_ans = [b["answer"] for b in bank]
    question_of = {b["id"]: b["question"] for b in bank}

    # 语义 gold 邻居矩阵
    global sem_neighbors
    vec_a = TfidfVectorizer(analyzer="char", ngram_range=(1, 3), sublinear_tf=True)
    Sa = cosine_similarity(vec_a.fit_transform(bank_ans))
    for i, gid in enumerate(ids):
        sem_neighbors[gid] = {ids[j] for j in range(len(ids)) if Sa[i][j] >= TH}

    # TF-IDF 粗召回器
    vec = TfidfVectorizer(analyzer="char", ngram_range=(1, 3), sublinear_tf=True)
    Xt = vec.fit_transform(bank_qs)

    print("[1/3] 训练数据")
    rows = load_jsonl(base / "ce_train.jsonl")
    print("  训练查询: {}".format(len(rows)))

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.backbone)
    model = CrossEncoder(args.backbone)
    print("  交叉编码器参数量: {:.1f}M".format(sum(p.numel() for p in model.parameters()) / 1e6))

    import random
    ds = CEDS(rows, question_of, args.n_neg, random.Random(args.seed))
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                        collate_fn=lambda b: collate(b, tok, args.max_len))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    total = len(loader) * args.epochs
    warmup = int(total * args.warmup_ratio)

    def lr_fn(step):
        if step < warmup:
            return step / max(1, warmup)
        return max(0.0, 1 - (step - warmup) / max(1, total - warmup))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)
    loss_fn = nn.BCEWithLogitsLoss()

    split_files = [(n, base / f) for n, f in
                   (("valid", "valid_queries.jsonl"), ("test", "test_queries.jsonl"),
                    ("hard", "hard_test_queries.jsonl"))]

    if args.eval_only:
        state = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        model.eval()
        print("[eval-only] 已载入 {} (best_valid_mrr={:.4f})".format(
            args.ckpt, state.get("best_valid_mrr", -1)))
        history = []
        for name, qpath in split_files:
            order, g_ex, g_sem = eval_ce(model, tok, bank, qpath, vec, Xt, device,
                                         args.top_k, args.batch_size, args.max_len)
            e = compute_metrics(order, g_ex)
            s = compute_metrics(order, g_sem)
            history.append({"split": name, "exact": e, "sem": s})
            print("    [{0}] 严格 R@1={1:.3f} R@5={2:.3f} MRR={3:.3f} | 语义 R@1={4:.3f} R@5={5:.3f} MRR={6:.3f}".format(
                name, e["recall@1"], e["recall@5"], e["mrr"],
                s["recall@1"], s["recall@5"], s["mrr"]))
        outdir = Path(args.results)
        outdir.mkdir(parents=True, exist_ok=True)
        outfile = outdir / args.out
        outfile.write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
        print("已保存:", outfile.resolve())
        return

    print("[2/3] 训练（epochs={}, batch={}, n_neg={}）".format(args.epochs, args.batch_size, args.n_neg))
    step, best_valid = 0, -1
    ckpt_dir = Path(args.ckpt).parent
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        run_loss, nb = 0.0, 0
        for enc, labels in loader:
            scores = model.score(enc["input_ids"].to(device), enc["attention_mask"].to(device))
            loss = loss_fn(scores, labels.to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            run_loss += loss.item()
            nb += 1
            step += 1
            if args.max_steps and step >= args.max_steps:
                print("  冒烟测试结束")
                return
            if nb % 50 == 0:
                print("    step {} loss {:.4f}".format(step, run_loss / nb))
        print("  epoch {}/{} loss {:.4f}".format(epoch, args.epochs, run_loss / max(1, nb)))

        model.eval()
        m_exact, m_sem = {}, {}
        for name, qpath in split_files:
            order, g_ex, g_sem = eval_ce(model, tok, bank, qpath, vec, Xt, device,
                                         args.top_k, args.batch_size, args.max_len)
            e = compute_metrics(order, g_ex)
            s = compute_metrics(order, g_sem)
            m_exact[name], m_sem[name] = e, s
            print("    [{0}] 严格 R@1={1:.3f} MRR={2:.3f} | 语义 R@1={3:.3f} MRR={4:.3f}".format(
                name, e["recall@1"], e["mrr"], s["recall@1"], s["mrr"]))
        history.append({"epoch": epoch, "train_loss": run_loss / max(1, nb),
                        "exact": m_exact, "sem": m_sem})
        if m_exact["valid"]["mrr"] > best_valid:
            best_valid = m_exact["valid"]["mrr"]
            torch.save({"model": model.state_dict(), "args": vars(args),
                        "best_valid_mrr": best_valid}, args.ckpt)
            print("    已存最优（valid MRR {:.4f}）→ {}".format(best_valid, args.ckpt))

        # 每 epoch 存一份 checkpoint + 落盘历史，防进程中断丢结果
        torch.save({"model": model.state_dict(), "args": vars(args),
                    "epoch": epoch, "best_valid_mrr": best_valid},
                   Path(args.ckpt).parent / "cross_encoder_epoch{}.pt".format(epoch))
        outdir = Path(args.results)
        outdir.mkdir(parents=True, exist_ok=True)
        outfile = outdir / args.out
        outfile.write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
        print("    历史已存:", outfile.resolve())


if __name__ == "__main__":
    main()
