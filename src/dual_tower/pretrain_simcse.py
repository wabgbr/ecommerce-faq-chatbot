# -*- coding: utf-8 -*-
"""
SimCSE 无监督预训练：同一句过两次 dropout 作正样本，批内其他句作负样本
（Gao et al., EMNLP 2021，dropout 数据增强版）

用途：在 4 万句领域语料上继续训练 rbt6，得到更好的中文句表示起点，
再进入监督对比微调（train_dual_tower.py --init-checkpoint）。

用法（Python 3.12，项目根目录）：
  py -3.12 -m src.dual_tower.pretrain_simcse --corpus data/processed/simcse_corpus.jsonl \
      --out models/rbt6_simcse.pt
"""
import argparse
import json
import os
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass


class TextDS(Dataset):
    def __init__(self, path):
        self.texts = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    self.texts.append(json.loads(line))

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, i):
        return self.texts[i]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="data/processed/simcse_corpus.jsonl")
    ap.add_argument("--backbone", default="hfl/rbt6")
    ap.add_argument("--out", default="models/rbt6_simcse.pt")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--max-len", type=int, default=48)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--tau", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--hf-endpoint", default="https://hf-mirror.com")
    ap.add_argument("--max-steps", type=int, default=0, help=">0 冒烟测试")
    args = ap.parse_args()

    if args.hf_endpoint:
        os.environ["HF_ENDPOINT"] = args.hf_endpoint
    torch.manual_seed(args.seed)

    from transformers import AutoModel, AutoTokenizer
    print("加载编码器:", args.backbone)
    tok = AutoTokenizer.from_pretrained(args.backbone)
    bert = AutoModel.from_pretrained(args.backbone)

    ds = TextDS(args.corpus)
    print("语料句数:", len(ds))

    def collate(batch):
        enc = tok(batch, padding=True, truncation=True, max_length=args.max_len,
                  return_tensors="pt")
        return enc

    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate)

    opt = torch.optim.AdamW(bert.parameters(), lr=args.lr)
    total = len(loader) * args.epochs
    warmup = int(total * 0.05)

    def lr_fn(step):
        if step < warmup:
            return step / max(1, warmup)
        return max(0.0, 1 - (step - warmup) / max(1, total - warmup))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)

    print("SimCSE 预训练（epochs={}, batch={}, tau={}）".format(args.epochs, args.batch_size, args.tau))
    step = 0
    for epoch in range(1, args.epochs + 1):
        bert.train()
        run_loss, nb = 0.0, 0
        for enc in loader:
            ids = enc["input_ids"]
            mask = enc["attention_mask"]
            # 两次独立 dropout 前向 = 同一句的两个视角
            h1 = bert(ids, attention_mask=mask).last_hidden_state
            h2 = bert(ids, attention_mask=mask).last_hidden_state
            v1 = F.normalize((h1 * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp(min=1), dim=-1)
            v2 = F.normalize((h2 * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp(min=1), dim=-1)
            logits = v1 @ v2.T / args.tau  # [B, B]，对角线为正
            labels = torch.arange(ids.shape[0])
            loss = F.cross_entropy(logits, labels)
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

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"bert": bert.state_dict(), "backbone": args.backbone,
                "max_len": args.max_len}, out)
    print("已保存:", out.resolve())


if __name__ == "__main__":
    main()
