# -*- coding: utf-8 -*-
"""
两阶段检索评估：TF-IDF 粗召回 top-K → 双塔语义重排

口径与基线一致（Recall@k / MRR / Acc@1），额外报告：
  - 精确 gold（与基线同口径）
  - 语义 gold：top 条目答案与 gold 答案相似度 ≥TH 也算对（TH 可配）

用法（Python 3.12，项目根目录）：
  py -3.12 -m src.eval.eval_two_stage --ckpt models/dual_tower_best_v3.pt --out two_stage_v3.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .utils import compute_metrics, load_jsonl

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--results", default="results")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--top-k", type=int, default=50, help="粗召回候选数")
    ap.add_argument("--sem-th", type=float, default=0.30, help="语义 gold 答案相似度阈值")
    ap.add_argument("--batch", type=int, default=64)
    args = ap.parse_args()

    base = Path(args.data)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    from ..demo import load_model, encode
    model, targs = load_model(args.ckpt, device)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(targs["backbone"])

    bank = load_jsonl(base / "faq_bank.jsonl")
    ids = [b["id"] for b in bank]
    bank_qs = [b["question"] for b in bank]
    bank_ans = [b["answer"] for b in bank]
    answer_of = {b["id"]: b["answer"] for b in bank}

    print("编码标准库…")
    X = encode(model, tok, bank_qs, device, args.batch, targs["max_len"]).numpy()
    vec = TfidfVectorizer(analyzer="char", ngram_range=(1, 3), sublinear_tf=True)
    Xt = vec.fit_transform(bank_qs)
    # 答案相似度（语义 gold 用）
    vec_a = TfidfVectorizer(analyzer="char", ngram_range=(1, 3), sublinear_tf=True)
    Sa = cosine_similarity(vec_a.fit_transform(bank_ans))
    id_of = {i: j for j, i in enumerate(ids)}

    def load(qpath):
        qs = load_jsonl(qpath)
        return ([q["query"] for q in qs],
                [set(q["gold"]) if "gold" in q
                 else {b["id"] for b in bank if b["answer"] == answer_of.get(q["qid"])}
                 for q in qs])

    results = {}
    for split, fname in (("valid", "valid_queries.jsonl"), ("test", "test_queries.jsonl"),
                         ("hard", "hard_test_queries.jsonl")):
        qs, golds = load(base / fname)
        Xq = encode(model, tok, qs, device, args.batch, targs["max_len"]).numpy()
        sim_t = cosine_similarity(vec.transform(qs), Xt)  # TF-IDF 粗召回
        K = args.top_k
        cand = [row.argsort()[::-1][:K] for row in sim_t]
        order = []
        for i, c in enumerate(cand):
            sub = X[c]  # [K, d]
            s = Xq[i] @ sub.T
            order.append([ids[c[j]] for j in s.argsort()[::-1]])
        m = compute_metrics(order, golds)
        results[split] = m
        print("[{0}] two-stage K={1} n={2} {3}".format(split, K, len(qs), m))

        # 语义 gold：重排后 top 条目答案与 gold 答案相似度 ≥TH 也算对
        hit, total = 0, 0
        for i, g in enumerate(golds):
            total += 1
            if any(x in g for x in order[i]):
                hit += 1
                continue
            t = order[i][0]
            if any(Sa[id_of[t]][id_of[gid]] >= args.sem_th for gid in g):
                hit += 1
        print("  [{0}] 语义 gold（TH={1:.2f}）Acc@1 = {2:.3f}".format(
            split, args.sem_th, hit / total))

    outdir = Path(args.results)
    outdir.mkdir(parents=True, exist_ok=True)
    outfile = outdir / args.out
    outfile.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("已保存:", outfile.resolve())


if __name__ == "__main__":
    main()
