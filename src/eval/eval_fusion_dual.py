# -*- coding: utf-8 -*-
"""
双塔 + TF-IDF 分数融合评估（z-score 加权，valid 上搜 α）

用法（Python 3.12，项目根目录）：
  py -3.12 -m src.eval.eval_fusion_dual --ckpt models/dual_tower_best.pt --out fusion_dual_v1.json
"""
import argparse
import json
import os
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
    answer_of = {b["id"]: b["answer"] for b in bank}

    print("编码标准库…")
    X = encode(model, tok, bank_qs, device, args.batch, targs["max_len"]).numpy()

    vec = TfidfVectorizer(analyzer="char", ngram_range=(1, 3), sublinear_tf=True)
    Xt = vec.fit_transform(bank_qs)

    def load(qpath):
        qs = load_jsonl(qpath)
        return ([q["query"] for q in qs],
                [set(q["gold"]) if "gold" in q
                 else {b["id"] for b in bank if b["answer"] == answer_of.get(q["qid"])}
                 for q in qs])

    splits = {k: load(base / f) for k, f in
              (("valid", "valid_queries.jsonl"), ("test", "test_queries.jsonl"),
               ("hard", "hard_test_queries.jsonl"))}

    s_dual, s_tfidf = {}, {}
    for k, (qs, _) in splits.items():
        Xq = encode(model, tok, qs, device, args.batch, targs["max_len"]).numpy()
        s_dual[k] = Xq @ X.T
        s_tfidf[k] = cosine_similarity(vec.transform(qs), Xt)

    def z(m):
        return (m - m.mean(1, keepdims=True)) / (m.std(1, keepdims=True) + 1e-9)

    def rank(sim):
        return [[ids[j] for j in row.argsort()[::-1]] for row in sim]

    best_a, best_mrr = 0.5, -1
    for alpha in np.arange(0.0, 1.01, 0.05):
        fused = alpha * z(s_dual["valid"]) + (1 - alpha) * z(s_tfidf["valid"])
        m = compute_metrics(rank(fused), splits["valid"][1])
        if m["mrr"] > best_mrr:
            best_mrr, best_a = m["mrr"], alpha
    alpha = best_a
    out = {"alpha": round(float(alpha), 2), "valid_best_mrr": best_mrr}
    for k in splits:
        fused = alpha * z(s_dual[k]) + (1 - alpha) * z(s_tfidf[k])
        m = compute_metrics(rank(fused), splits[k][1])
        out[k] = m
        print("[{}] α={:.2f} n={} {}".format(k, alpha, len(splits[k][0]), m))

    outdir = Path(args.results)
    outdir.mkdir(parents=True, exist_ok=True)
    outfile = outdir / args.out
    outfile.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("已保存:", outfile.resolve())


if __name__ == "__main__":
    main()
