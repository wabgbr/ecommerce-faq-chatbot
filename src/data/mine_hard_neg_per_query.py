# -*- coding: utf-8 -*-
"""
逐查询硬负样本挖掘：为每条训练查询，从标准库中挖"易混淆条目"作硬负样本

思路：训练查询（模板增强 + 挖掘同义改写）与标准库逐条算 TF-IDF 相似度，
取相似度带 [lo, hi) 内、且不是正确答案的库条目作为硬负样本（问法像、答案不同）。
与 mine_hard.py 的区别：后者只在原始数据两两之间挖，覆盖面窄（仅 65 条训练查询）；
本脚本直接对 3000 条库挖掘，覆盖所有训练查询。

输出 data/processed/hard_neg_train.jsonl：
  {"query": ..., "qid": 正确答案, "negs": [易混淆条目 qid, ...]}

用法（项目根目录，Python 3.8 即可，不依赖 torch）：
  python -m src.data.mine_hard_neg_per_query --data data/processed
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from ..eval.utils import load_jsonl

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass


def train_queries(base):
    """训练查询及其正确答案（与 train_dual_tower.load_train_data 同口径过滤）。"""
    valid_qids = {q["qid"] for q in load_jsonl(base / "valid_queries.jsonl")}
    test_qids = {q["qid"] for q in load_jsonl(base / "test_queries.jsonl")}
    all_qids = {b["id"] for b in load_jsonl(base / "faq_bank.jsonl")}
    train_qids = all_qids - valid_qids - test_qids
    eval_strings = set()
    for f in ("valid_queries.jsonl", "test_queries.jsonl", "hard_test_queries.jsonl"):
        eval_strings |= {q["query"] for q in load_jsonl(base / f)}

    out = {}
    for f in ("train_pairs.jsonl", "hard_pos_pairs.jsonl"):
        for p in load_jsonl(base / f):
            if p["qid"] in train_qids and p["query"] not in eval_strings:
                out[p["query"]] = p["qid"]
    return out, train_qids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--lo", type=float, default=0.20, help="相似度带下界")
    ap.add_argument("--hi", type=float, default=0.65, help="相似度带上界（太高≈近重复问法）")
    ap.add_argument("--top-k", type=int, default=5, help="每查询保留的硬负条目数")
    args = ap.parse_args()

    base = Path(args.data)
    print("[1/3] 读取训练查询与标准库")
    q2qid, train_qids = train_queries(base)
    bank = load_jsonl(base / "faq_bank.jsonl")
    ids = [b["id"] for b in bank]
    bank_qs = [b["question"] for b in bank]
    print("  训练查询: {} 条（train_pairs + hard_pos，过滤评估串）".format(len(q2qid)))

    print("[2/3] TF-IDF 相似度（查询 × 标准库）")
    vec = TfidfVectorizer(analyzer="char", ngram_range=(1, 3), sublinear_tf=True)
    X = vec.fit_transform(bank_qs)
    queries = list(q2qid.keys())
    Xq = vec.transform(queries)
    sim = cosine_similarity(Xq, X)  # [n_query, n_bank]

    print("[3/3] 挖掘（相似度带 [{0:.2f}, {1:.2f})，每查询 top{2}）".format(
        args.lo, args.hi, args.top_k))
    rows, n_neg, coverage = [], [], 0
    for q, row in zip(queries, sim):
        gold = q2qid[q]
        cand = [(ids[j], float(row[j])) for j in np.argsort(row)[::-1]
                if args.lo <= row[j] < args.hi and ids[j] != gold]
        if cand:
            coverage += 1
            n_neg.append(len(cand))
            cand = cand[: args.top_k]
            rows.append({"query": q, "qid": gold,
                         "negs": [{"qid": c, "sim": s} for c, s in cand]})

    outfile = base / "hard_neg_train.jsonl"
    with open(outfile, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("  有硬负的查询: {0}/{1} ({2:.1f}%)".format(coverage, len(queries),
                                                     100 * coverage / len(queries)))
    dist = Counter(min(k, args.top_k) for k in n_neg)
    print("  每查询硬负候选数分布（截断到 {}）: {}".format(args.top_k, dict(sorted(dist.items()))))
    print("  已保存:", outfile.resolve())


if __name__ == "__main__":
    main()
