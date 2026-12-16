# -*- coding: utf-8 -*-
"""
交叉编码器训练数据：正样本对 + TF-IDF 强负样本（每查询 3 条，来自 top-50 非 gold 条目）

正样本来源与 train_dual_tower.load_train_data 同口径（模板/挖掘/同义词，训练分割）；
负样本 = 该查询 TF-IDF 相似度 top-50 中排最前、且非 gold 的条目（检索易混淆点）。

输出 data/processed/ce_train.jsonl：{"query","pos_qid","neg_qids":[3]}
用法（项目根目录，Python 3.8）：python -m src.data.prep_ce_data --data data/processed
"""
import argparse
import json
import sys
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--n-neg", type=int, default=3)
    ap.add_argument("--top-k", type=int, default=50, help="负样本候选池大小")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    base = Path(args.data)
    bank = load_jsonl(base / "faq_bank.jsonl")
    ids = [b["id"] for b in bank]
    bank_qs = [b["question"] for b in bank]
    qid_of = {q["qid"] for q in load_jsonl(base / "valid_queries.jsonl")}
    qid_of |= {q["qid"] for q in load_jsonl(base / "test_queries.jsonl")}
    train_qids = {b["id"] for b in bank} - qid_of
    eval_strings = set()
    for f in ("valid_queries.jsonl", "test_queries.jsonl", "hard_test_queries.jsonl"):
        eval_strings |= {q["query"] for q in load_jsonl(base / f)}

    pairs = {}  # query -> qid
    for f in ("train_pairs.jsonl", "hard_pos_pairs.jsonl", "augment_synonym_pairs.jsonl"):
        for p in load_jsonl(base / f):
            if p["qid"] in train_qids and p["query"] not in eval_strings:
                pairs.setdefault(p["query"], p["qid"])
    wf = base / "hard_pos_pairs_wide.jsonl"
    if wf.exists():
        for p in load_jsonl(wf):
            if p["qid"] in train_qids and p["query"] not in eval_strings:
                pairs.setdefault(p["query"], p["qid"])
    print("训练查询: {} 条".format(len(pairs)))

    vec = TfidfVectorizer(analyzer="char", ngram_range=(1, 3), sublinear_tf=True)
    X = vec.fit_transform(bank_qs)
    queries = list(pairs.keys())
    Xq = vec.transform(queries)
    sim = cosine_similarity(Xq, X)

    rng = np.random.RandomState(args.seed)
    rows, n_with_neg = [], 0
    for q, row in zip(queries, sim):
        gold = pairs[q]
        # 排除 gold；取相似度 top-K 内的条目，从最相似的前 10 里抽 3 个（动态强负）
        order = row.argsort()[::-1]
        cand = [ids[j] for j in order if ids[j] != gold][: args.top_k]
        if cand:
            n_with_neg += 1
            negs = list(rng.choice(cand[:10], size=min(args.n_neg, len(cand[:10])), replace=False))
        else:
            negs = []
        rows.append({"query": q, "pos_qid": gold, "neg_qids": negs})

    outfile = base / "ce_train.jsonl"
    with open(outfile, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("有负样本的查询: {0}/{1}".format(n_with_neg, len(queries)))
    print("已保存:", outfile.resolve())


if __name__ == "__main__":
    main()
