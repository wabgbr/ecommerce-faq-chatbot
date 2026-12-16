# -*- coding: utf-8 -*-
"""
基线 3（融合）：TF-IDF（词法）与 word2vec（语义）分数融合检索

思路：两者互补——TF-IDF 对字面重合敏感，word2vec 能捕捉近义改写。
将每个查询的两路相似度分别 z-score 标准化后线性加权：
    s = α·s_tfidf + (1-α)·s_w2v
在 valid 上网格搜索 α，取最优 α 报告 test/hard。

用法（项目根目录）：
  python -m src.baselines.fusion_baseline --data data/processed --results results
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from . import baseline_w2v
from ..eval.utils import compute_metrics, load_jsonl

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass


def tfidf_sims(bank_qs, queries):
    vec = TfidfVectorizer(analyzer="char", ngram_range=(1, 3), sublinear_tf=True)
    X = vec.fit_transform(bank_qs)
    Xq = vec.transform(queries)
    return cosine_similarity(Xq, X)


def w2v_sims(model_path, bank_qs, queries, token):
    from gensim.models import Word2Vec
    baseline_w2v.TOKEN_UNIT = token
    wv = Word2Vec.load(str(model_path)).wv
    X = np.stack([baseline_w2v.sentence_vec(baseline_w2v.tokenize(t), wv, "mean")
                  for t in bank_qs])
    Xq = np.stack([baseline_w2v.sentence_vec(baseline_w2v.tokenize(q), wv, "mean")
                   for q in queries])
    return Xq @ X.T


def zscore_rows(m):
    mu = m.mean(axis=1, keepdims=True)
    sd = m.std(axis=1, keepdims=True) + 1e-9
    return (m - mu) / sd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="fusion_metrics.json")
    args = ap.parse_args()

    base = Path(args.data)
    bank = load_jsonl(base / "faq_bank.jsonl")
    ids = [b["id"] for b in bank]
    bank_qs = [b["question"] for b in bank]
    answer_of = {b["id"]: b["answer"] for b in bank}

    def load_queries(qpath):
        qs = load_jsonl(qpath)
        return ([q["query"] for q in qs],
                [set(q["gold"]) if "gold" in q
                 else {b["id"] for b in bank if b["answer"] == answer_of.get(q["qid"])}
                 for q in qs])

    splits = {}
    for name, fname in (("valid", "valid_queries.jsonl"), ("test", "test_queries.jsonl"),
                        ("hard", "hard_test_queries.jsonl")):
        splits[name] = load_queries(base / fname)

    print("[1/3] TF-IDF 相似度")
    s_tfidf = {k: tfidf_sims(bank_qs, v[0]) for k, v in splits.items()}
    print("[2/3] word2vec 相似度（词级 + 字符级）")
    s_w2v = {}
    for token in ("word", "char"):
        mpath = Path("models") / "w2v_{0}.model".format(token)
        s_w2v[token] = {k: w2v_sims(mpath, bank_qs, v[0], token)
                        for k, v in splits.items()}
        print("  {} 完成".format(token))

    def rank(sim):
        return [[ids[j] for j in row.argsort()[::-1]] for row in sim]

    print("[3/3] 融合权重搜索（valid 上网格搜索 α）")
    results = {}
    for token, sw in s_w2v.items():
        best_alpha, best_mrr = None, -1
        for alpha in np.arange(0.0, 1.01, 0.1):
            fused = alpha * zscore_rows(s_tfidf["valid"]) + (1 - alpha) * zscore_rows(sw["valid"])
            m = compute_metrics(rank(fused), splits["valid"][1])
            if m["mrr"] > best_mrr:
                best_mrr, best_alpha = m["mrr"], alpha
        alpha = best_alpha
        row = {"w2v_token": token, "alpha": round(float(alpha), 2)}
        for split in ("valid", "test", "hard"):
            fused = alpha * zscore_rows(s_tfidf[split]) + (1 - alpha) * zscore_rows(sw[split])
            m = compute_metrics(rank(fused), splits[split][1])
            row[split] = m
            print("  [{0}+w2v-{1}] α={2:.2f} {3} n={4} {5}".format(
                "tfidf", token, alpha, split, len(splits[split][0]), m))
        results["tfidf_w2v_{0}".format(token)] = row

    outdir = Path(args.results)
    outdir.mkdir(parents=True, exist_ok=True)
    outfile = outdir / args.out
    outfile.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("已保存:", outfile.resolve())


if __name__ == "__main__":
    main()
