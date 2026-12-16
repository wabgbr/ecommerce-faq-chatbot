# -*- coding: utf-8 -*-
"""
答案相似度的随机基线：任意两条库答案的相似度分布
（判断"语义 gold"阈值是否有区分力——若随机配对也常 ≥0.30，阈值无意义）
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .utils import load_jsonl

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def main():
    bank = load_jsonl("data/processed/faq_bank.jsonl")
    ans = [b["answer"] for b in bank]
    vec = TfidfVectorizer(analyzer="char", ngram_range=(1, 3), sublinear_tf=True)
    X = vec.fit_transform(ans)
    rng = np.random.RandomState(0)
    n = len(ans)
    sims = []
    for _ in range(20000):
        i, j = rng.randint(0, n), rng.randint(0, n)
        if i == j:
            continue
        sims.append(float(X.getrow(i).dot(X.getrow(j).T).toarray()[0, 0]))
    sims = np.asarray(sims)
    print("随机答案配对数:", len(sims))
    print("相似度 均值 {:.3f} 中位数 {:.3f} 最大值 {:.3f}".format(
        sims.mean(), np.median(sims), sims.max()))
    for th in (0.1, 0.2, 0.3, 0.4, 0.5):
        print("  ≥{0:.2f} 的占比: {1:.1%}".format(th, (sims >= th).mean()))


if __name__ == "__main__":
    main()
