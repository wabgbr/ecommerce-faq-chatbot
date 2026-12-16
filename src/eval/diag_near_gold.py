# -*- coding: utf-8 -*-
"""
诊断：hard 查询的 gold 答案与库中其他条目答案的近似重复程度

问题：hard 集按"答案相似"挖掘，库里可能有多条答案雷同的条目，
但评估 gold 只含挖掘对中的精确条目。若 top1 排到"答案近似雷同"的
非 gold 条目被判错，评估对语义检索不公平。

输出：
  1. 每个 hard 查询，gold 答案与全库答案的相似度 ≥0.5 的条目数分布
  2. TF-IDF（问题侧）top1 的答案与 gold 答案相似度分布：分"命中 gold"与"未命中"两组
  3. 若 top1 答案与 gold 答案相似度 ≥0.5 也算对，TF-IDF 的 Recall@1 是多少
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
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

TH = 0.5  # 答案近似雷同阈值


def main():
    base = Path("data/processed")
    bank = load_jsonl(base / "faq_bank.jsonl")
    ids = [b["id"] for b in bank]
    qs = [b["question"] for b in bank]
    ans = [b["answer"] for b in bank]
    hard = load_jsonl(base / "hard_test_queries.jsonl")

    vec_a = TfidfVectorizer(analyzer="char", ngram_range=(1, 3), sublinear_tf=True)
    Xa = vec_a.fit_transform(ans)
    Sa = cosine_similarity(Xa)  # 答案两两相似度 [3000, 3000]

    # TF-IDF 问题侧检索
    vec_q = TfidfVectorizer(analyzer="char", ngram_range=(1, 3), sublinear_tf=True)
    Xq = vec_q.fit_transform(qs)
    Xh = vec_q.transform([q["query"] for q in hard])
    sim = cosine_similarity(Xh, Xq)
    top1 = [ids[int(row.argmax())] for row in sim]

    near_count, hit_gold, near_top1, near_sims_miss, near_sims_hit = [], 0, 0, [], []
    for q, t1 in zip(hard, top1):
        gi = [ids.index(g) for g in q["gold"]]
        # gold 答案与全库答案的近似重复条目数（不含 gold 自身）
        others = [j for j in range(len(ids)) if j not in gi]
        sims = [Sa[g][j] for g in gi for j in others]
        near_count.append(sum(1 for s in sims if s >= TH))
        tj = ids.index(t1)
        gold_sim = max(Sa[tj][g] for g in gi)
        if t1 in q["gold"]:
            hit_gold += 1
            near_sims_hit.append(gold_sim)
        else:
            near_sims_miss.append(gold_sim)
            if gold_sim >= TH:
                near_top1 += 1

    n = len(hard)
    print("hard 查询数:", n)
    print("\n[1] 每个查询的 gold 答案在库中的'近似雷同条目'（答案相似度 ≥{0}）数分布:".format(TH))
    arr = np.asarray(near_count)
    for lo, hi in ((0, 0.5), (1, 1.5), (2, 4.5), (5, 9.5), (10, 999)):
        c = ((arr >= lo) & (arr <= hi)).sum()
        if c:
            print("  {0:>4}~{1:<4} 条: {2} 个查询".format(int(lo), int(hi), c))
    print("  平均每个查询有 {0:.1f} 个近似雷同条目".format(arr.mean()))

    print("\n[2] TF-IDF 问题侧 top1 的答案与 gold 答案相似度:")
    print("  命中 gold 的 {0} 条: 相似度均值 {1:.3f}（自身=1）".format(
        hit_gold, np.mean(near_sims_hit) if near_sims_hit else float("nan")))
    miss = np.asarray(near_sims_miss)
    print("  未命中 gold 的 {0} 条: 相似度均值 {1:.3f}，中位数 {2:.3f}".format(
        len(miss), miss.mean(), np.median(miss)))
    for lo, hi in ((0.0, 0.2), (0.2, 0.35), (0.35, 0.5), (0.5, 0.7), (0.7, 1.01)):
        c = ((miss >= lo) & (miss < hi)).sum()
        if c:
            print("    相似度 [{0:.1f},{1:.1f}): {2} 条".format(lo, hi, c))

    print("\n[3] 语义 gold 口径扫描（top1 答案与 gold 答案相似度 ≥TH 也算对）:")
    for th in (0.30, 0.35, 0.40, 0.45, 0.50):
        ok = hit_gold
        for q, t1 in zip(hard, top1):
            if t1 in q["gold"]:
                continue
            tj = ids.index(t1)
            if any(Sa[tj][ids.index(g)] >= th for g in q["gold"]):
                ok += 1
        print("  TH={0:.2f}: TF-IDF 语义 Recall@1 = {1:.3f}".format(th, ok / n))
    print("  （精确 gold 口径: {0:.3f}）".format(hit_gold / n))


if __name__ == "__main__":
    main()
