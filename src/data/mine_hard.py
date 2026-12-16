# -*- coding: utf-8 -*-
"""
Hard 测试集挖掘：从原始问答对里找"自然同义改写"与"易混淆问题"

动机：模板增强的测试集是浅改写，TF-IDF 都能拿 0.99，测不出模型差异。
真实用户会用自己的话问同一个问题（退货 vs 退款流程），也会问出
"问法像、答案不同"的易混淆问题。这两类都必须从原始数据里挖。

方法（全自动、无标注）：
  1. 原始问题清洗去重，问题/答案各自做字符 1~3-gram TF-IDF；
  2. 问题两两相似度落在【相似度带】内的作为候选对
     （太低 = 不相关；太高 ≈ 模板改写，不够难）；
  3. 用答案相似度仲裁：
     - 答案也相似 → 硬正样本：同义改写但说法不同
     - 答案不相似 → 硬负样本：问法像、答法不同，检索易混淆
     - 中间模糊区 → 丢弃
  4. 按答案映射回标准库 qid，产出：
     hard_test_queries.jsonl  评估用 hard 测试查询 {"query","gold","src_sim_q","src_sim_a"}
     hard_pos_pairs.jsonl      双塔额外正样本 {"query","qid"}
     hard_neg_pairs.jsonl      双塔显式负样本 {"query","neg_qid"}
     hard_review_sample.txt    人工抽检样本（务必过目！）

用法（项目根目录）：
  python -m src.data.mine_hard --input data/raw/网店客服回复数据集.xlsx \
      --bank data/processed/faq_bank.jsonl --outdir data/processed
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .preprocess import load_excel_auto, clean_question, clean_answer, trim_answer_overlap
from ..eval.utils import load_jsonl

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass


def hist(items, edges, ndigits=2):
    """按区间统计计数，返回 [(区间label, 计数), ...]，用于终端直方图。"""
    arr = np.asarray(items)
    counts, _ = np.histogram(arr, bins=edges)
    total = len(arr) or 1
    out = []
    for i, c in enumerate(counts):
        lo, hi = edges[i], edges[i + 1]
        label = "[{0:.{d}f},{1:.{d}f})".format(lo, hi, d=ndigits)
        out.append((label, int(c), int(round(40 * c / total))))
    return out, total


def print_hist(title, rows, edges):
    print("  " + title + ":")
    h, total = hist(rows, edges)
    for label, c, bar in h:
        print("    {0:>14s} {1:>7d}  {2}".format(label, c, "#" * bar))
    print("    共 {} 个".format(total))


def vectorize(texts):
    vec = TfidfVectorizer(analyzer="char", ngram_range=(1, 3), sublinear_tf=True)
    return vec, vec.fit_transform(texts)


def collect_candidates(Xq, Xa, texts_q, texts_a, q_lo, q_hi, top_k):
    """问题相似度带内、每问保留 top_k 个近邻，返回候选对列表。"""
    n = Xq.shape[0]
    pairs = []
    n_band_total = 0
    for i in range(n):
        sims = np.asarray((Xq.getrow(i) @ Xq.T).todense()).ravel()
        js = np.where((sims >= q_lo) & (sims < q_hi))[0]
        js = js[js > i]  # 每对只算一次
        n_band_total += len(js)
        if len(js) > top_k:
            js = js[np.argsort(sims[js])[::-1][:top_k]]
        if len(js) == 0:
            continue
        asims = np.asarray((Xa.getrow(i) @ Xa.T).todense()).ravel()
        for j in js:
            pairs.append({
                "q1": texts_q[i], "a1": texts_a[i],
                "q2": texts_q[j], "a2": texts_a[j],
                "sim_q": float(sims[j]), "sim_a": float(asims[j]),
            })
    return pairs, n_band_total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="原始 Excel 问答对")
    ap.add_argument("--bank", required=True, help="标准问答库 faq_bank.jsonl")
    ap.add_argument("--outdir", default="data/processed")
    ap.add_argument("--cache", default="", help="候选对缓存 jsonl（默认 outdir/hard_candidates.jsonl）")
    ap.add_argument("--no-cache", action="store_true", help="强制重新挖掘，不用缓存")
    ap.add_argument("--q-lo", type=float, default=0.30, help="问题相似度带下界")
    ap.add_argument("--q-hi", type=float, default=0.75, help="问题相似度带上界")
    ap.add_argument("--top-k", type=int, default=20, help="每个问题保留的近邻数")
    ap.add_argument("--a-pos", type=float, default=0.35, help="答案相似度 >= 此值判硬正样本")
    ap.add_argument("--a-neg", type=float, default=0.15, help="答案相似度 <= 此值判硬负样本")
    ap.add_argument("--tag", default="", help="输出文件名后缀（如 _wide，避免覆盖评估集文件）")
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    cache = Path(args.cache) if args.cache else outdir / "hard_candidates.jsonl"

    # [1/5] 读原始数据，清洗 + 问题去重
    print("[1/5] 读取原始数据:", args.input)
    rows = load_excel_auto(args.input)
    seen, cleaned = set(), []
    for q, a, _ in rows:
        qc = clean_question(q)
        if not qc or qc in seen:
            continue
        ac = trim_answer_overlap(qc, clean_answer(a))
        if not ac:
            continue
        seen.add(qc)
        cleaned.append((qc, ac))
    print("  原始 {} 行 → 清洗问题去重后 {} 个不同问题".format(len(rows), len(cleaned)))

    # [2/5] 向量化
    print("[2/5] 问题/答案 TF-IDF 向量化（字符 1~3-gram）")
    qs = [c[0] for c in cleaned]
    ans = [c[1] for c in cleaned]
    _, Xq = vectorize(qs)
    _, Xa = vectorize(ans)

    # [3/5] 挖掘候选对（有缓存直接读，方便调阈值）
    print("[3/5] 挖掘候选对（相似度带 {0:.2f}~{1:.2f}，每问 top{2}）".format(args.q_lo, args.q_hi, args.top_k))
    if cache.exists() and not args.no_cache:
        pairs = load_jsonl(cache)
        print("  使用缓存:", cache, "（{} 对；重挖加 --no-cache）".format(len(pairs)))
    else:
        pairs, n_band = collect_candidates(Xq, Xa, qs, ans, args.q_lo, args.q_hi, args.top_k)
        with open(cache, "w", encoding="utf-8") as f:
            for p in pairs:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
        print("  带内共 {} 对，截取后候选 {} 对，已缓存到 {}".format(n_band, len(pairs), cache))

    if not pairs:
        print("  没有候选对，请放宽 --q-lo / --q-hi")
        return
    sim_qs = [p["sim_q"] for p in pairs]
    sim_as = [p["sim_a"] for p in pairs]
    print_hist("问题相似度 sim_q 分布", sim_qs, np.arange(args.q_lo, args.q_hi, 0.05))
    print_hist("答案相似度 sim_a 分布", sim_as, np.arange(0.0, 1.0, 0.1))

    # [4/5] 分类
    print("[4/5] 按答案相似度仲裁（硬正 ≥{0:.2f}，硬负 ≤{1:.2f}）".format(args.a_pos, args.a_neg))
    hard_pos = [p for p in pairs if p["sim_a"] >= args.a_pos]
    hard_neg = [p for p in pairs if p["sim_a"] <= args.a_neg]
    between = len(pairs) - len(hard_pos) - len(hard_neg)
    print("  硬正样本 {} 对 / 硬负样本 {} 对 / 中间模糊区 {} 对（丢弃）".format(
        len(hard_pos), len(hard_neg), between))

    # [5/5] 映射回标准库
    print("[5/5] 映射回标准库（按答案匹配 qid）")
    bank = load_jsonl(args.bank)
    answer_qid = {b["answer"]: b["id"] for b in bank}
    rep_of = {b["id"]: b["question"] for b in bank}
    rep_set = set(rep_of.values())

    def gold_of(a1, a2):
        g = []
        for a in (a1, a2):
            qid = answer_qid.get(a)
            if qid and qid not in g:
                g.append(qid)
        return g

    test_qs, pos_pairs, neg_pairs = {}, set(), set()
    for p in hard_pos:
        for qk, ak, ql, al in ((p["q1"], p["a1"], p["q2"], p["a2"]),
                               (p["q2"], p["a2"], p["q1"], p["a1"])):
            gold = gold_of(ak, al)
            # 硬测试查询：问法不在库里（避免精确匹配直接命中），且至少有一个可评估的 gold
            if qk not in rep_set and gold:
                test_qs.setdefault(qk, {
                    "query": qk, "gold": gold,
                    "src_sim_q": p["sim_q"], "src_sim_a": p["sim_a"],
                })
            # 双塔额外正样本：对方的答案在库里 → 这句问法是对应库条目的改写
            qid = answer_qid.get(al)
            if qid and qk != rep_of[qid]:
                pos_pairs.add((qk, qid))
    for p in hard_neg:
        for qk, ak, ql, al in ((p["q1"], p["a1"], p["q2"], p["a2"]),
                               (p["q2"], p["a2"], p["q1"], p["a1"])):
            qid = answer_qid.get(al)
            if qid:
                neg_pairs.add((qk, qid))

    def write_jsonl(path, items):
        with open(path, "w", encoding="utf-8") as f:
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")

    tag = args.tag
    write_jsonl(outdir / "hard_test_queries{0}.jsonl".format(tag), list(test_qs.values()))
    write_jsonl(outdir / "hard_pos_pairs{0}.jsonl".format(tag),
                [{"query": q, "qid": i} for q, i in sorted(pos_pairs)])
    write_jsonl(outdir / "hard_neg_pairs{0}.jsonl".format(tag),
                [{"query": q, "neg_qid": i} for q, i in sorted(neg_pairs)])

    gold_qids = {i for t in test_qs.values() for i in t["gold"]}
    print("  硬测试查询: {} 条（覆盖 {} 个库条目）".format(len(test_qs), len(gold_qids)))
    print("  双塔额外正样本: {} 对 / 显式负样本: {} 对".format(len(pos_pairs), len(neg_pairs)))

    # 人工抽检样本
    sample_pos = sorted(hard_pos, key=lambda p: -p["sim_a"])[:30]
    sample_neg = sorted(hard_neg, key=lambda p: -p["sim_q"])[:30]
    lines = ["阈值：sim_q 带 [{0:.2f},{1:.2f})，硬正 sim_a≥{2:.2f}，硬负 sim_a≤{3:.2f}".format(
        args.q_lo, args.q_hi, args.a_pos, args.a_neg), ""]
    lines.append("===== 硬正样本抽检（同义改写）=====")
    for p in sample_pos:
        lines += ["Q1: {}".format(p["q1"]), "Q2: {}".format(p["q2"]),
                  "A1: {}".format(p["a1"][:60]), "A2: {}".format(p["a2"][:60]),
                  "sim_q={0:.3f} sim_a={1:.3f}".format(p["sim_q"], p["sim_a"]), ""]
    lines.append("===== 硬负样本抽检（易混淆）=====")
    for p in sample_neg:
        lines += ["Q1: {}".format(p["q1"]), "Q2: {}".format(p["q2"]),
                  "A1: {}".format(p["a1"][:60]), "A2: {}".format(p["a2"][:60]),
                  "sim_q={0:.3f} sim_a={1:.3f}".format(p["sim_q"], p["sim_a"]), ""]
    review = outdir / "hard_review_sample{0}.txt".format(args.tag)
    review.write_text("\n".join(lines), encoding="utf-8")
    print("  抽检样本已写入", review, "（请人工过目前若干条）")

    print("\n完成。下一步：python src/baseline_tfidf.py --queries-file data/processed/hard_test_queries.jsonl")


if __name__ == "__main__":
    main()
