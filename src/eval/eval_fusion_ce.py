# -*- coding: utf-8 -*-
"""
交叉编码器 + TF-IDF 分数融合评估

思路：CE 赢 R@1（语义排序强），TF-IDF 赢 MRR（字面重合兜底），两者失败模式不同。
对 TF-IDF top-50 召回候选，融合分数 = α·z(CE分数) + (1-α)·z(TF-IDF相似度)
（z 为每条查询 50 个候选内部的 z-score），valid 上扫 α 选最优，test/hard 上报。

用法（Python 3.12，项目根目录）：
  py -3.12 -m src.eval.eval_fusion_ce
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

TH = 0.30  # 语义 gold 阈值


def zscore_rows(x):
    """对每行（每条查询的候选）做 z-score；std≈0 时置 0。"""
    mu = x.mean(axis=1, keepdims=True)
    sd = x.std(axis=1, keepdims=True)
    sd[sd < 1e-9] = 1.0
    return (x - mu) / sd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--results", default="results")
    ap.add_argument("--ckpt", default="models/cross_encoder_best.pt")
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=48)
    ap.add_argument("--hf-endpoint", default="https://hf-mirror.com")
    args = ap.parse_args()
    if args.hf_endpoint:
        os.environ["HF_ENDPOINT"] = args.hf_endpoint

    base = Path(args.data)
    bank = load_jsonl(base / "faq_bank.jsonl")
    ids = [b["id"] for b in bank]
    bank_qs = [b["question"] for b in bank]
    bank_ans = [b["answer"] for b in bank]
    answer_of = {b["id"]: b["answer"] for b in bank}

    # 语义 gold 邻居（答案相似度 ≥ TH 的条目互算对）
    vec_a = TfidfVectorizer(analyzer="char", ngram_range=(1, 3), sublinear_tf=True)
    Sa = cosine_similarity(vec_a.fit_transform(bank_ans))
    sem_neighbors = {}
    for i, gid in enumerate(ids):
        sem_neighbors[gid] = {ids[j] for j in range(len(ids)) if Sa[i][j] >= TH}

    # TF-IDF 粗召回器
    vec = TfidfVectorizer(analyzer="char", ngram_range=(1, 3), sublinear_tf=True)
    Xt = vec.fit_transform(bank_qs)

    print("[1/3] 载入交叉编码器")
    from ..cross_encoder.train_cross_encoder import CrossEncoder
    state = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = CrossEncoder(state["args"]["backbone"])
    model.load_state_dict(state["model"])
    model.eval()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(state["args"]["backbone"])

    splits = [("valid", "valid_queries.jsonl"), ("test", "test_queries.jsonl"),
              ("hard", "hard_test_queries.jsonl")]

    print("[2/3] 对三套集计算候选分数（top-{})".format(args.top_k))
    scored = {}  # name -> dict(queries, golds_exact, golds_sem, cand_ids, ce, tfidf)
    with torch.no_grad():
        for name, fname in splits:
            queries = load_jsonl(base / fname)
            qtexts = [q["query"] for q in queries]
            sim_t = cosine_similarity(vec.transform(qtexts), Xt)
            golds_exact, golds_sem = [], []
            for q in queries:
                g = set(q["gold"]) if "gold" in q else {
                    b["id"] for b in bank if b["answer"] == answer_of.get(q["qid"])}
                golds_exact.append(g)
                sem = set(g)
                for gid in g:
                    sem |= sem_neighbors.get(gid, set())
                golds_sem.append(sem)
            cand_ids_all, ce_all, tf_all = [], [], []
            for i, q in enumerate(qtexts):
                cand_idx = sim_t[i].argsort()[::-1][:args.top_k]
                cand_ids_all.append([ids[j] for j in cand_idx])
                cand_qs = [bank_qs[j] for j in cand_idx]
                scores = []
                for s in range(0, len(cand_qs), args.batch):
                    chunk = cand_qs[s:s + args.batch]
                    enc = tok([[q, c] for c in chunk], padding=True, truncation=True,
                              max_length=args.max_len, return_tensors="pt")
                    scores.append(model.score(enc["input_ids"], enc["attention_mask"]).cpu())
                scores = torch.cat(scores).numpy()
                ce_all.append(scores)
                tf_all.append(sim_t[i][cand_idx])
            scored[name] = {
                "queries": queries, "golds_exact": golds_exact, "golds_sem": golds_sem,
                "cand_ids": cand_ids_all,
                "ce": zscore_rows(np.vstack(ce_all)),
                "tfidf": zscore_rows(np.vstack(tf_all)),
            }
            print("  {}: {} 条查询分数完成".format(name, len(queries)))

    def rank_fused(d, alpha):
        fused = alpha * d["ce"] + (1 - alpha) * d["tfidf"]
        return [[d["cand_ids"][i][j] for j in row.argsort()[::-1]]
                for i, row in enumerate(fused)]

    print("[3/3] valid 上扫 α，test/hard 上报")
    out = {}
    dv = scored["valid"]
    best_alpha, best_sem_mrr = -1, -1
    curve = []
    for alpha in np.arange(0.0, 1.05, 0.05):
        order = rank_fused(dv, alpha)
        e = compute_metrics(order, dv["golds_exact"])
        s = compute_metrics(order, dv["golds_sem"])
        curve.append({"alpha": round(float(alpha), 2),
                      "strict_r1": e["recall@1"], "strict_mrr": e["mrr"],
                      "sem_r1": s["recall@1"], "sem_mrr": s["mrr"]})
        if s["mrr"] > best_sem_mrr:
            best_sem_mrr, best_alpha = s["mrr"], round(float(alpha), 2)
    out["valid_curve"] = curve
    out["best_alpha"] = best_alpha
    print("  最优 α={}（valid 语义 MRR={:.3f}）".format(best_alpha, best_sem_mrr))

    for name, _ in splits:
        if name == "valid":
            continue
        d = scored[name]
        order = rank_fused(d, best_alpha)
        e = compute_metrics(order, d["golds_exact"])
        s = compute_metrics(order, d["golds_sem"])
        out[name] = {"alpha": best_alpha, "strict": e, "sem": s}
        print("  [{0}] 严格 R@1={1:.3f} R@5={2:.3f} MRR={3:.3f} | 语义 R@1={4:.3f} R@5={5:.3f} MRR={6:.3f}".format(
            name, e["recall@1"], e["recall@5"], e["mrr"],
            s["recall@1"], s["recall@5"], s["mrr"]))

    outdir = Path(args.results)
    outdir.mkdir(parents=True, exist_ok=True)
    outfile = outdir / "fusion_ce_metrics.json"
    outfile.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("已保存:", outfile.resolve())


if __name__ == "__main__":
    main()
