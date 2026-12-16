# -*- coding: utf-8 -*-
"""
最终评估：全部方法 × 三测试集 × 双口径

口径一（严格）：gold 为精确答案条目（与基线同口径）
口径二（语义）：gold 扩展——与 gold 答案相似度 ≥TH 的条目也算对
  TH=0.30 的合理性：库内随机答案对相似度均值 0.032，≥0.30 占比为 0%，
  即语义口径几乎不会把无关条目误判为正确。

方法：TF-IDF / word2vec 字符级 / 经典融合 / 双塔全排序 / 双塔两阶段(K=50)

用法（Python 3.12，项目根目录）：
  py -3.12 -m src.eval.eval_final --ckpt models/dual_tower_best_v3.pt --out final_eval.json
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

TH = 0.30


def exact_gold(q, bank, answer_of):
    if "gold" in q:
        return set(q["gold"])
    return {b["id"] for b in bank if b["answer"] == answer_of.get(q["qid"])}


def sem_gold(gold, Sa, id_of):
    """gold 扩展：与任一 gold 答案相似度 ≥TH 的条目也算对。"""
    out = set(gold)
    for gid in gold:
        gi = id_of[gid]
        for j in range(Sa.shape[0]):
            if Sa[gi][j] >= TH:
                out.add(Sa_ids[j])
    return out


def rank_to_metrics(order, golds):
    return compute_metrics(order, golds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--results", default="results")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=64)
    args = ap.parse_args()

    base = Path(args.data)
    bank = load_jsonl(base / "faq_bank.jsonl")
    ids = [b["id"] for b in bank]
    bank_qs = [b["question"] for b in bank]
    bank_ans = [b["answer"] for b in bank]
    answer_of = {b["id"]: b["answer"] for b in bank}
    global Sa_ids
    Sa_ids = ids

    device = "cuda" if torch.cuda.is_available() else "cpu"
    from ..demo import load_model, encode
    model, targs = load_model(args.ckpt, device)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(targs["backbone"])
    X = encode(model, tok, bank_qs, device, args.batch, targs["max_len"]).numpy()

    vec = TfidfVectorizer(analyzer="char", ngram_range=(1, 3), sublinear_tf=True)
    Xt = vec.fit_transform(bank_qs)
    vec_a = TfidfVectorizer(analyzer="char", ngram_range=(1, 3), sublinear_tf=True)
    Sa = cosine_similarity(vec_a.fit_transform(bank_ans))
    id_of = {i: j for j, i in enumerate(ids)}

    # word2vec 字符级（复用已存模型）
    from ..baselines import baseline_w2v
    from gensim.models import Word2Vec
    baseline_w2v.TOKEN_UNIT = "char"
    wv = Word2Vec.load("models/w2v_char.model").wv
    Xw = np.stack([baseline_w2v.sentence_vec(baseline_w2v.tokenize(t), wv, "mean")
                   for t in bank_qs])

    splits = {}
    for k, f in (("valid", "valid_queries.jsonl"), ("test", "test_queries.jsonl"),
                 ("hard", "hard_test_queries.jsonl")):
        qs = load_jsonl(base / f)
        golds_exact = [exact_gold(q, bank, answer_of) for q in qs]
        golds_sem = [sem_gold(g, Sa, id_of) for g in golds_exact]
        splits[k] = (qs, golds_exact, golds_sem)

    def rank(sim):
        return [[ids[j] for j in row.argsort()[::-1]] for row in sim]

    out = {}
    for split, (qs, g_ex, g_sem) in splits.items():
        qtexts = [q["query"] for q in qs]
        row = {"n": len(qs)}
        # 1) TF-IDF
        sim = cosine_similarity(vec.transform(qtexts), Xt)
        row["tfidf"] = {"exact": compute_metrics(rank(sim), g_ex),
                        "sem": compute_metrics(rank(sim), g_sem)}
        # 2) word2vec 字符级
        Xq = np.stack([baseline_w2v.sentence_vec(baseline_w2v.tokenize(t), wv, "mean")
                       for t in qtexts])
        row["w2v_char"] = {"exact": compute_metrics(rank(Xq @ Xw.T), g_ex),
                           "sem": compute_metrics(rank(Xq @ Xw.T), g_sem)}
        # 3) 经典融合（α=0.4，取自 fusion_baseline 的 valid 搜索）
        def z(m):
            return (m - m.mean(1, keepdims=True)) / (m.std(1, keepdims=True) + 1e-9)
        fused = 0.4 * z(sim) + 0.6 * z(Xq @ Xw.T)
        row["fusion"] = {"exact": compute_metrics(rank(fused), g_ex),
                         "sem": compute_metrics(rank(fused), g_sem)}
        # 4) 双塔全排序
        Xd = encode(model, tok, qtexts, device, args.batch, targs["max_len"]).numpy()
        sim_d = Xd @ X.T
        row["dual"] = {"exact": compute_metrics(rank(sim_d), g_ex),
                       "sem": compute_metrics(rank(sim_d), g_sem)}
        # 5) 双塔两阶段（TF-IDF 召回 K + 双塔重排）
        cand = [r.argsort()[::-1][:args.top_k] for r in sim]
        order = []
        for i, c in enumerate(cand):
            s = Xd[i] @ X[c].T
            order.append([ids[c[j]] for j in s.argsort()[::-1]])
        row["dual_two_stage"] = {"exact": compute_metrics(order, g_ex),
                                 "sem": compute_metrics(order, g_sem)}
        out[split] = row
        print("[{}] n={}".format(split, len(qs)))
        for mname in ("tfidf", "w2v_char", "fusion", "dual", "dual_two_stage"):
            e, s = row[mname]["exact"], row[mname]["sem"]
            print("  {0:<14} 严格 R@1={1:.3f} MRR={2:.3f} | 语义 R@1={3:.3f} MRR={4:.3f}".format(
                mname, e["recall@1"], e["mrr"], s["recall@1"], s["mrr"]))

    outdir = Path(args.results)
    outdir.mkdir(parents=True, exist_ok=True)
    outfile = outdir / args.out
    outfile.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("已保存:", outfile.resolve())


if __name__ == "__main__":
    main()
