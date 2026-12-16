# -*- coding: utf-8 -*-
"""
误差分析：TF-IDF（词法基线）与交叉编码器（最终系统）在 hard 测试集上的逐条对比

产出（results/error_analysis.txt + error_bands.json）：
  1. 四种结果类型的计数与指标：CE 对 TF-IDF 错 / CE 错 TF-IDF 对 / 都对 / 都错
  2. 按问题相似度带（sim_q）分段的 top-1 正确率——证明"改写得越远，词法方法越差"
  3. 每类的典型样例（供报告引用）

用法（训练完成后，Python 3.12，项目根目录）：
  py -3.12 -m src.eval.error_analysis --data data/processed --ckpt models/cross_encoder_best.pt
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


def tfidf_top1(bank_qs, queries, ids):
    vec = TfidfVectorizer(analyzer="char", ngram_range=(1, 3), sublinear_tf=True)
    X = vec.fit_transform(bank_qs)
    Xq = vec.transform(queries)
    sim = cosine_similarity(Xq, X)
    return [ids[int(row.argmax())] for row in sim], sim


def ce_top1(ckpt_path, tok, model, bank_qs, queries, ids, top_k, batch, max_len):
    """TF-IDF 粗召回 top-K → CE 重排，返回 top1 预测。"""
    vec = TfidfVectorizer(analyzer="char", ngram_range=(1, 3), sublinear_tf=True)
    X = vec.fit_transform(bank_qs)
    Xq = vec.transform(queries)
    sim = cosine_similarity(Xq, X)
    preds = []
    with torch.no_grad():
        for i, q in enumerate(queries):
            cand_idx = sim[i].argsort()[::-1][:top_k]
            cand_qs = [bank_qs[j] for j in cand_idx]
            scores = []
            for s in range(0, len(cand_qs), batch):
                chunk = cand_qs[s:s + batch]
                enc = tok([[q, c] for c in chunk], padding=True, truncation=True,
                          max_length=max_len, return_tensors="pt")
                scores.append(model.score(enc["input_ids"], enc["attention_mask"]).cpu())
            scores = torch.cat(scores)
            preds.append(ids[cand_idx[int(scores.argmax())]])
    return preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--ckpt", default="models/cross_encoder_best.pt")
    ap.add_argument("--results", default="results")
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()

    base = Path(args.data)
    bank = load_jsonl(base / "faq_bank.jsonl")
    ids = [b["id"] for b in bank]
    bank_qs = [b["question"] for b in bank]
    question_of = {b["id"]: b["question"] for b in bank}

    hard = load_jsonl(base / "hard_test_queries.jsonl")
    qs = [q["query"] for q in hard]
    golds = [set(q["gold"]) for q in hard]

    print("[1/3] TF-IDF 检索")
    t1, _ = tfidf_top1(bank_qs, qs, ids)

    print("[2/3] 交叉编码器检索（TF-IDF top-{} 召回 + 精排）".format(args.top_k))
    from ..cross_encoder.train_cross_encoder import CrossEncoder
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    targs = ckpt["args"]
    if targs.get("hf_endpoint"):
        os.environ["HF_ENDPOINT"] = targs["hf_endpoint"]
    model = CrossEncoder(targs["backbone"])
    model.load_state_dict(ckpt["model"])
    model.eval()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(targs["backbone"])
    c1 = ce_top1(args.ckpt, tok, model, bank_qs, qs, ids,
                 args.top_k, args.batch, targs["max_len"])

    print("[3/3] 汇总")
    types = {"CE 对 TF-IDF 错（语义增益）": [], "CE 错 TF-IDF 对（CE 失分）": [],
             "都对": [], "都错": []}
    for q, g, a, b in zip(hard, golds, t1, c1):
        ta, ca = a in g, b in g
        key = ("都对" if ta and ca else "CE 错 TF-IDF 对（CE 失分）" if ta and not ca
               else "CE 对 TF-IDF 错（语义增益）" if ca and not ta else "都错")
        types[key].append((q, a, b))

    lines = ["===== 结果类型分布（hard 集 {} 条）=====".format(len(hard))]
    for k, v in types.items():
        lines.append("  {0}: {1} 条 ({2:.1f}%)".format(k, len(v), 100 * len(v) / len(hard)))

    # 按 sim_q 分段：改写得越远，词法方法越差？
    lines += ["", "===== 按问题相似度带分段的 top-1 正确率 ====="]
    bands = [(0.30, 0.40), (0.40, 0.50), (0.50, 0.60), (0.60, 0.75)]
    band_rows = []
    for lo, hi in bands:
        sel = [(q, g, a, b) for q, g, a, b in zip(hard, golds, t1, c1)
               if lo <= q["src_sim_q"] < hi]
        if not sel:
            continue
        acc_t = sum(a in g for _, g, a, _ in sel) / len(sel)
        acc_c = sum(b in g for _, g, _, b in sel) / len(sel)
        band_rows.append({"lo": lo, "hi": hi, "n": len(sel),
                          "tfidf_acc1": acc_t, "ce_acc1": acc_c})
        lines.append("  sim_q [{0:.2f},{1:.2f}): {2} 条 | TF-IDF top1 正确 {3:.2f} | CE {4:.2f}".format(
            lo, hi, len(sel), acc_t, acc_c))

    def fmt_cases(title, items, n=6):
        lines.append("")
        lines.append("===== {}（示例 {} / {}）=====".format(title, min(n, len(items)), len(items)))
        for q, a, b in items[:n]:
            gold_qs = " / ".join(question_of[gid] for gid in q["gold"])
            lines.append("查询: {}".format(q["query"]))
            lines.append("  标准问题(gold): {}".format(gold_qs))
            lines.append("  TF-IDF top1: {}".format(question_of[a]))
            lines.append("  CE top1: {}".format(question_of[b]))
            lines.append("  sim_q={0:.3f} sim_a={1:.3f}".format(q["src_sim_q"], q["src_sim_a"]))

    fmt_cases("CE 对、TF-IDF 错（语义改写，报告亮点）", types["CE 对 TF-IDF 错（语义增益）"])
    fmt_cases("CE 错、TF-IDF 对（CE 失分案例）", types["CE 错 TF-IDF 对（CE 失分）"])
    fmt_cases("都错（难点案例，可做失败讨论）", types["都错"])

    outdir = Path(args.results)
    outdir.mkdir(parents=True, exist_ok=True)
    out = outdir / "error_analysis.txt"
    out.write_text("\n".join(lines), encoding="utf-8")
    (outdir / "error_bands.json").write_text(
        json.dumps({"bands": band_rows,
                    "type_counts": {k: len(v) for k, v in types.items()}},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n".join(lines[:12]))
    print("...\n已保存:", out.resolve())


if __name__ == "__main__":
    main()
