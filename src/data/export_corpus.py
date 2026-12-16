# -*- coding: utf-8 -*-
"""
导出 SimCSE 预训练语料：标准库问题/答案 + 训练查询 + 原始数据问题/答案
（一行一句，data/processed/simcse_corpus.jsonl；供 Python 3.12 的 pretrain_simcse.py 使用）
用法（项目根目录，Python 3.8）：python -m src.data.export_corpus --data data/processed --raw data/raw/网店客服回复数据集.xlsx
"""
import argparse
import json
import sys
from pathlib import Path

from .preprocess import load_excel_auto, clean_question, clean_answer
from ..eval.utils import load_jsonl

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--raw", default="data/raw/网店客服回复数据集.xlsx")
    ap.add_argument("--out", default="data/processed/simcse_corpus.jsonl")
    args = ap.parse_args()

    base = Path(args.data)
    texts = []
    for b in load_jsonl(base / "faq_bank.jsonl"):
        texts += [b["question"], b["answer"]]
    texts += [q["query"] for q in load_jsonl(base / "train_pairs.jsonl")]
    for q, a, _ in load_excel_auto(args.raw):
        qc, ac = clean_question(q), clean_answer(a)
        if qc:
            texts.append(qc)
        if ac:
            texts.append(ac)
    seen, uniq = set(), []
    for t in texts:
        if t and t not in seen:
            seen.add(t)
            uniq.append(t)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for t in uniq:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    print("导出 {} 句（去重后）→ {}".format(len(uniq), out.resolve()))


if __name__ == "__main__":
    main()
