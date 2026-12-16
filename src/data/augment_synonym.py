# -*- coding: utf-8 -*-
"""
同义词替换增强：为训练分割的标准问题生成同义改写训练对

- jieba 分词后做 token 级替换（词表为电商客服域内安全近义，如 怎么/如何、可以/能否）
- 只作用于训练分割的库条目（防泄漏）；变体若撞上任何库问题或评估串则丢弃
- 替换后做"能否/能不能 + 吗"的语感清理（能否退货吗 → 能否退货）
- 每条目最多 3 个变体

输出 data/processed/augment_synonym_pairs.jsonl：{"query","qid"}
用法（项目根目录，Python 3.8）：python -m src.data.augment_synonym --data data/processed
"""
import argparse
import json
import sys
from pathlib import Path

import jieba

from ..eval.utils import load_jsonl

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

# 域内安全近义词表（token -> 候选替换）
SYNONYMS = {
    "怎么": ["如何", "怎样"],
    "如何": ["怎么"],
    "怎样": ["怎么"],
    "你们": ["贵店"],
    "贵店": ["你们"],
    "可以": ["能否", "可不可以"],
    "能否": ["可以"],
    "吗": ["呢"],
    "哪些": ["什么"],
    "为什么": ["为啥", "什么原因"],
    "多少钱": ["什么价", "什么价格"],
    "几天": ["多长时间", "多少天"],
    "买": ["购买"],
    "什么时候": ["何时"],
    "多久": ["多长时间"],
}

RUO_WORDS = ("能否", "能不能", "可不可以")  # 带这些词时句尾"吗"可删


def gen_variants(q):
    toks = list(jieba.cut(q))
    variants = set()
    for i, t in enumerate(toks):
        for alt in SYNONYMS.get(t, []):
            if alt == t:
                continue
            new = list(toks)
            new[i] = alt
            v = "".join(new)
            # 语感清理：能否/能不能 + 句尾吗 → 去掉吗
            if any(w in v for w in RUO_WORDS) and v.endswith("吗"):
                v = v[:-1]
            if v != q:
                variants.add(v)
    return sorted(variants)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--max-per-entry", type=int, default=3)
    args = ap.parse_args()

    base = Path(args.data)
    bank = load_jsonl(base / "faq_bank.jsonl")
    all_qids = {b["id"] for b in bank}
    valid_qids = {q["qid"] for q in load_jsonl(base / "valid_queries.jsonl")}
    test_qids = {q["qid"] for q in load_jsonl(base / "test_queries.jsonl")}
    train_qids = all_qids - valid_qids - test_qids
    bank_questions = {b["question"] for b in bank}

    eval_strings = set()
    for f in ("valid_queries.jsonl", "test_queries.jsonl", "hard_test_queries.jsonl"):
        eval_strings |= {q["query"] for q in load_jsonl(base / f)}

    rows, n_entries = [], 0
    for b in bank:
        if b["id"] not in train_qids:
            continue
        variants = [v for v in gen_variants(b["question"])
                    if v not in bank_questions and v not in eval_strings]
        if variants:
            n_entries += 1
            for v in variants[: args.max_per_entry]:
                rows.append({"query": v, "qid": b["id"]})

    outfile = base / "augment_synonym_pairs.jsonl"
    with open(outfile, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("训练条目中可替换的: {0}/{1}".format(n_entries, len(train_qids)))
    print("生成训练对: {} 条".format(len(rows)))
    print("已保存:", outfile.resolve())


if __name__ == "__main__":
    main()
