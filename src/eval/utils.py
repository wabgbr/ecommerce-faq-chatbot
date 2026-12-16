# -*- coding: utf-8 -*-
"""共用工具：jsonl 读取、检索评估指标（Recall@k / MRR / Acc@1）"""
import json


def load_jsonl(path):
    items = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def compute_metrics(ranked_qids, gold_qids, ks=(1, 5, 10)):
    """ranked_qids: 每个查询按相似度降序的候选 id 列表；
    gold_qids: 每个查询的正确 id 集合（同答案的多个库条目都算对，避免答案重复导致的漏判）。"""
    assert len(ranked_qids) == len(gold_qids)
    n = len(gold_qids)
    out = {}
    for k in ks:
        hits = sum(1 for r, g in zip(ranked_qids, gold_qids) if any(x in r[:k] for x in g))
        out["recall@{}".format(k)] = hits / n
    mrr = 0.0
    for r, g in zip(ranked_qids, gold_qids):
        best = min((r.index(x) for x in g if x in r), default=None)
        if best is not None:
            mrr += 1.0 / (best + 1)
    out["mrr"] = mrr / n
    out["acc@1"] = sum(1 for r, g in zip(ranked_qids, gold_qids) if r and any(r[0] == x for x in g)) / n
    return out
