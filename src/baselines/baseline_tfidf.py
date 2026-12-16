# -*- coding: utf-8 -*-
"""
基线 1：TF-IDF 字符 n-gram + 余弦相似度检索

中文不做分词，用字符级 1~3-gram 表示，避免引入分词依赖；
查询与标准问答库逐条算余弦相似度，按降序取排名，计算 Recall@k / MRR / Acc@1。

用法（项目根目录）：
  python -m src.baselines.baseline_tfidf --data data/processed --results results
"""
import argparse
import json
import sys
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from ..eval.utils import compute_metrics, load_jsonl

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--results", default="results")
    ap.add_argument("--queries-file", default="",
                    help="自定义查询集（如 hard_test_queries.jsonl），可带路径；"
                         "查询自带 gold 字段时直接用，否则按 qid 展开")
    ap.add_argument("--out", default="", help="结果文件名，默认 tfidf_metrics.json")
    ap.add_argument("--side", choices=["question", "answer"], default="question",
                    help="检索目标文本：库问题（Q-Q）或库答案（Q-A）")
    args = ap.parse_args()

    base = Path(args.data)
    bank = load_jsonl(base / "faq_bank.jsonl")
    ids = [b["id"] for b in bank]
    questions = [b[args.side] for b in bank]
    print("标准问答库大小:", len(bank), "| 检索侧:", args.side)

    vec = TfidfVectorizer(analyzer="char", ngram_range=(1, 3), sublinear_tf=True)
    X = vec.fit_transform(questions)

    answer_of = {b["id"]: b["answer"] for b in bank}
    results = {}
    splits = [("valid", "valid_queries.jsonl"), ("test", "test_queries.jsonl")]
    if args.queries_file:
        splits = [("hard", args.queries_file)]
    for split, fname in splits:
        qpath = Path(fname) if args.queries_file else base / fname
        queries = load_jsonl(qpath)
        qs = [q["query"] for q in queries]
        # 正确 id 集合：查询自带 gold 直接用；否则按标准答案展开（同答案条目都算对）
        gold = [set(q["gold"]) if "gold" in q
                else {b["id"] for b in bank if b["answer"] == answer_of.get(q["qid"])}
                for q in queries]
        Xq = vec.transform(qs)
        sim = cosine_similarity(Xq, X)  # [n_query, n_bank]
        order = [[ids[j] for j in row.argsort()[::-1]] for row in sim]
        m = compute_metrics(order, gold)
        results[split] = m
        print("[{}] n={} {}".format(split, len(qs), m))

    outdir = Path(args.results)
    outdir.mkdir(parents=True, exist_ok=True)
    outfile = outdir / (args.out or "tfidf_metrics.json")
    outfile.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("已保存:", outfile.resolve())


if __name__ == "__main__":
    main()
