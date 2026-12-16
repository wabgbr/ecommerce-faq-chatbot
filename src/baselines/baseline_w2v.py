# -*- coding: utf-8 -*-
"""
基线 2：word2vec 句向量 + 余弦相似度检索

- jieba 分词，gensim skip-gram 在问答语料上训练词向量
  （语料 = 标准库问题 + 训练查询 + 原始数据的全部问题与答案，均为无标注文本）
- 句向量三种口径：
    mean  词向量平均（教科书基线）
    sif   SIF 加权平均（Arora et al. 2017：a/(a+p(w)) 压低高频词）
    sif_pc SIF + 去除第一主成分（原文完整做法）
- 检索口径与 TF-IDF 基线一致（对标准库 3000 条排序，Recall@k/MRR/Acc@1）

用法（项目根目录）：
  python -m src.baselines.baseline_w2v --data data/processed --raw "data/raw/网店客服回复数据集.xlsx" --results results
"""
import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import jieba
import numpy as np
from gensim.models import Word2Vec

from ..data.preprocess import load_excel_auto, clean_question, clean_answer
from ..eval.utils import compute_metrics, load_jsonl

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass


TOKEN_UNIT = "word"  # 运行时可被 main 覆盖：word=jieba 分词，char=单字符


def tokenize(text):
    if TOKEN_UNIT == "char":
        return [c for c in text if not c.isspace()]
    return [w for w in jieba.cut(text) if not w.isspace()]


def load_corpus(base, raw_path):
    """问答语料：库问题 + 训练查询 + 原始数据的全部问题与答案（无标注文本）。"""
    texts = [b["question"] for b in load_jsonl(base / "faq_bank.jsonl")]
    texts += [q["query"] for q in load_jsonl(base / "train_pairs.jsonl")]
    if raw_path:
        for q, a, _ in load_excel_auto(raw_path):
            qc, ac = clean_question(q), clean_answer(a)
            if qc:
                texts.append(qc)
            if ac:
                texts.append(ac)
    return texts


def sentence_vec(tokens, wv, pool):
    """pool: 'mean' 字符串；或 (weight, u) 元组表示 SIF 池化（u 可能为 None）。"""
    if isinstance(pool, tuple):
        weight, u = pool  # u 可能为 None
        a = 1e-3
        vs, ws = [], []
        for w in tokens:
            if w in wv:
                vs.append(wv[w])
                ws.append(a / (a + weight.get(w, 1.0)))
        if not vs:
            return np.zeros(wv.vector_size)
        v = np.sum(np.asarray(vs) * np.asarray(ws)[:, None], axis=0) / (len(vs) + 1e-9)
        if u is not None:
            v = v - u * (u @ v)  # 去掉第一主成分方向（u 为 1-D 单位向量）
        return v / (np.linalg.norm(v) + 1e-9)
    vs = [wv[w] for w in tokens if w in wv]
    if not vs:
        return np.zeros(wv.vector_size)
    v = np.mean(vs, axis=0)
    return v / (np.linalg.norm(v) + 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--raw", default="data/raw/网店客服回复数据集.xlsx",
                    help="原始问答对（问题+答案都进词向量语料）")
    ap.add_argument("--results", default="results")
    ap.add_argument("--vector-size", type=int, default=200)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--token", choices=["word", "char"], default="word",
                    help="word=jieba 分词，char=单字符（中文短文本常更强）")
    ap.add_argument("--out", default="w2v_metrics.json", help="结果文件名")
    args = ap.parse_args()

    global TOKEN_UNIT
    TOKEN_UNIT = args.token

    base = Path(args.data)

    # [1/4] 语料与分词
    print("[1/4] 构建问答语料并分词")
    corpus = load_corpus(base, args.raw)
    print("  原始句数:", len(corpus))
    seen = set()
    corpus = [t for t in corpus if not (t in seen or seen.add(t))]  # 去重（不改变顺序）
    print("  去重后句数:", len(corpus))
    sentences = [tokenize(t) for t in corpus]
    words = [w for s in sentences for w in s]
    print("  词表大小: {0}（去重 {1}）".format(len(words), len(set(words))))

    # [2/4] 训练 word2vec
    print("[2/4] 训练 word2vec（skip-gram, dim={0}, epochs={1}）".format(
        args.vector_size, args.epochs))
    model = Word2Vec(
        sentences, vector_size=args.vector_size, window=5, min_count=1,
        sg=1, negative=10, workers=1, epochs=args.epochs, seed=42,
    )
    wv = model.wv
    # 词频（SIF 用）
    wfreq = Counter(words)
    tot = len(words)
    weight = {w: c / tot for w, c in wfreq.items()}
    # SIF 第一主成分：在语料句向量上求
    u = None
    try:
        pool0 = (weight, None)
        Xc = np.stack([sentence_vec(s, wv, pool0) for s in sentences[:5000]])
        Xc = Xc - Xc.mean(axis=0, keepdims=True)
        _, _, vt = np.linalg.svd(Xc, full_matrices=False)
        u = vt[0]
        print("  SIF 第一主成分已估计")
    except Exception as e:
        print("  跳过主成分估计:", e)

    modeldir = Path("models")
    modeldir.mkdir(parents=True, exist_ok=True)
    model.save(str(modeldir / "w2v_{0}.model".format(args.token)))

    # [3/4] 检索评估
    print("[3/4] 检索评估")
    bank = load_jsonl(base / "faq_bank.jsonl")
    ids = [b["id"] for b in bank]
    answer_of = {b["id"]: b["answer"] for b in bank}
    q_tok = [tokenize(b["question"]) for b in bank]

    results = {}
    split_files = [("valid", base / "valid_queries.jsonl"),
                   ("test", base / "test_queries.jsonl"),
                   ("hard", base / "hard_test_queries.jsonl")]
    variants = [("mean", "mean"), ("sif", (weight, None)), ("sif_pc", (weight, u))]
    for split, qpath in split_files:
        if not qpath.exists():
            continue
        queries = load_jsonl(qpath)
        qs = [q["query"] for q in queries]
        gold = [set(q["gold"]) if "gold" in q
                else {b["id"] for b in bank if b["answer"] == answer_of.get(q["qid"])}
                for q in queries]
        for vname, vpool in variants:
            X = np.stack([sentence_vec(t, wv, vpool) for t in q_tok])
            Xq = np.stack([sentence_vec(tokenize(q), wv, vpool) for q in qs])
            sim = Xq @ X.T
            order = [[ids[j] for j in row.argsort()[::-1]] for row in sim]
            m = compute_metrics(order, gold)
            results["{0}_{1}".format(split, vname)] = m
            print("  [{0}/{1}] n={2} {3}".format(split, vname, len(qs), m))

    # [4/4] 保存
    outdir = Path(args.results)
    outdir.mkdir(parents=True, exist_ok=True)
    outfile = outdir / args.out
    outfile.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("已保存:", outfile.resolve())


if __name__ == "__main__":
    main()
