# -*- coding: utf-8 -*-
"""
FAQ 数据预处理：解析 → 清洗 → 去重 → 同义增强 → 切分训练/验证/测试集

支持两种输入：
  1. ecomqa : HuggingFace Chinese-EcomQA 的 jsonl（prompt 内嵌 query，gt 为答案）
  2. excel  : 网店客服回复数据集等 Excel 问答对（自动探测问题/回答列）

输出（data/processed/）：
  faq_bank.jsonl      标准问答库 {"id","question","answer","task"}
  train_pairs.jsonl   训练正样本对 {"query","qid"}（query 为增强变体）
  valid_queries.jsonl 验证查询 {"query","qid"}
  test_queries.jsonl  测试查询 {"query","qid"}
  stats.txt           统计报告

设计要点：
  - 标准问答库按"答案"去重；同一答案的多个不同问题 = 天然同义正样本
  - 增强模板分两组：训练模板 vs 测试模板（测试用训练时未见过的改写方式，检验泛化）
  - 测试查询排除与标准问题完全相同的字符串（避免平凡匹配）

用法：
  python src/preprocess.py --input data/raw/ChineseEcomQA.jsonl --format ecomqa
  python src/preprocess.py --input data/raw/xxx.xlsx --format excel
"""
import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

try:  # Windows 控制台 UTF-8，避免中文乱码
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

QUERY_PAT = re.compile(r"\*\*\*query\*\*\*[：:]\s*(.*?)\*\*\*答案\*\*\*")
TRAIL_PARTICLES = re.compile(
    r"(什么|怎么样|如何|哪些|多少|多少钱|吗|呢|么|呀|啊|为啥|为什么)[？?！!。，,\s]*$"
)

# ---- 增强模板：两组刻意分开，测试组训练时不可见 ----
TRAIN_TEMPLATES = [
    "{0}",
    "请问{0}",
    "我想问一下{0}",
    "你好，{0}",
    "麻烦问一下{0}",
]
TEST_TEMPLATES = [
    "想问一下{0}",
    "请问一下{0}",
    "问个问题：{0}",
]
CASUAL_CHARS = "的了呀啊哦呢嘛罢呗"  # 随机删字用的口语虚字


# ---------------- 读取 ----------------

def load_ecomqa(path):
    """解析 Chinese-EcomQA jsonl：每行 prompt 内嵌 query，gt 为答案。"""
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            m = QUERY_PAT.search(d.get("prompt", ""))
            q = m.group(1).strip() if m else ""
            a = d.get("gt", "").strip()
            task = d.get("task", "")
            if q and a:
                rows.append((q, a, task))
    return rows


def load_excel_auto(path):
    """读取 Excel 问答对，自动探测问题/回答列。"""
    import pandas as pd

    df = pd.read_excel(path)
    cols = [str(c).strip() for c in df.columns]
    q_col = _find_col(cols, ["问题", "提问", "用户问题", "咨询", "query", "question"])
    a_col = _find_col(cols, ["答案", "回答", "回复", "话术", "标准回答", "answer", "response"])
    if q_col is None or a_col is None:
        print("未能自动识别问题/回答列，实际列名为：", cols)
        sys.exit(1)
    rows = []
    for _, r in df.iterrows():
        q, a = str(r[q_col]).strip(), str(r[a_col]).strip()
        if q and a and q != "nan" and a != "nan":
            rows.append((q, a, ""))
    return rows


def _find_col(cols, candidates):
    for c in cols:
        if any(cand in c.lower() for cand in candidates):
            return c
    return None


# ---------------- 清洗 ----------------

def clean_question(q):
    q = q.strip()
    q = re.sub(r"\s+", " ", q)
    q = re.sub(r"[。.!！]+$", "", q)
    return q


def clean_answer(a):
    a = a.strip()
    a = re.sub(r"\s+", " ", a)
    return a


def trim_answer_overlap(q, a):
    """答案常把问题复述一遍（如 gt=问题前缀+补充），去掉与问题的公共前缀。"""
    qq = TRAIL_PARTICLES.sub("", clean_question(q))
    for i in range(len(qq), max(0, len(qq) // 2) - 1, -1):
        if a.startswith(qq[:i]):
            rest = a[i:].lstrip("，,。;； ")
            return rest if rest else a
    return a


# ---------------- 增强 ----------------

def _casual_variants(q, rng):
    """口语化变体：什么→啥、您/你互换、删虚字。测试组专用。"""
    out = set()
    out.add(q.replace("什么", "啥"))
    if "您" in q:
        out.add(q.replace("您", "你"))
    if "你" in q:
        out.add(q.replace("你", "您"))
    # 随机删 1~2 个口语虚字
    pos = [i for i, ch in enumerate(q) if ch in CASUAL_CHARS]
    rng.shuffle(pos)
    for k in range(1, min(3, len(pos) + 1)):
        drop = set(pos[:k])
        out.add("".join(ch for i, ch in enumerate(q) if i not in drop))
    return out


def _apply_template(t, q):
    """模板套用：去尾部标点再拼接，保证标点干净。"""
    qq = clean_question(q).rstrip("？?！!")
    return t.format(qq) + "？"


def make_variants(q, rng, mode):
    """为一个标准问题生成变体。mode: train / test。"""
    if mode == "train":
        return [_apply_template(t, q) for t in TRAIN_TEMPLATES]
    out = [_apply_template(t, q) for t in TEST_TEMPLATES]
    out += list(_casual_variants(clean_question(q), rng))
    return out


# ---------------- 主流程 ----------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="原始数据文件路径")
    ap.add_argument("--format", choices=["ecomqa", "excel", "auto"], default="auto")
    ap.add_argument("--outdir", default="data/processed")
    ap.add_argument("--train-variants", type=int, default=3,
                    help="每个标准问题取几个训练模板变体")
    ap.add_argument("--max-bank", type=int, default=0,
                    help="标准问答库上限（>0 时随机抽样，用于控制实验规模）")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    inpath = Path(args.input)
    if args.format == "auto":
        args.format = "ecomqa" if inpath.suffix == ".jsonl" else "excel"
    print(f"[1/5] 读取数据（format={args.format}）：{inpath}")
    rows = load_ecomqa(inpath) if args.format == "ecomqa" else load_excel_auto(inpath)

    # 清洗 + 去问题前缀
    print("[2/5] 清洗与去重")
    cleaned = []
    for q, a, task in rows:
        qc = clean_question(q)
        ac = clean_answer(a)
        if not qc or not ac:
            continue
        ac = trim_answer_overlap(qc, ac)
        cleaned.append((qc, ac, task))
    n_raw = len(rows)
    n_valid = len(cleaned)

    # 问题级去重
    seen_q = set()
    q_dedup = []
    for q, a, t in cleaned:
        if q not in seen_q:
            seen_q.add(q)
            q_dedup.append((q, a, t))
    n_q_dup = n_valid - len(q_dedup)

    # 按答案分组：同答案的不同问题 = 天然同义正样本
    by_answer = {}
    for q, a, t in q_dedup:
        by_answer.setdefault(a, []).append(q)
    groups = list(by_answer.values())
    n_nat_pos = sum(len(g) - 1 for g in groups)

    # 标准问答库：每个答案一条，代表问题取最短的（更简洁规范）
    bank = []
    natural_pos = []  # (问题, bank_id)
    for i, (a, qs) in enumerate(by_answer.items()):
        rep = min(qs, key=len)
        bid = "q{:05d}".format(i)
        bank.append({"id": bid, "question": rep, "answer": a, "task": ""})
        for q in qs:
            if q != rep:
                natural_pos.append((q, bid))
    # 补上 task（从原始行里查代表问题对应的 task）
    task_of_q = {q: t for q, a, t in q_dedup}
    for b in bank:
        b["task"] = task_of_q.get(b["question"], "")

    # 可选：抽样控制库规模（大语料时保持实验可控、结果可复现）
    if args.max_bank and len(bank) > args.max_bank:
        rng.shuffle(bank)
        bank = bank[: args.max_bank]
        keep_ids = {b["id"] for b in bank}
        natural_pos = [(q, bid) for q, bid in natural_pos if bid in keep_ids]
        print("   库抽样至 {} 条（--max-bank）".format(len(bank)))

    # 切分：库 id 70/15/15
    print("[3/5] 切分训练/验证/测试")
    ids = [b["id"] for b in bank]
    rng.shuffle(ids)
    n = len(ids)
    i1, i2 = int(n * 0.7), int(n * 0.85)
    train_ids, valid_ids, test_ids = set(ids[:i1]), set(ids[i1:i2]), set(ids[i2:])
    question_of = {b["id"]: b["question"] for b in bank}

    train_pairs, valid_q, test_q = [], [], []
    for b in bank:
        bid, q = b["id"], b["question"]
        if bid in train_ids:
            for v in make_variants(q, rng, "train")[: args.train_variants]:
                if v != q:
                    train_pairs.append({"query": v, "qid": bid})
        elif bid in valid_ids:
            for v in make_variants(q, rng, "test"):
                if v != q:
                    valid_q.append({"query": v, "qid": bid})
        else:
            for v in make_variants(q, rng, "test"):
                if v != q:
                    test_q.append({"query": v, "qid": bid})
    # 天然同义正样本按各自库 id 的归属入对应集合
    for q, bid in natural_pos:
        if bid in train_ids:
            if q != question_of[bid]:
                train_pairs.append({"query": q, "qid": bid})
        elif bid in valid_ids:
            valid_q.append({"query": q, "qid": bid})
        else:
            test_q.append({"query": q, "qid": bid})

    # 写入
    print("[4/5] 写入 data/processed/")
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(outdir / "faq_bank.jsonl", bank)
    _write_jsonl(outdir / "train_pairs.jsonl", train_pairs)
    _write_jsonl(outdir / "valid_queries.jsonl", valid_q)
    _write_jsonl(outdir / "test_queries.jsonl", test_q)

    # 统计
    print("[5/5] 统计报告")
    task_dist = Counter(b["task"] for b in bank)
    lens_q = [len(b["question"]) for b in bank]
    lens_a = [len(b["answer"]) for b in bank]
    stats = [
        f"输入文件: {inpath}",
        f"原始行数: {n_raw}",
        f"清洗后有效问答对: {n_valid}",
        f"问题去重删除: {n_q_dup}",
        f"标准问答库大小（答案唯一）: {len(bank)}",
        f"天然同义正样本数（同答案不同问题）: {n_nat_pos}",
        f"任务类型分布: {dict(task_dist)}",
        f"平均问题长度: {sum(lens_q)/len(lens_q):.1f} 字符",
        f"平均答案长度: {sum(lens_a)/len(lens_a):.1f} 字符",
        f"训练正样本对: {len(train_pairs)}",
        f"验证查询: {len(valid_q)}",
        f"测试查询: {len(test_q)}",
    ]
    stats_text = "\n".join(stats)
    print(stats_text)
    (outdir / "stats.txt").write_text(stats_text + "\n", encoding="utf-8")
    print(f"\n完成。产物在 {outdir.resolve()}")


def _write_jsonl(path, items):
    with open(path, "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
