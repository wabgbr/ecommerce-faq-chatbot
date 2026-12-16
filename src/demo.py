# -*- coding: utf-8 -*-
"""
Demo：电商客服 FAQ 自动问答（Gradio 网页界面，录屏用）

两种检索系统（--system）：
  ce   两阶段：TF-IDF 粗召回 top-50 → 交叉编码器精排（最终系统）
  dual 双塔句向量检索（对比实验用）

用法（Python 3.12 环境，项目根目录）：
  python -m src.demo --system ce --data data/processed --ckpt models/cross_encoder_best.pt
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

from .eval.utils import load_jsonl

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass


def load_model(ckpt_path, device):
    from .dual_tower.train_dual_tower import DualTower
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    args = ckpt["args"]
    if args.get("hf_endpoint"):
        os.environ["HF_ENDPOINT"] = args["hf_endpoint"]
    model = DualTower(args["backbone"], pool=args["pool"], proj_dim=args["proj_dim"])
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    return model, args


@torch.no_grad()
def encode(model, tok, texts, device, batch_size, max_len):
    outs = []
    for i in range(0, len(texts), batch_size):
        enc = tok(texts[i:i + batch_size], padding=True, truncation=True,
                  max_length=max_len, return_tensors="pt")
        outs.append(model.encode(enc["input_ids"].to(device),
                                 enc["attention_mask"].to(device)).cpu())
    return torch.cat(outs, dim=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--system", choices=("ce", "dual"), default="ce")
    ap.add_argument("--ckpt", default=None,
                    help="默认：ce→models/cross_encoder_best.pt，dual→models/dual_tower_best.pt")
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.ckpt is None:
        args.ckpt = ("models/cross_encoder_best.pt" if args.system == "ce"
                     else "models/dual_tower_best.pt")
    print("加载模型:", args.ckpt, "| 系统:", args.system, "| 设备:", device)

    bank = load_jsonl(Path(args.data) / "faq_bank.jsonl")
    bank_texts = [b["question"] for b in bank]

    if args.system == "ce":
        from .cross_encoder.train_cross_encoder import CrossEncoder
        ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
        targs = ckpt["args"]
        if targs.get("hf_endpoint"):
            os.environ["HF_ENDPOINT"] = targs["hf_endpoint"]
        model = CrossEncoder(targs["backbone"])
        model.load_state_dict(ckpt["model"])
        model.to(device).eval()
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(targs["backbone"])
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity
        vec = TfidfVectorizer(analyzer="char", ngram_range=(1, 3), sublinear_tf=True)
        X = vec.fit_transform(bank_texts)
        print("TF-IDF 召回器就绪（标准库 {} 条）".format(len(bank)))

        LOW_CONF_TH = 0.05  # top-1 原始匹配分数低于此值时提示转人工

        @torch.no_grad()
        def answer(query):
            if not query.strip():
                return "请输入问题，例如：怎么退货？"
            q = query.strip()
            sim = cosine_similarity(vec.transform([q]), X)[0]
            cand_idx = sim.argsort()[::-1][:50]
            enc = tok([[q, bank_texts[j]] for j in cand_idx], padding=True,
                      truncation=True, max_length=targs["max_len"], return_tensors="pt")
            scores = model.score(enc["input_ids"].to(device),
                                 enc["attention_mask"].to(device)).cpu()
            order = scores.argsort(descending=True)[:args.top_k]
            lines = []
            for rank, k in enumerate(order, 1):
                j = cand_idx[k]
                b = bank[j]
                p = float(torch.sigmoid(scores[k]))  # 模型置信度（sigmoid 输出，0~1）
                lines.append("【{0}】问题：{1}\n回复：{2}\n（匹配度 {3:.1%}）".format(
                    rank, b["question"], b["answer"], p))
            if float(torch.sigmoid(scores[order[0]])) < LOW_CONF_TH:
                lines.append("⚠ 匹配置信度较低，以上结果仅供参考，可联系人工客服确认")
            return "\n\n".join(lines)
        intro = ("两阶段检索：TF-IDF 召回 top-50 + 交叉编码器精排，"
                 "从 {} 条常见问题中检索最匹配的客服回复"
                 "（匹配度为模型置信度，数值越大越有把握）。".format(len(bank)))
    else:
        model, targs = load_model(args.ckpt, device)
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(targs["backbone"])
        print("编码标准库 {} 条…".format(len(bank)))
        X = encode(model, tok, bank_texts, device, 64, targs["max_len"])

        def answer(query):
            if not query.strip():
                return "请输入问题，例如：怎么退货？"
            Xq = encode(model, tok, [query.strip()], device, 64, targs["max_len"])
            sim = (Xq @ X.T)[0]
            order = sim.argsort(descending=True)[:args.top_k]
            lines = []
            for rank, j in enumerate(order, 1):
                b = bank[j]
                lines.append("【{0}】问题：{1}\n回复：{2}\n（相似度 {3:.3f}）".format(
                    rank, b["question"], b["answer"], sim[j]))
            return "\n\n".join(lines)
        intro = ("基于对比学习训练的 BERT 双塔检索模型，从 {} 条常见问题中"
                 "检索最匹配的客服回复。".format(len(bank)))

    import gradio as gr
    with gr.Blocks(title="电商客服 FAQ 自动问答") as app:
        gr.Markdown("# 电商客服 FAQ 自动问答\n" + intro)
        inp = gr.Textbox(label="您的问题", placeholder="例如：我买的商品不满意，想退货")
        btn = gr.Button("问一问")
        out = gr.Textbox(label="客服回复", lines=10)
        btn.click(answer, inputs=inp, outputs=out)
        inp.submit(answer, inputs=inp, outputs=out)
        gr.Examples(["怎么退货？", "商品坏了能换吗", "几天能收到货", "支持微信付款吗"],
                    inputs=inp)
    app.launch(server_port=args.port)


if __name__ == "__main__":
    main()
