# -*- coding: utf-8 -*-
"""
报告图表生成（matplotlib，输出 results/figures/）

图 1  figure1.png            两阶段检索系统架构（手绘，直接放入 results/figures/）
图 2  figure2.png            双塔 vs 交叉编码器结构对照（手绘，左=交叉编码器）
图 3  fig3_ce_training.png   交叉编码器训练曲线：loss + hard MRR（含 TF-IDF 参考线）
图 4  fig4_hard_metrics.png  hard 集检索指标（严格/语义双口径 × R@1/R@5/MRR）
图 5  fig5_error_bands.png   按改写距离（sim_q）分段的 top-1 正确率（需先跑 error_analysis.py）

配色：palette.md 槽位 1~6（固定顺序，跨图一致）——TF-IDF 蓝、w2v 橙/青、融合黄、
      双塔品红、CE 绿。文字一律墨色，网格发丝灰；全部输出 ≥2000px 宽。

用法（Python 3.12，项目根目录）：py -3.12 -m src.tools.make_figures --results results
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

# ---- 设计参数（palette.md 槽位 1~6）----
C = {
    "tfidf": "#257de0",     # 槽1 蓝
    "w2v_word": "#f47230",  # 槽2 橙
    "w2v_char": "#00b894",  # 槽3 青
    "fusion": "#f2a600",    # 槽4 黄
    "dual": "#ee7fac",      # 槽5 品红
    "ce": "#008a17",        # 槽6 绿
}
INK = "#191919"
INK2 = "#666666"
GRID = "#e7e7e7"
BASE = "#c2c2c2"
SURFACE = "#ffffff"

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei"],
    "axes.unicode_minus": False,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "text.color": INK,
    "axes.edgecolor": BASE,
    "axes.labelcolor": INK2,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "axes.grid": True,
    "axes.axisbelow": True,
    "legend.frameon": False,
})

# 图 4 的方法顺序（颜色跟实体，槽位固定）
METHODS = [("tfidf", "TF-IDF 字符 n-gram"), ("w2v_char", "word2vec 字符级"),
           ("fusion", "TF-IDF+w2v 融合"), ("dual", "BERT 双塔 v3"),
           ("ce", "交叉编码器（本工作）")]


def load_metrics(results_dir):
    """返回 (strict, sem, ce_hist)。

    strict/sem: {方法: {recall@1, recall@5, mrr}}——四个对比方法取
    eval_final_v3.json（权威口径），CE 取 ce_metrics.json 按 valid MRR 选 epoch。
    """
    strict, sem = {}, {}
    fv = json.loads((results_dir / "final_eval_v3.json").read_text(encoding="utf-8"))["hard"]
    for key in ("tfidf", "w2v_char", "fusion", "dual"):
        strict[key] = fv[key]["exact"]
        sem[key] = fv[key]["sem"]

    ce_hist = []
    hist_file = results_dir / "ce_metrics.json"
    if hist_file.exists():
        ce_hist = json.loads(hist_file.read_text(encoding="utf-8"))
        best = max(ce_hist, key=lambda h: h["exact"]["valid"]["mrr"])
        strict["ce"] = best["exact"]["hard"]
        sem["ce"] = best["sem"]["hard"]
    else:
        print("错误：缺少 ce_metrics.json（请先运行 train_cross_encoder.py 训练）")
        sys.exit(1)
    return strict, sem, ce_hist


def style_ax(ax, ymax=1.0, yticks=(0, 0.2, 0.4, 0.6, 0.8, 1.0)):
    ax.set_ylim(0, ymax)
    ax.set_yticks(list(yticks))
    ax.tick_params(length=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(BASE)
    ax.spines["bottom"].set_color(BASE)


# ---------------- 图 3：CE 训练曲线 ----------------

def fig3_training(results_dir, outdir, ce_hist):
    if not ce_hist:
        print("跳过图 3（无 ce_metrics.json 训练历史）")
        return
    epochs = [h["epoch"] for h in ce_hist]
    losses = [h["train_loss"] for h in ce_hist]
    sem_mrr = [h["sem"]["hard"]["mrr"] for h in ce_hist]
    ex_mrr = [h["exact"]["hard"]["mrr"] for h in ce_hist]
    fv = json.loads((results_dir / "final_eval_v3.json").read_text(encoding="utf-8"))["hard"]
    ref_sem = fv["tfidf"]["sem"]["mrr"]
    ref_ex = fv["tfidf"]["exact"]["mrr"]

    fig, axes = plt.subplots(2, 1, figsize=(6, 4.6), sharex=True)
    fig.subplots_adjust(hspace=0.32, left=0.13, right=0.97, top=0.93, bottom=0.1)
    ax = axes[0]
    ax.plot(epochs, losses, color=C["ce"], lw=2, solid_capstyle="round")
    ax.scatter([epochs[-1]], [losses[-1]], color=C["ce"], s=26, zorder=3)
    ax.text(epochs[-1], losses[-1], "  {0:.3f}".format(losses[-1]),
            va="center", fontsize=8.5, color=INK)
    ax.set_ylabel("训练 loss", fontsize=9.5)
    ax.set_title("交叉编码器训练曲线", fontsize=12, loc="left", color=INK)
    ax.tick_params(labelsize=7.5)
    style_ax(ax, ymax=max(losses) * 1.08,
             yticks=[round(min(losses), 2), round((min(losses) + max(losses)) / 2, 2),
                     round(max(losses), 2)])

    ax = axes[1]
    ax.plot(epochs, sem_mrr, color=C["ce"], lw=2, solid_capstyle="round", label="hard MRR（语义口径）")
    ax.plot(epochs, ex_mrr, color=C["ce"], lw=1.6, ls="--", label="hard MRR（严格口径）")
    ax.scatter([epochs[-1]], [sem_mrr[-1]], color=C["ce"], s=26, zorder=3)
    ax.text(epochs[-1], sem_mrr[-1], "  {0:.3f}".format(sem_mrr[-1]),
            va="center", fontsize=8.5, color=INK)
    ax.axhline(ref_sem, color=INK2, lw=1)
    ax.text(epochs[0], ref_sem + 0.012, "TF-IDF 语义 {0:.3f}".format(ref_sem),
            fontsize=8.5, color=INK2)
    ax.axhline(ref_ex, color=INK2, lw=1, ls=":")
    ax.text(epochs[0], ref_ex - 0.028, "TF-IDF 严格 {0:.3f}".format(ref_ex),
            fontsize=8.5, color=INK2)
    ax.set_ylabel("hard MRR", fontsize=9.5)
    ax.set_xlabel("epoch", fontsize=9.5)
    ax.tick_params(labelsize=7.5)
    style_ax(ax, ymax=1.0)
    ax.legend(fontsize=8.5, loc="lower right")
    out = outdir / "fig3_ce_training.png"
    fig.savefig(out, dpi=340, facecolor=SURFACE)
    plt.close(fig)
    print("已保存:", out.resolve())


# ---------------- 图 4：hard 集双口径检索指标 ----------------

def fig4_hard_metrics(outdir, strict, sem):
    """3 行（指标）× 2 列（口径）网格；6 英寸设计，与 Word 插入宽度一致。"""
    short = {"tfidf": "TF-IDF", "w2v_char": "w2v 字符", "fusion": "融合",
             "dual": "双塔 v3", "ce": "交叉编码器"}
    row_cfg = {"recall@1": (0.4, (0, 0.1, 0.2, 0.3, 0.4)),
               "recall@5": (1.0, (0, 0.2, 0.4, 0.6, 0.8, 1.0)),
               "mrr": (0.6, (0, 0.2, 0.4, 0.6))}
    fig, axes = plt.subplots(3, 2, figsize=(6, 5.2), dpi=340)
    fig.subplots_adjust(wspace=0.16, hspace=0.44, left=0.13, right=0.99,
                        top=0.955, bottom=0.065)
    keys = [k for k, _ in METHODS]
    for r, mname in enumerate(("recall@1", "recall@5", "mrr")):
        ymax, yticks = row_cfg[mname]
        for c, metrics in enumerate((strict, sem)):
            ax = axes[r][c]
            vals = [metrics[k][mname] for k in keys]
            ax.bar(range(len(keys)), vals, width=0.55, color=[C[k] for k in keys])
            for i, v in enumerate(vals):
                ax.text(i, min(v + ymax * 0.05, ymax * 1.02), "{0:.3f}".format(v),
                        ha="center", va="bottom", fontsize=7.5, color=INK)
            if r == 0:
                ax.set_title(("严格口径", "语义口径")[c], fontsize=10.5, color=INK)
            style_ax(ax, ymax=ymax, yticks=yticks)
            ax.tick_params(labelsize=7)
            ax.set_xticks(range(len(keys)))
            ax.set_xticklabels([short[k] for k in keys], rotation=0,
                               ha="center", fontsize=7.5)
    for r, mname in enumerate(("Recall@1", "Recall@5", "MRR")):
        axes[r][0].set_ylabel(mname, fontsize=9.5, color=INK2)
    out = outdir / "fig4_hard_metrics.png"
    fig.savefig(out, dpi=340, facecolor=SURFACE)
    plt.close(fig)
    print("已保存:", out.resolve())


# ---------------- 图 5：改写距离分段 ----------------

def fig5_error_bands(results_dir, outdir):
    band_file = results_dir / "error_bands.json"
    if not band_file.exists():
        print("跳过图 5（先运行 error_analysis.py）")
        return
    bands = json.loads(band_file.read_text(encoding="utf-8"))["bands"]
    xs = ["{0:.2f}~{1:.2f}".format(b["lo"], b["hi"]) for b in bands]
    t = [b["tfidf_acc1"] for b in bands]
    d = [b["ce_acc1"] for b in bands]
    fig, ax = plt.subplots(figsize=(6, 2.9))
    fig.subplots_adjust(left=0.11, right=0.98, top=0.88, bottom=0.14)
    ax.set_title("按改写距离分段的 top-1 正确率（hard 集）", fontsize=11.5, loc="left")
    ax.plot(range(len(xs)), t, color=C["tfidf"], lw=2, marker="o", ms=6,
            solid_capstyle="round", label="TF-IDF")
    ax.plot(range(len(xs)), d, color=C["ce"], lw=2, marker="o", ms=6,
            solid_capstyle="round", label="交叉编码器")
    for i in range(len(xs)):
        ax.text(i, t[i] + 0.02, "{0:.2f}".format(t[i]), ha="center", fontsize=8, color=INK)
        ax.text(i, d[i] - 0.055, "{0:.2f}".format(d[i]), ha="center", fontsize=8, color=INK)
    ax.set_xticks(range(len(xs)))
    ax.set_xticklabels(xs, fontsize=8)
    ax.set_xlabel("问题相似度 sim_q（越小改写得越远）", fontsize=9.5)
    ax.set_ylabel("top-1 正确率", fontsize=9.5)
    ax.tick_params(labelsize=7.5)
    style_ax(ax)
    ax.legend(fontsize=8.5, loc="lower right")
    out = outdir / "fig5_error_bands.png"
    fig.savefig(out, dpi=340, facecolor=SURFACE)
    plt.close(fig)
    print("已保存:", out.resolve())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    args = ap.parse_args()

    results_dir = Path(args.results)
    outdir = results_dir / "figures"
    outdir.mkdir(parents=True, exist_ok=True)

    strict, sem, ce_hist = load_metrics(results_dir)
    fig3_training(results_dir, outdir, ce_hist)
    fig4_hard_metrics(outdir, strict, sem)
    fig5_error_bands(results_dir, outdir)

    # 清理旧编号图（新图已全部生成）
    for f in ("fig1_arch_two_stage.png", "fig2_dual_vs_ce.png",
              "fig1_hard_metrics.png", "fig1b_hard_sem.png",
              "fig2_ce_training.png", "fig3_error_bands.png"):
        p = outdir / f
        if p.exists():
            p.unlink()
            print("已删除旧图:", p.name)


if __name__ == "__main__":
    main()
