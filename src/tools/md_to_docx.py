# -*- coding: utf-8 -*-
"""
Markdown → Word 转换（大作业报告专用）

支持：1~4 级标题、表格、图片（居中嵌入 + 图题）、粗体/行内代码、无序/有序列表、
块引用（"L = ..."公式行）、代码块（等宽字体）、分隔线。

用法（Python 3.12，项目根目录）：
  py -3.12 -m src.tools.md_to_docx --md docs/大作业报告.md --out docs/大作业报告.docx
"""
import argparse
import re
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

BODY_FONT = "微软雅黑"
INK = RGBColor(0x19, 0x19, 0x19)

# LaTeX 符号 → Word 纯文本（md 中公式用 $...$ 便于渲染，Word 不支持数学排版）
_LATEX_REPL = [
    (r"\\frac\{([^{}]*)\}\{([^{}]*)\}", r"\1/\2"),
    (r"\\left", ""), (r"\\right", ""), (r"\\;", " "), (r"\\!", ""),
    (r"\\cdot", "·"), (r"\\times", "×"),
    (r"\\tau", "τ"), (r"\\alpha", "α"), (r"\\sigma", "σ"),
    (r"\\sum", "Σ"), (r"\\exp", "exp"), (r"\\log", "log"),
    (r"\\dots", "…"), (r"\\pi", "π"),
    (r"_\{(.*?)\}", r"\1"),
    (r"\^\{([^}]*)\}", r"\1"),
    (r"\\", ""),
]


def latex_clean(s):
    s = s.replace("$", "")
    for pat, rep in _LATEX_REPL:
        s = re.sub(pat, rep, s)
    return s


def set_font(run, size=10.5, bold=False, mono=False):
    run.font.name = "Consolas" if mono else BODY_FONT
    run._element.rPr.rFonts.set(qn("w:eastAsia"), BODY_FONT)
    run.font.size = Pt(size - 1 if mono else size)
    run.font.bold = bold
    run.font.color.rgb = INK


def add_runs(par, text, size=10.5):
    """解析 **bold** 与 `code` 行内标记；清理 LaTeX 符号。"""
    for tok in re.split(r"(\*\*.+?\*\*|`.+?`)", text):
        if not tok:
            continue
        tok = latex_clean(tok)
        if tok.startswith("**") and tok.endswith("**"):
            set_font(par.add_run(tok[2:-2]), size, bold=True)
        elif tok.startswith("`") and tok.endswith("`"):
            set_font(par.add_run(tok[1:-1]), size, mono=True)
        else:
            set_font(par.add_run(tok), size)


def add_table(doc, rows):
    n_cols = max(len(r) for r in rows)
    table = doc.add_table(rows=len(rows), cols=n_cols)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, row in enumerate(rows):
        for j in range(n_cols):
            cell = table.cell(i, j)
            text = row[j].strip() if j < len(row) else ""
            par = cell.paragraphs[0]
            par.paragraph_format.space_before = Pt(1)
            par.paragraph_format.space_after = Pt(1)
            add_runs(par, text, size=9.5)
            if i == 0:
                for r in par.runs:
                    r.font.bold = True
    doc.add_paragraph().paragraph_format.space_after = Pt(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--md", default="docs/大作业报告.md")
    ap.add_argument("--out", default="docs/大作业报告.docx")
    args = ap.parse_args()

    lines = Path(args.md).read_text(encoding="utf-8").splitlines()
    doc = Document()
    # 页边距与默认样式
    for sec in doc.sections:
        sec.left_margin = Cm(2.5)
        sec.right_margin = Cm(2.5)
        sec.top_margin = Cm(2.5)
        sec.bottom_margin = Cm(2.5)
    normal = doc.styles["Normal"]
    normal.font.name = BODY_FONT
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), BODY_FONT)
    normal.font.size = Pt(10.5)

    i = 0
    while i < len(lines):
        line = lines[i].rstrip()
        # 表格
        if line.startswith("|") and i + 1 < len(lines) and re.match(r"^\|[\s:\-|]+\|?$", lines[i + 1]):
            rows = []
            j = i
            while j < len(lines) and lines[j].strip().startswith("|"):
                if not re.match(r"^\|[\s:\-|]+\|?$", lines[j]):
                    rows.append([c.strip() for c in lines[j].strip().strip("|").split("|")])
                j += 1
            add_table(doc, rows)
            i = j
            continue
        # 图片
        m = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", line)
        if m:
            caption, img = m.group(1), Path(args.md).parent / m.group(2)
            par = doc.add_paragraph()
            par.alignment = WD_ALIGN_PARAGRAPH.CENTER
            par.add_run().add_picture(str(img), width=Cm(15.2))
            cap = doc.add_paragraph()
            cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
            set_font(cap.add_run(caption), size=9)
            i += 1
            continue
        # 标题
        m = re.match(r"^(#{1,4})\s+(.*)$", line)
        if m:
            level, text = len(m.group(1)), m.group(2)
            par = doc.add_paragraph(style="Heading {}".format(level))
            add_runs(par, text, size={1: 17, 2: 14, 3: 12, 4: 11}[level])
            i += 1
            continue
        # 分隔线
        if re.match(r"^-{3,}$", line.strip()):
            doc.add_paragraph()
            i += 1
            continue
        # 代码块
        if line.strip().startswith("```"):
            i += 1
            buf = []
            while i < len(lines) and not lines[i].strip().startswith("```"):
                buf.append(lines[i])
                i += 1
            par = doc.add_paragraph()
            par.paragraph_format.left_indent = Cm(0.5)
            set_font(par.add_run(latex_clean("\n".join(buf))), size=9, mono=True)
            i += 1
            continue
        # 列表
        m = re.match(r"^(\s*)([-*]|\d+[.)])\s+(.*)$", line)
        if m:
            ordered = m.group(2)[0].isdigit()
            par = doc.add_paragraph(style="List Number" if ordered else "List Bullet")
            add_runs(par, m.group(3), size=10.5)
            i += 1
            continue
        # 块引用（公式等）
        if line.startswith(">"):
            par = doc.add_paragraph()
            par.paragraph_format.left_indent = Cm(0.8)
            add_runs(par, line.lstrip("> "), size=10.5)
            i += 1
            continue
        # 空行 / 普通段落
        if not line.strip():
            i += 1
            continue
        par = doc.add_paragraph()
        par.paragraph_format.space_after = Pt(4)
        add_runs(par, line, size=10.5)
        i += 1

    doc.save(args.out)
    print("已保存:", Path(args.out).resolve())


if __name__ == "__main__":
    main()
