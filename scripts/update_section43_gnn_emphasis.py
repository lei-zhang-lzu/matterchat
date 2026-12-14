"""更新已插入的 4.3 节，突出 GNN 介绍（替换 4.3 与 4.4 之间的正文）。"""
from __future__ import annotations

import shutil
import sys
from datetime import datetime
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, RGBColor
from docx.text.paragraph import Paragraph

# 复用 insert 脚本中的块定义
sys.path.insert(0, str(Path(__file__).resolve().parent))
from insert_section43_before_summary import (  # noqa: E402
    NEW_SUMMARY_EXTENSION,
    ORIGINAL_SUMMARY,
    _section43_blocks,
)

DESKTOP = Path(r"C:\Users\lzu\Desktop")
CANDIDATES = [
    DESKTOP / "结构智能设计_续写4.3.docx",
    DESKTOP / "结构智能设计.docx",
]
OUT_ALT = DESKTOP / "结构智能设计_续写4.3_GNN.docx"


def _style_run(run, size=12, east_asia="宋体", color=None):
    run.font.name = "Times New Roman"
    run.font.size = Pt(size)
    r = run._element.get_or_add_rPr()
    r.rFonts.set(qn("w:eastAsia"), east_asia)
    if color:
        run.font.color.rgb = color


def _delete_paragraph(para: Paragraph) -> None:
    el = para._element
    el.getparent().remove(el)


def _make_para_element(parent) -> Paragraph:
    return Paragraph(OxmlElement("w:p"), parent)


def _add_body_after(ref: Paragraph, text: str) -> Paragraph:
    new_para = _make_para_element(ref._parent)
    ref._p.addnext(new_para._p)
    run = new_para.add_run(text)
    _style_run(run)
    new_para.paragraph_format.first_line_indent = Pt(24)
    new_para.paragraph_format.line_spacing = 1.5
    return new_para


def _add_figure_after(ref: Paragraph, caption: str) -> Paragraph:
    new_para = _make_para_element(ref._parent)
    ref._p.addnext(new_para._p)
    new_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = new_para.add_run(f"【此处插入插图】\n{caption}")
    _style_run(run, size=10.5, color=RGBColor(0x88, 0x88, 0x88))
    return new_para


def main() -> None:
    src = next((p for p in CANDIDATES if p.exists()), None)
    if src is None:
        print("未找到文档", file=sys.stderr)
        sys.exit(1)

    backup = DESKTOP / f"结构智能设计_备份_{datetime.now():%Y%m%d_%H%M%S}.docx"
    shutil.copy2(src, backup)
    print(f"已备份: {backup}")

    doc = Document(str(src))
    paras = doc.paragraphs

    idx_43 = idx_44 = None
    for i, p in enumerate(paras):
        t = p.text.strip()
        if t.startswith("4.3 晶体材料"):
            idx_43 = i
        if t.startswith("4.4 小结"):
            idx_44 = i
            break

    if idx_43 is None or idx_44 is None:
        print("未找到 4.3/4.4 边界，请先运行 insert_section43_before_summary.py", file=sys.stderr)
        sys.exit(1)

    # 删除 4.3 标题与 4.4 小结之间的段落（保留 4.3 标题）
    to_delete = [paras[i] for i in range(idx_43 + 1, idx_44)]
    for p in to_delete:
        _delete_paragraph(p)

    # 重新定位 4.3 标题段
    heading = None
    for p in doc.paragraphs:
        if p.text.strip().startswith("4.3 晶体材料"):
            heading = p
            break

    anchor = heading
    blocks = _section43_blocks()
    # 跳过 heading 块，只插入 body/figure；按正序 addnext
    for kind, content in reversed([b for b in blocks if b[0] != "heading"]):
        if kind == "figure":
            anchor = _add_figure_after(anchor, content)
        else:
            anchor = _add_body_after(anchor, content)

    # 更新 4.4 小结正文
    for p in doc.paragraphs:
        t = p.text.strip()
        if t.startswith("基于三维六切向反手性超材料") and "R2=0.9929" in t:
            p.clear()
            run = p.add_run(ORIGINAL_SUMMARY + NEW_SUMMARY_EXTENSION)
            _style_run(run)
            p.paragraph_format.first_line_indent = Pt(24)
            p.paragraph_format.line_spacing = 1.5
            break

    try:
        doc.save(str(src))
        print(f"已更新: {src}")
    except PermissionError:
        doc.save(str(OUT_ALT))
        print(f"原文件被占用，已保存: {OUT_ALT}")


if __name__ == "__main__":
    main()
