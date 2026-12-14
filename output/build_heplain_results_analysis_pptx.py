#!/usr/bin/env python3
"""Results-reading deck for heplain, in the same layout as he_results_analysis.pptx."""

from __future__ import annotations

from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.oxml.ns import qn
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Emu, Inches, Pt

OUT = Path(r"F:\cursor_project\cursor_project\Matterchat\output\heplain_results_analysis.pptx")
ROOT = Path(r"F:\cursor_project\cursor_project\Matterchat\output")

W, H = 13.333, 7.5
INK = "1B2421"
MUTED = "5C6762"
RED = "8E3B32"
PAPER = "F6F3EE"
WHITE = "FFFcf8"
TEAL = "1E4D52"
TOTAL = 11


def rgb(value: str) -> RGBColor:
    return RGBColor.from_string(value)


def set_run(run, size, color, bold=False):
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = rgb(color)
    run.font.name = "Calibri"
    rpr = run._r.get_or_add_rPr()
    rfonts = rpr.find(qn("a:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("a:rFonts")
        rpr.append(rfonts)
    rfonts.set(qn("a:latin"), "Calibri")
    rfonts.set(qn("a:ea"), "Microsoft YaHei")
    rfonts.set(qn("a:cs"), "Calibri")


def add_rect(slide, x, y, w, h, fill):
    shape = slide.shapes.add_shape(1, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.fill.solid()
    shape.fill.fore_color.rgb = rgb(fill)
    shape.line.fill.background()
    return shape


def add_text(slide, text, x, y, w, h, size=18, color=INK, bold=False, align=PP_ALIGN.LEFT):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = box.text_frame
    frame.word_wrap = True
    for margin in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(frame, margin, Emu(0))
    for index, line in enumerate(text.split("\n")):
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        paragraph.alignment = align
        paragraph.space_before = Pt(0)
        paragraph.space_after = Pt(2)
        run = paragraph.add_run()
        run.text = line
        set_run(run, size, color, bold)
    return box


def add_pic(slide, path, x, y, max_w, max_h):
    with Image.open(path) as image:
        aspect = image.height / image.width
    width = max_w
    height = width * aspect
    if height > max_h:
        height = max_h
        width = height / aspect
    return slide.shapes.add_picture(str(path), Inches(x), Inches(y), width=Inches(width))


def footer(slide, page):
    add_text(slide, "普通库概念图  ·  结果图解读", 0.5, 7.15, 8, 0.25, 11, MUTED)
    add_text(slide, f"{page} / {TOTAL}", 11.3, 7.15, 1.5, 0.25, 11, MUTED, align=PP_ALIGN.RIGHT)


def fill_table(slide, rows, x, y, widths, height):
    shape = slide.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(sum(widths)), Inches(height))
    table = shape.table
    for index, width in enumerate(widths):
        table.columns[index].width = Inches(width)
    for r, row in enumerate(rows):
        for c, value in enumerate(row):
            cell = table.cell(r, c)
            cell.text = value
            for paragraph in cell.text_frame.paragraphs:
                for run in paragraph.runs:
                    set_run(run, 16, WHITE if r == 0 else INK, bold=(r == 0 or c == 0))
            cell.fill.solid()
            cell.fill.fore_color.rgb = rgb(TEAL if r == 0 else (WHITE if r % 2 else "EDEAE4"))
    return table


def build():
    prs = Presentation()
    prs.slide_width = Inches(W)
    prs.slide_height = Inches(H)
    blank = prs.slide_layouts[6]
    page = 0

    def slide():
        nonlocal page
        page += 1
        current = prs.slides.add_slide(blank)
        add_rect(current, 0, 0, W, H, PAPER)
        footer(current, page)
        return current

    current = slide()
    add_rect(current, 0, 0, W, 7.5, TEAL)
    add_text(current, "结果图怎么读", 0.7, 2.1, 12, 0.8, 40, WHITE, True)
    add_text(
        current,
        "一张概念图，一次 MLP\n测试对在 2023 年底未连接  ·  heplain AUC 0.720",
        0.7, 3.15, 11.5, 1.2, 22, WHITE,
    )

    current = slide()
    add_text(current, "先看结论", 0.5, 0.28, 12, 0.45, 28, INK, True)
    points = [
        ("0.720", "第 70 轮的测试 ROC-AUC", "20 次观察里的最大值。第 200 轮是 0.716"),
        ("4 条都在距离 2", "阈值 0.5 找回 4 / 10", "距离 3 的 AUC 是 0.555，一条都没找回"),
        ("还不能当金标准", "正样本只有 10 个", "化学式会被写成 mg0o、titoo3"),
    ]
    for index, (head, middle, tail) in enumerate(points):
        x = 0.5 + index * 4.2
        add_rect(current, x, 1.15, 3.95, 5.2, WHITE)
        add_text(current, head, x + 0.25, 1.45, 3.45, 1.3, 26, TEAL, True)
        add_text(current, middle, x + 0.25, 2.9, 3.45, 1.2, 18, INK, True)
        add_text(current, tail, x + 0.25, 4.3, 3.45, 1.5, 16, MUTED)

    current = slide()
    add_text(current, "这些数字从哪张文献表来", 0.5, 0.22, 12, 0.4, 26, INK, True)
    add_pic(current, ROOT / "si" / "fig_heplain_dataset.png", 0.45, 0.85, 12.4, 5.9)

    current = slide()
    add_text(current, "ROC：阈值 0.5 只找回 4 条", 0.5, 0.2, 8.2, 0.4, 26, INK, True)
    add_pic(current, ROOT / "figures" / "paper_style" / "fig_heplain_roc.png", 0.2, 0.75, 8.3, 5.9)
    add_rect(current, 8.7, 0.85, 4.15, 5.7, WHITE)
    add_text(
        current,
        "怎么读\n\n"
        "纵轴是找回真正新边的比例，横轴是把没出现的概念对判成新边的比例。\n\n"
        "a 是全部 5,000 对，AUC 0.720。小图是假阳性率 0.05 以内。\n\n"
        "b 是先前距离 2，c 是距离 3。圆点是阈值 0.5。",
        8.9, 1.05, 3.8, 5.2, 15, INK,
    )

    current = slide()
    add_text(current, "距离越远，正样本越少", 0.5, 0.28, 12, 0.45, 28, INK, True)
    fill_table(
        current,
        [
            ("切片", "正样本", "测试对", "正样本比例", "AUC"),
            ("全部", "10", "5,000", "0.20%", "0.720"),
            ("先前距离 2", "8", "2,288", "0.35%", "0.723"),
            ("先前距离 3", "2", "2,645", "0.08%", "0.555"),
            ("先前距离 ≥ 4", "0", "67", "0", "—"),
        ],
        0.7, 1.15, [2.8, 2.0, 2.3, 2.6, 2.3], 3.3,
    )
    add_text(
        current,
        "先前距离是 2023 年底图上的最短路。距离为 3 时只有 2 个正样本，0.555 不能单独拿来下结论。这 5,000 对也不是 8,995 篇子集上的那一批测试对。",
        0.7, 4.8, 12, 1.6, 16, INK,
    )

    current = slide()
    add_text(current, "训练过程：0.720 不是最后一轮碰巧", 0.5, 0.2, 12, 0.4, 26, INK, True)
    add_pic(current, ROOT / "si" / "fig_heplain_auc.png", 0.35, 1.05, 6.6, 5.3)
    add_rect(current, 7.8, 0.9, 5.0, 5.5, WHITE)
    add_text(
        current,
        "超参与两个 3B 高熵子集相同：\n"
        "1536-1024-819-10-1，\n"
        "200 epoch，学习率 0.001。\n\n"
        "每个 epoch 只抽 1,000 对。曲线是测试 ROC-AUC。\n\n"
        "第 70 轮 0.720。第 100 轮降到 0.615。第 200 轮是 0.716。留下的是这 20 次里的最大值。",
        8.05, 1.15, 4.55, 5.0, 16, INK,
    )

    current = slide()
    add_text(current, "概念地图：枢纽词落在不同格子", 0.5, 0.18, 12, 0.4, 26, INK, True)
    add_pic(current, ROOT / "figures" / "paper_style" / "fig_heplain_map.png", 0.25, 0.7, 7.6, 5.9)
    add_text(
        current,
        "17,269 个在图概念的 MatSciBERT 向量，先降到 50 维，再做 t-SNE。点越大，度数越高。\n\n"
        "mechanical property 在中部。扫描电镜、热导在右侧。high entropy oxide 在下部。\n\n"
        "t-SNE 只说明相对远近，坐标没有物理单位。本机没有 UMAP，所以不是论文那张 UMAP 地图。",
        8.05, 0.85, 4.8, 5.6, 15, INK,
    )

    current = slide()
    add_text(current, "图的形状：少数枢纽，大量低度概念", 0.5, 0.18, 12, 0.38, 24, INK, True)
    add_pic(current, ROOT / "si" / "fig_heplain_graph.png", 0.25, 0.7, 6.5, 4.5)
    add_pic(current, ROOT / "figures" / "paper_style" / "fig_heplain_hubs.png", 6.9, 0.7, 5.9, 4.5)
    add_text(
        current,
        "左图两轴都是对数。度数最高的 10% 节点，到 2025 年底占 57.8% 的边端点，2020 年后不再上升。右图出现最多的是 mechanical property，3,616 篇。",
        0.5, 5.45, 12.3, 1.4, 15, INK,
    )

    current = slide()
    add_text(current, "2020 年后文献还在增加，新概念变慢", 0.5, 0.2, 12, 0.4, 24, INK, True)
    add_pic(current, ROOT / "figures" / "paper_style" / "fig_heplain_growth.png", 0.3, 0.8, 7.6, 5.6)
    add_rect(current, 8.3, 0.9, 4.55, 5.4, WHITE)
    add_text(
        current,
        "≤2020：24,913 篇\n"
        "2021–2023：15,120 篇\n"
        "≥2024：18,153 篇\n\n"
        "训练边：2020 年底未连接，2023 年底已连接。\n\n"
        "测试边：2023 年底未连接，看 2026 年底是否连接。",
        8.55, 1.15, 4.1, 4.9, 16, INK,
    )

    current = slide()
    add_text(current, "两条新文献给 AUC 划了边界", 0.5, 0.28, 12, 0.45, 28, INK, True)
    cards = [
        ("saapo34", "缩写被写坏", "SAPO-34 没有被清洗改回来"),
        ("mg0o", "化学式被写坏", "titoo3 和完整式同时留下"),
        ("0.005", "阈值 0.5 的精确率", "找回 4 条，同时有 796 个假阳性"),
    ]
    for index, (head, middle, tail) in enumerate(cards):
        x = 0.5 + index * 4.2
        add_rect(current, x, 1.15, 3.95, 3.5, WHITE)
        add_text(current, head, x + 0.25, 1.4, 3.45, 0.7, 26, TEAL, True)
        add_text(current, middle, x + 0.25, 2.25, 3.45, 0.8, 18, INK, True)
        add_text(current, tail, x + 0.25, 3.2, 3.45, 1.1, 16, MUTED)
    add_text(
        current,
        "这两篇都在新抽取的 49,191 行里，不在 8,995 篇快照中。0.720 说明排序好于随机，不能说明每条概念都能逐条引用。",
        0.55, 5.0, 12.2, 1.5, 16, INK,
    )

    current = slide()
    add_text(current, "这组图支持什么，不支持什么", 0.5, 0.28, 12, 0.45, 28, INK, True)
    add_rect(current, 0.5, 1.1, 6.0, 5.3, WHITE)
    add_rect(current, 6.8, 1.1, 6.0, 5.3, WHITE)
    add_text(current, "可以说", 0.75, 1.3, 5.5, 0.45, 20, TEAL, True)
    add_text(
        current,
        "在这 58,186 篇、这一套时间切分和这一套 MLP 下，第 70 轮的测试 ROC-AUC 是 0.720。\n\n"
        "阈值 0.5 找回的 4 条新边，先前距离都是 2。\n\n"
        "概念图是枢纽结构，2020 年后集中度不再上升。",
        0.75, 1.95, 5.5, 4.0, 16, INK,
    )
    add_text(current, "先不要说", 7.05, 1.3, 5.5, 0.45, 20, RED, True)
    add_text(
        current,
        "不要说它稳定高于 8,995 篇清洗后的 0.661。正样本只有 10 个，第 100 轮曾到 0.615。\n\n"
        "不要说接近原文全库约 0.94。图和测试对都不同。\n\n"
        "没有做 GNN，也没有专家打分。",
        7.05, 1.95, 5.5, 4.0, 16, INK,
    )

    try:
        prs.save(str(OUT))
        print("saved", OUT, "slides", page)
    except PermissionError:
        alt = OUT.with_name(OUT.stem + "_v2.pptx")
        prs.save(str(alt))
        print("saved", alt, "slides", page)


if __name__ == "__main__":
    build()
