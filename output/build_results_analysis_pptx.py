#!/usr/bin/env python3
"""Analysis deck for the current HE result figures."""

from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Emu, Inches, Pt

OUT = Path(r"F:\cursor_project\cursor_project\Matterchat\output\he_results_analysis.pptx")
FIG = Path(r"F:\cursor_project\cursor_project\Matterchat\output\figures\paper_style")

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
    for m in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(frame, m, Emu(0))
    for index, line in enumerate(text.split("\n")):
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        paragraph.alignment = align
        paragraph.space_before = Pt(0)
        paragraph.space_after = Pt(2)
        run = paragraph.add_run()
        run.text = line
        set_run(run, size, color, bold)
    return box


def add_pic(slide, name, x, y, w):
    path = FIG / name
    if path.exists():
        return slide.shapes.add_picture(str(path), Inches(x), Inches(y), width=Inches(w))
    add_text(slide, f"[缺图 {name}]", x, y, w, 0.4, 14, RED, True)
    return None


def footer(slide, page):
    add_text(slide, "高熵概念图  ·  结果图解读", 0.5, 7.15, 8, 0.25, 11, MUTED)
    add_text(slide, f"{page} / {TOTAL}", 11.3, 7.15, 1.5, 0.25, 11, MUTED, align=PP_ALIGN.RIGHT)


def build():
    prs = Presentation()
    prs.slide_width = Inches(W)
    prs.slide_height = Inches(H)
    blank = prs.slide_layouts[6]
    page = 0

    def slide():
        nonlocal page
        page += 1
        s = prs.slides.add_slide(blank)
        add_rect(s, 0, 0, W, H, PAPER)
        footer(s, page)
        return s

    s = slide()
    add_rect(s, 0, 0, W, 7.5, TEAL)
    add_text(s, "结果图怎么读", 0.7, 2.1, 12, 0.8, 40, WHITE, True)
    add_text(s, "同一套 MLP，只换概念来源\n测试窗 2020–2023  ·  he8995llama AUC 0.728", 0.7, 3.15, 11, 1.2, 22, WHITE)

    s = slide()
    add_text(s, "先看结论", 0.5, 0.28, 12, 0.45, 28, INK, True)
    points = [
        ("0.728", "3B 概念图最高", "比清洗后的 RAKE（0.696）高 0.032"),
        ("概念质量在起作用", "原始 RAKE 0.685 → 清洗 0.696 → 3B 0.728", "增益来自概念，不是换了分类器"),
        ("还不能当金标准", "40 篇抽检里约一半有重复或残片", "AUC 上升不等于每条标签都干净"),
    ]
    for i, (a, b, c) in enumerate(points):
        x = 0.5 + i * 4.2
        add_rect(s, x, 1.15, 3.95, 5.2, WHITE)
        add_text(s, a, x + 0.25, 1.45, 3.45, 1.3, 26, TEAL, True)
        add_text(s, b, x + 0.25, 2.9, 3.45, 1.2, 18, INK, True)
        add_text(s, c, x + 0.25, 4.3, 3.45, 1.5, 16, MUTED)

    s = slide()
    add_text(s, "这些数字从哪条实验来", 0.5, 0.22, 12, 0.4, 26, INK, True)
    add_pic(s, "fig_experiment_ops.png", 0.35, 0.75, 12.6)

    s = slide()
    add_text(s, "ROC：3B 曲线整体在上面", 0.5, 0.2, 8, 0.4, 26, INK, True)
    add_pic(s, "fig_roc_he_models.png", 0.25, 0.7, 8.3)
    add_rect(s, 8.7, 0.85, 4.15, 5.7, WHITE)
    add_text(
        s,
        "怎么读\n\n"
        "纵轴是召回真正新边的比例，横轴是把未出现的概念对误判成新边的比例。\n\n"
        "绿线（he8995llama）在全程和低假阳性区都高于三条 RAKE 线。\n\n"
        "右图放大假阳性率 0–0.25：排序靠前时，3B 仍更不容易把负样本排到前面。",
        8.9, 1.05, 3.8, 5.2, 14, INK,
    )

    s = slide()
    add_text(s, "四个测试集并不一样大", 0.5, 0.28, 12, 0.45, 28, INK, True)
    rows = [
        ("图", "正样本", "测试对", "正样本比例", "AUC"),
        ("he6868", "50", "10,000", "0.50%", "0.675"),
        ("he8995", "63", "15,000", "0.42%", "0.685"),
        ("he8995c", "161", "15,000", "1.07%", "0.696"),
        ("he8995llama", "59", "5,000", "1.18%", "0.728"),
    ]
    shape = s.shapes.add_table(len(rows), 5, Inches(0.7), Inches(1.15), Inches(12), Inches(3.3))
    table = shape.table
    widths = [2.6, 2.0, 2.4, 2.6, 2.4]
    for i, width in enumerate(widths):
        table.columns[i].width = Inches(width)
    for r, row in enumerate(rows):
        for c, value in enumerate(row):
            cell = table.cell(r, c)
            cell.text = value
            for p in cell.text_frame.paragraphs:
                for run in p.runs:
                    set_run(run, 16, WHITE if r == 0 else INK, bold=(r == 0 or c == 0))
            cell.fill.solid()
            cell.fill.fore_color.rgb = rgb(TEAL if r == 0 else (WHITE if r % 2 else "EDEAE4"))
    add_text(
        s,
        "AUC 不依赖分类阈值，所以仍可横向比较。正样本数不同，是因为每张图的概念词表不同，2020 年之后新出现的边数也不同。不要把某一阈值下的 TP 个数直接比大小。",
        0.7, 4.8, 12, 1.6, 16, INK,
    )

    s = slide()
    add_text(s, "训练过程：0.728 不是最后一轮碰巧", 0.5, 0.2, 12, 0.4, 26, INK, True)
    add_pic(s, "fig_train_auc_curves.png", 0.3, 0.75, 7.3)
    add_rect(s, 7.8, 0.9, 5.0, 5.5, WHITE)
    add_text(
        s,
        "四条曲线用同一套超参：\n"
        "1536-1024-819-10-1，\n"
        "200 epoch，lr 0.001。\n\n"
        "he8995llama 在中后期稳定高于另外三条，最佳点在第 130 轮，和重算的测试 ROC 一致。\n\n"
        "后几十轮有起伏，采用的是验证 AUC 最高的检查点，不是第 200 轮。",
        8.05, 1.15, 4.55, 5.0, 16, INK,
    )

    s = slide()
    add_text(s, "概念地图：高频概念聚在一起", 0.5, 0.18, 12, 0.4, 26, INK, True)
    add_pic(s, "fig_concept_map_tsne.png", 0.25, 0.65, 7.6)
    add_text(
        s,
        "这是 3395 个概念的 MatSciBERT 向量，先降到 50 维再做 t-SNE。颜色和点的大小对应节点度。\n\n"
        "high entropy alloy、ceramic、oxide 以及热导、烧结、衍射这类实验词成为枢纽。它们在很多摘要里一起出现，所以度很高。\n\n"
        "t-SNE 只说明相对远近，坐标轴没有物理单位。本机没有 UMAP，所以不是论文那张 UMAP 地图的复刻。",
        8.05, 0.75, 4.8, 5.8, 15, INK,
    )

    s = slide()
    add_text(s, "图的形状：少数枢纽，大量低度概念", 0.5, 0.18, 12, 0.38, 26, INK, True)
    add_pic(s, "fig_degree_distribution.png", 0.25, 0.7, 6.2)
    add_pic(s, "fig_top20_concepts.png", 6.6, 0.7, 6.3)
    add_text(
        s,
        "左图两轴都是对数。多数概念度不高，少数概念连着上千条边。右图前几名是 high entropy alloy / oxide / ceramic。预测新边时，这些枢纽既提供大量训练信号，也容易产生显而易见的配对。",
        0.5, 5.55, 12.3, 1.3, 15, INK,
    )

    s = slide()
    add_text(s, "文献和概念都在 2020 年后变密", 0.5, 0.2, 12, 0.4, 26, INK, True)
    add_pic(s, "fig_concept_growth.png", 0.35, 0.75, 8.0)
    add_rect(s, 8.5, 0.9, 4.35, 5.4, WHITE)
    add_text(
        s,
        "≤2020：1,820 篇\n"
        "2021–2023：2,232 篇\n"
        "≥2024：4,943 篇\n\n"
        "训练只用 2020 年底之前的共现。测试看的是这之后、到 2023 年新出现的概念对。\n\n"
        "2024 年以后的大量文献还没有进入这次测试窗。",
        8.75, 1.15, 3.95, 4.9, 16, INK,
    )

    s = slide()
    add_text(s, "抽检给 AUC 划了边界", 0.5, 0.28, 12, 0.45, 28, INK, True)
    cards = [
        ("21 / 40", "A  可直接进图", "概念大体贴着摘要"),
        ("16 / 40", "B  主题对，有噪声", "重复短语、化学式被拆开、词尾被削掉"),
        ("3 / 40", "C  基本不可用", "集中在 2020 及更早，且有截断残片"),
    ]
    for i, (a, b, c) in enumerate(cards):
        x = 0.5 + i * 4.2
        add_rect(s, x, 1.15, 3.95, 3.5, WHITE)
        add_text(s, a, x + 0.25, 1.4, 3.45, 0.7, 28, TEAL, True)
        add_text(s, b, x + 0.25, 2.25, 3.45, 0.8, 18, INK, True)
        add_text(s, c, x + 0.25, 3.2, 3.45, 1.1, 16, MUTED)
    add_text(
        s,
        "A+B = 92.5%。2021 年之后的抽检里没有 C。所以 0.728 可以解释为「概念主题更准」，不能解释为「标签已经干净到可以逐条引用」。",
        0.55, 5.0, 12.2, 1.5, 16, INK,
    )

    s = slide()
    add_text(s, "这组图支持什么，不支持什么", 0.5, 0.28, 12, 0.45, 28, INK, True)
    add_rect(s, 0.5, 1.1, 6.0, 5.3, WHITE)
    add_rect(s, 6.8, 1.1, 6.0, 5.3, WHITE)
    add_text(s, "可以说", 0.75, 1.3, 5.5, 0.45, 20, TEAL, True)
    add_text(
        s,
        "在这批高熵文献、同一时间切分和同一 MLP 下，官方口径微调的 3B 概念优于三版 RAKE。\n\n"
        "低假阳性区也更好，不是只在曲线末端拉开。\n\n"
        "概念图呈现论文里那种枢纽结构。",
        0.75, 1.95, 5.5, 4.0, 16, INK,
    )
    add_text(s, "先不要说", 7.05, 1.3, 5.5, 0.45, 20, RED, True)
    add_text(
        s,
        "还没有超过论文里材料科学全库 0.94 的混合模型。任务、图规模和测试集都不同。\n\n"
        "还没有做推荐报告，也没有专家打分。\n\n"
        "0.032 的 AUC 差没有配显著性检验。",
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
