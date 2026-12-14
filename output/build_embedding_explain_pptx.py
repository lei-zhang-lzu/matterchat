#!/usr/bin/env python3
"""Dedicated deck: explain MatSciBERT concept vector encoding (768d)."""

from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Emu, Inches, Pt

OUT = Path(r"F:\cursor_project\cursor_project\Matterchat\output\embedding_encoding_explain.pptx")
FIG = Path(r"F:\cursor_project\cursor_project\Matterchat\output\figures")

W, H = 13.333, 7.5
INK = "1B2421"
MUTED = "5C6762"
RED = "8E3B32"
PAPER = "F6F3EE"
WHITE = "FFFcf8"
TEAL = "1E4D52"
TOTAL = 14


def rgb(value: str) -> RGBColor:
    return RGBColor.from_string(value)


def set_run(run, size, color, bold=False, latin="Calibri", east="Microsoft YaHei"):
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = rgb(color)
    run.font.name = latin
    rpr = run._r.get_or_add_rPr()
    rfonts = rpr.find(qn("a:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("a:rFonts")
        rpr.append(rfonts)
    rfonts.set(qn("a:latin"), latin)
    rfonts.set(qn("a:ea"), east)
    rfonts.set(qn("a:cs"), latin)


def add_rect(slide, x, y, w, h, fill):
    shape = slide.shapes.add_shape(1, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.fill.solid()
    shape.fill.fore_color.rgb = rgb(fill)
    shape.line.fill.background()
    return shape


def add_text(
    slide,
    text,
    x,
    y,
    w,
    h,
    size=18,
    color=INK,
    bold=False,
    align=PP_ALIGN.LEFT,
    anchor=MSO_ANCHOR.TOP,
):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = box.text_frame
    frame.word_wrap = True
    frame.auto_size = None
    for m in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(frame, m, Emu(0))
    frame._txBody.bodyPr.set(
        "anchor",
        {MSO_ANCHOR.TOP: "t", MSO_ANCHOR.MIDDLE: "ctr", MSO_ANCHOR.BOTTOM: "b"}[anchor],
    )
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
    add_text(slide, f"[缺图 {name}]", x, y, w, 0.4, 12, RED)
    return None


def notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text


def background(slide):
    add_rect(slide, 0, 0, W, H, PAPER)


def footer(slide, page):
    add_text(slide, "向量编码详解  ·  MatSciBERT 概念嵌入", 0.55, 7.12, 9.5, 0.28, 11, MUTED)
    add_text(slide, f"{page} / {TOTAL}", 11.4, 7.12, 1.4, 0.28, 11, MUTED, align=PP_ALIGN.RIGHT)


def put_table(slide, rows, x, y, w, h, widths, size=14):
    shape = slide.shapes.add_table(
        len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(h)
    )
    table = shape.table
    for index, width in enumerate(widths):
        table.columns[index].width = Inches(width)
    for r, row in enumerate(rows):
        for c, value in enumerate(row):
            cell = table.cell(r, c)
            cell.text = str(value)
            for p in cell.text_frame.paragraphs:
                p.alignment = PP_ALIGN.LEFT if c else PP_ALIGN.CENTER
                for run in p.runs:
                    set_run(run, size, INK if r else WHITE, bold=(r == 0))
            fill = TEAL if r == 0 else (WHITE if r % 2 else "EDEAE4")
            cell.fill.solid()
            cell.fill.fore_color.rgb = rgb(fill)
    return shape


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
        background(s)
        footer(s, page)
        return s

    # 1 title
    s = slide()
    add_rect(s, 0, 0, W, 2.4, TEAL)
    add_text(s, "向量编码是什么？", 0.7, 0.55, 11, 0.7, 40, WHITE, True)
    add_text(
        s,
        "把文献里的概念，变成机器学习能算的数字\n本项目：MatSciBERT → 每个概念 768 维 → 成对拼接 1536 维 → MLP",
        0.7,
        1.4,
        11.5,
        0.8,
        18,
        WHITE,
    )
    add_text(
        s,
        "对应代码：materials_concepts/word_embeddings/generate.py · average_embs.py",
        0.7,
        3.0,
        11,
        0.4,
        16,
        MUTED,
    )
    add_text(
        s,
        "读完这套 PPT 你应能回答：\n• 768d 到底是什么\n• 概念向量从摘要哪一段来\n• 为什么还要按年份再平均\n• 1536 和 MLP 是什么关系",
        0.7,
        3.7,
        11,
        2.5,
        18,
        INK,
    )
    notes(s, "开场：强调编码≠链接预测。")

    # 2 why
    s = slide()
    add_text(s, "为什么要做向量编码", 0.55, 0.25, 12, 0.5, 28, INK, True)
    cards = [
        ("计算机不能直接\n比较文字", "「grain boundary」和\n「sintering」没法直接算\n相似度或连边概率"),
        ("需要统一长度\n的数字", "每个概念变成固定\n768 个数，才能进\n神经网络"),
        ("还要带语境", "同一词在不同摘要里\n含义略有差别，所以\n用摘要语境编码"),
    ]
    for i, (h, t) in enumerate(cards):
        x = 0.55 + i * 4.15
        add_rect(s, x, 1.1, 3.9, 4.6, WHITE)
        add_rect(s, x, 1.1, 3.9, 1.35, TEAL)
        add_text(s, h, x + 0.25, 1.25, 3.4, 1.1, 20, WHITE, True)
        add_text(s, t, x + 0.25, 2.8, 3.4, 2.5, 18, INK)
    notes(s, "先讲动机，再进细节。")

    # 3 pipeline
    s = slide()
    add_text(s, "总流程一眼看懂", 0.55, 0.22, 12, 0.45, 28, INK, True)
    add_pic(s, "fig_emb_pipeline.png", 0.4, 0.85, 12.5)
    add_text(
        s,
        "编码阶段只负责「概念 → 数字」；后面的 MLP 才负责「两个概念会不会连边」。",
        0.55,
        6.35,
        12,
        0.4,
        16,
        MUTED,
    )
    notes(s, "五步流水线。")

    # 4 what is 768
    s = slide()
    add_text(s, "768d 是什么意思？", 0.55, 0.2, 12, 0.45, 28, INK, True)
    add_pic(s, "fig_emb_768d.png", 0.45, 0.75, 12.4)
    notes(s, "用条形示意：768 个实数坐标。")

    # 5 analogy
    s = slide()
    add_text(s, "用生活类比理解 768 维", 0.55, 0.25, 12, 0.5, 28, INK, True)
    put_table(
        s,
        [
            ("类比", "对应编码里的东西"),
            ("给一个人填 768 项人格/技能打分表", "给一个概念填 768 个语义坐标"),
            ("不是某一项叫「熔点」这种可读标签", "768 维是模型学出来的潜变量，单维通常不可读"),
            ("两个人的表拼在一起共 1536 项", "两个概念向量拼接 → MLP 输入"),
            ("裁判根据 1536 项打「是否相关」", "MLP 输出链接概率"),
        ],
        0.55,
        1.0,
        12.2,
        4.6,
        [5.5, 6.7],
        16,
    )
    add_text(s, "所以「768d」= 维度 / 特征个数，不是 768 篇文献，也不是 768 个概念。", 0.55, 6.0, 12, 0.5, 17, RED, True)
    notes(s, "纠正常见误解。")

    # 6 model
    s = slide()
    add_text(s, "编码器：MatSciBERT", 0.55, 0.25, 12, 0.5, 28, INK, True)
    put_table(
        s,
        [
            ("项", "本项目取值"),
            ("模型", "m3rg-iitd/matscibert"),
            ("修订号", "24a4e4318dda9bc18bff5e6a45debdcb3e1780e3"),
            ("隐层宽度", "768（因此概念向量默认 768 维）"),
            ("输入", "摘要全文（过长则切块）"),
            ("输出", "每个 token 一个 768 维向量（去掉 CLS/SEP）"),
            ("切块", "最多 510 token / 块，块间拼接"),
        ],
        0.55,
        1.0,
        12.2,
        5.2,
        [3.2, 9.0],
        16,
    )
    notes(s, "材料科学预训练 BERT 变体。")

    # 7 tokens
    s = slide()
    add_text(s, "第一步：摘要变成 token 序列", 0.55, 0.25, 12, 0.5, 28, INK, True)
    add_rect(s, 0.55, 1.0, 12.2, 2.0, WHITE)
    add_text(
        s,
        "原文（示意）\nHigh-entropy carbide shows improved grain boundary stability during sintering.",
        0.8,
        1.15,
        11.6,
        1.6,
        18,
        INK,
    )
    add_rect(s, 0.55, 3.3, 12.2, 3.2, WHITE)
    add_text(
        s,
        "tokenize 后（示意）\n[High] [-] [entropy] [carbide] [shows] [improved] [grain] [boundary] [stability] [during] [sintering] [.]\n\nMatSciBERT 给每一个 token 输出一个 768 维向量。\n整篇摘要 = 一串「带语境的词向量」。",
        0.8,
        3.5,
        11.6,
        2.8,
        18,
        INK,
    )
    notes(s, "强调 token 级向量先于概念向量。")

    # 8 span
    s = slide()
    add_text(s, "第二步：把概念钉到摘要里的位置", 0.55, 0.2, 12, 0.45, 28, INK, True)
    add_pic(s, "fig_emb_span.png", 0.45, 0.7, 12.4)
    notes(s, "子串匹配 + span mean。")

    # 9 fallback
    s = slide()
    add_text(s, "命中 vs 未命中（fallback）", 0.55, 0.25, 12, 0.5, 28, INK, True)
    add_rect(s, 0.55, 1.05, 5.9, 5.3, WHITE)
    add_rect(s, 0.55, 1.05, 5.9, 0.7, TEAL)
    add_text(s, "命中（精确）", 0.8, 1.2, 5.3, 0.45, 22, WHITE, True)
    add_text(
        s,
        "概念子串在摘要中出现\n\n→ 取对应 token 段的向量\n→ 段内 mean\n→ 多处出现再 mean\n\n质量更高：真正「看见」了概念",
        0.8,
        2.0,
        5.3,
        4.0,
        18,
        INK,
    )
    add_rect(s, 6.85, 1.05, 5.9, 5.3, WHITE)
    add_rect(s, 6.85, 1.05, 5.9, 0.7, RED)
    add_text(s, "未命中（fallback）", 7.1, 1.2, 5.3, 0.45, 22, WHITE, True)
    add_text(
        s,
        "概念是抽出来的，但原文\n用词不完全一致\n\n→ 用整篇摘要 token 均值\n   代替该概念向量\n\n仍可用，但更「糊」：\n是全文语义，不是概念局部",
        7.1,
        2.0,
        5.3,
        4.0,
        18,
        INK,
    )
    notes(s, "解释 generate.py 的 else avg_embedding。")

    # 10 average
    s = slide()
    add_text(s, "第三步：跨文献、按时间窗平均", 0.55, 0.2, 12, 0.45, 28, INK, True)
    add_pic(s, "fig_emb_average.png", 0.45, 0.7, 12.4)
    notes(s, "average_embs.py / until_year。")

    # 11 pair
    s = slide()
    add_text(s, "第四步：两个概念拼成 1536，送进 MLP", 0.55, 0.2, 12, 0.45, 28, INK, True)
    add_pic(s, "fig_emb_pair_mlp.png", 0.45, 0.75, 12.4)
    notes(s, "concat 是本项目默认策略。")

    # 12 toy numbers
    s = slide()
    add_text(s, "最小数值例子（故意压成 3 维方便看）", 0.55, 0.25, 12, 0.5, 28, INK, True)
    add_text(
        s,
        "真实是 768 维；这里假装只有 3 维，方便看清「mean → concat」。",
        0.55,
        0.85,
        12,
        0.35,
        16,
        MUTED,
    )
    put_table(
        s,
        [
            ("步骤", "计算（示意）", "结果"),
            ("token: grain", "[0.2, 0.8, -0.1]", "—"),
            ("token: boundary", "[0.4, 0.6, 0.1]", "—"),
            ("概念均值", "([0.2,0.8,-0.1]+[0.4,0.6,0.1])/2", "[0.3, 0.7, 0.0]"),
            ("另一概念 sintering", "（同理得到）", "[-0.2, 0.5, 0.4]"),
            ("拼接 6 维", "[0.3,0.7,0.0] ‖ [-0.2,0.5,0.4]", "[0.3,0.7,0.0,-0.2,0.5,0.4]"),
            ("真实项目", "768 ‖ 768", "1536 维输入 MLP"),
        ],
        0.55,
        1.35,
        12.2,
        5.2,
        [2.8, 5.6, 3.8],
        15,
    )
    notes(s, "用 3d 类比 768d。")

    # 13 files
    s = slide()
    add_text(s, "落盘产物（你硬盘上会看到这些）", 0.55, 0.25, 12, 0.5, 28, INK, True)
    put_table(
        s,
        [
            ("文件", "内容"),
            ("embeddings_000000.pkl.gz …", "按批次：每篇文献 → {概念: 768d 向量}"),
            ("word-embs.2020.pkl.gz", "≤2020 文献上，概念级平均向量（训练窗）"),
            ("word-embs.2023.pkl.gz", "≤2023 文献上，概念级平均向量（测试窗）"),
            ("MLP 输入构造时", "pair (i,j) → concat(emb_i, emb_j) → 1536"),
        ],
        0.55,
        1.0,
        12.2,
        4.2,
        [4.5, 7.7],
        16,
    )
    add_text(
        s,
        "脚本入口：generate.py（逐篇）→ average_embs.py（按年）→ train.py（MLP）",
        0.55,
        5.6,
        12,
        0.5,
        17,
        TEAL,
        True,
    )
    notes(s, "对应 run 目录 he8995 / he8995c / he8995llama。")

    # 14 summary
    s = slide()
    add_text(s, "一句话总结", 0.55, 0.3, 12, 0.5, 28, INK, True)
    add_rect(s, 0.55, 1.1, 12.2, 2.2, TEAL)
    add_text(
        s,
        "向量编码 = 用 MatSciBERT 把「概念在摘要里的语境」压成 768 个数；\n成对概念再拼成 1536 个数，交给 MLP 判断会不会在概念图里连边。",
        0.85,
        1.45,
        11.6,
        1.6,
        22,
        WHITE,
        True,
    )
    bullets = [
        "768d：一个概念的特征长度，不是文献数",
        "来源：摘要 token 向量 → 概念 span 均值（找不到就用全文均值）",
        "再平均：按时间窗跨文献，得到稳定概念表",
        "1536：两个 768 拼接；真正做链接预测的是 MLP，不是编码器",
    ]
    add_text(s, "\n".join(f"• {b}" for b in bullets), 0.7, 3.7, 12, 2.8, 18, INK)
    notes(s, "收束。")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    try:
        prs.save(str(OUT))
        print("saved", OUT, "slides", TOTAL)
    except PermissionError:
        alt = OUT.with_name(OUT.stem + "_v2.pptx")
        prs.save(str(alt))
        print("saved", alt, "slides", TOTAL)


if __name__ == "__main__":
    build()
