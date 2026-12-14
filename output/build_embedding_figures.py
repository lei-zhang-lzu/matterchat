#!/usr/bin/env python3
"""Figures for MatSciBERT concept-embedding explainer deck."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

OUT = Path(r"F:\cursor_project\cursor_project\Matterchat\output\figures")
OUT.mkdir(parents=True, exist_ok=True)

INK = (27, 36, 33)
MUTED = (92, 103, 98)
TEAL = (30, 77, 82)
RED = (142, 59, 50)
PAPER = (246, 243, 238)
WHITE = (255, 252, 248)
ACCENT = (196, 149, 106)
SOFT = (222, 228, 224)


def font(size: int, bold: bool = False):
    candidates = [
        r"C:\Windows\Fonts\msyhbd.ttc" if bold else r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\arial.ttf",
    ]
    for path in candidates:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


def rounded(draw, box, fill, radius=18):
    draw.rounded_rectangle(box, radius=radius, fill=fill)


def save(img: Image.Image, name: str):
    path = OUT / name
    img.save(path, "PNG")
    print("wrote", path)


def fig_pipeline():
    img = Image.new("RGB", (1600, 520), PAPER)
    d = ImageDraw.Draw(img)
    title = font(28, True)
    body = font(20)
    small = font(16)
    steps = [
        ("摘要文本", "High-entropy\ncarbide …"),
        ("MatSciBERT", "每个 token\n→ 768 个数"),
        ("定位概念", "在摘要里找\n概念子串"),
        ("取均值", "命中 token\n求平均"),
        ("概念向量", "一个概念\n= 768d"),
    ]
    x0 = 40
    for i, (h, t) in enumerate(steps):
        x = x0 + i * 310
        rounded(d, (x, 90, x + 260, 400), WHITE, 22)
        d.rectangle((x, 90, x + 260, 150), fill=TEAL)
        d.text((x + 20, 105), h, fill=WHITE, font=title)
        d.multiline_text((x + 24, 180), t, fill=INK, font=body, spacing=8)
        if i < len(steps) - 1:
            d.polygon(
                [(x + 270, 230), (x + 295, 245), (x + 270, 260)],
                fill=ACCENT,
            )
    d.text((40, 430), "整条链路：文本 → 语境向量 → 概念级 768 维表示", fill=MUTED, font=small)
    save(img, "fig_emb_pipeline.png")


def fig_768d():
    img = Image.new("RGB", (1400, 560), PAPER)
    d = ImageDraw.Draw(img)
    title = font(30, True)
    body = font(22)
    tiny = font(16)
    d.text((40, 30), "一个概念向量 = 768 个实数（示意）", fill=INK, font=title)
    d.text(
        (40, 80),
        "可以把「grain boundary」想成一个长度为 768 的数字列表；每个数是模型学到的一个语义坐标。",
        fill=MUTED,
        font=body,
    )
    # draw bars for first ~48 dims as visual metaphor
    vals = [
        0.12, -0.35, 0.48, 0.05, -0.22, 0.61, -0.08, 0.33,
        0.19, -0.41, 0.27, 0.55, -0.17, 0.09, -0.52, 0.38,
        0.44, -0.11, 0.02, 0.29, -0.47, 0.16, 0.53, -0.25,
        0.07, 0.31, -0.39, 0.22, 0.58, -0.14, 0.41, -0.06,
        0.18, -0.28, 0.36, 0.49, -0.33, 0.11, 0.24, -0.45,
        0.52, -0.19, 0.08, 0.43, -0.27, 0.35, 0.14, -0.09,
    ]
    base_y = 360
    left = 60
    bar_w = 22
    gap = 4
    for i, v in enumerate(vals):
        x = left + i * (bar_w + gap)
        h = int(abs(v) * 180)
        y1 = base_y - h if v >= 0 else base_y
        y2 = base_y if v >= 0 else base_y + h
        color = TEAL if v >= 0 else RED
        d.rectangle((x, y1, x + bar_w, y2), fill=color)
    d.line((50, base_y, 1340, base_y), fill=MUTED, width=2)
    d.text((60, 390), "示意：前 48 维（真实是 768 维连续实数，不是离散标签）", fill=MUTED, font=tiny)
    rounded(d, (60, 440, 1340, 520), SOFT, 16)
    d.text(
        (80, 462),
        "成对概念：把两个 768 拼成 1536 维 → [emb(grain boundary) ‖ emb(sintering)] → 再喂给 MLP 判「会不会连边」。",
        fill=INK,
        font=body,
    )
    save(img, "fig_emb_768d.png")


def fig_span_match():
    img = Image.new("RGB", (1500, 620), PAPER)
    d = ImageDraw.Draw(img)
    title = font(28, True)
    body = font(20)
    small = font(17)
    d.text((40, 24), "概念落点：在摘要 token 序列里找子串", fill=INK, font=title)

    tokens = [
        "High", "-", "entropy", "carbide", "shows", "improved",
        "grain", "boundary", "stability", "during", "sintering", ".",
    ]
    # highlight grain boundary = indices 6,7
    x, y = 50, 120
    for i, tok in enumerate(tokens):
        tw = max(70, 14 * len(tok) + 28)
        fill = ACCENT if i in (6, 7) else WHITE
        outline = RED if i in (6, 7) else SOFT
        rounded(d, (x, y, x + tw, y + 70), fill, 12)
        d.rectangle((x, y, x + tw, y + 70), outline=outline, width=3)
        d.text((x + 10, y + 18), tok, fill=INK, font=small)
        d.text((x + 10, y + 78), f"t{i}", fill=MUTED, font=font(14))
        x += tw + 10
        if x > 1400:
            x = 50
            y += 120

    rounded(d, (50, 280, 1450, 560), WHITE, 20)
    d.text((70, 300), "概念 = grain boundary", fill=TEAL, font=title)
    lines = [
        "1) 把概念 tokenize → [grain, boundary]",
        "2) 在摘要 token 序列中滑动匹配，找到起点 t6",
        "3) 取出 MatSciBERT 在 t6、t7 上的两个 768 维向量",
        "4) 对这两个向量做均值 → 该篇里「grain boundary」的 768 维表示",
        "若摘要里根本找不到该概念子串：退而用整篇摘要所有 token 的均值（fallback）",
    ]
    yy = 350
    for line in lines:
        d.text((70, yy), line, fill=INK, font=body)
        yy += 38
    save(img, "fig_emb_span.png")


def fig_average_years():
    img = Image.new("RGB", (1500, 560), PAPER)
    d = ImageDraw.Draw(img)
    title = font(28, True)
    body = font(20)
    d.text((40, 24), "跨文献平均：同一概念在多篇摘要中的向量再取均值", fill=INK, font=title)

    papers = [
        ("论文 A (2018)", "命中 span 均值"),
        ("论文 B (2019)", "命中 span 均值"),
        ("论文 C (2020)", "未命中 → 全文均值"),
    ]
    for i, (name, note) in enumerate(papers):
        x = 60 + i * 300
        rounded(d, (x, 100, x + 260, 280), WHITE, 18)
        d.text((x + 20, 120), name, fill=TEAL, font=title)
        d.text((x + 20, 180), "concept:\ngrain boundary", fill=INK, font=body)
        d.text((x + 20, 240), note, fill=MUTED, font=font(18))
        if i < 2:
            d.polygon([(x + 270, 180), (x + 290, 195), (x + 270, 210)], fill=ACCENT)

    rounded(d, (1000, 100, 1440, 280), TEAL, 18)
    d.text((1020, 130), "until 2020 概念表", fill=WHITE, font=title)
    d.text((1020, 190), "word-embs.2020\n= 多篇 768 再平均", fill=WHITE, font=body)

    rounded(d, (60, 320, 1440, 500), SOFT, 18)
    d.multiline_text(
        (80, 350),
        "训练窗：只用 ≤2020 的文献平均 → emb_train\n"
        "测试窗：≤2023 的文献平均 → emb_test\n"
        "目的：链接模型看到的是「时间截止前」的概念语义，避免用未来文献的语境泄漏。",
        fill=INK,
        font=body,
        spacing=10,
    )
    save(img, "fig_emb_average.png")


def fig_pair_mlp():
    img = Image.new("RGB", (1500, 520), PAPER)
    d = ImageDraw.Draw(img)
    title = font(28, True)
    body = font(20)
    d.text((40, 24), "成对输入：768 + 768 = 1536 → MLP", fill=INK, font=title)

    boxes = [
        (60, 120, 300, 300, TEAL, "emb(A)\n768"),
        (360, 120, 600, 300, TEAL, "emb(B)\n768"),
        (700, 100, 1040, 320, RED, "拼接\n1536"),
        (1140, 100, 1440, 320, ACCENT, "MLP\n→ 链接分"),
    ]
    for x1, y1, x2, y2, color, text in boxes:
        rounded(d, (x1, y1, x2, y2), color, 20)
        d.multiline_text((x1 + 40, y1 + 50), text, fill=WHITE, font=title, spacing=8)
    d.polygon([(310, 200), (345, 210), (310, 220)], fill=MUTED)
    d.polygon([(610, 200), (685, 210), (610, 220)], fill=MUTED)
    d.polygon([(1050, 200), (1125, 210), (1050, 220)], fill=MUTED)
    d.text(
        (60, 360),
        "层结构（本项目）：1536 → 1024 → 819 → 10 → 1（sigmoid 链接概率）",
        fill=INK,
        font=body,
    )
    d.text(
        (60, 410),
        "注意：向量编码本身不预测链接；它只负责把概念变成数字。判连边的是后面的 MLP。",
        fill=MUTED,
        font=body,
    )
    save(img, "fig_emb_pair_mlp.png")


if __name__ == "__main__":
    fig_pipeline()
    fig_768d()
    fig_span_match()
    fig_average_years()
    fig_pair_mlp()
