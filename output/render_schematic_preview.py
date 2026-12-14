#!/usr/bin/env python3
"""Raster/PDF preview of the HE pipeline schematic with CJK-capable fonts."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Rectangle, FancyArrow
from matplotlib.lines import Line2D

OUT = Path(r"F:\cursor_project\cursor_project\Matterchat\output\figures\paper_style")
FONT = r"C:\Windows\Fonts\msyh.ttc"
font_manager.fontManager.addfont(FONT)
NAME = font_manager.FontProperties(fname=FONT).get_name()
plt.rcParams["font.family"] = NAME
plt.rcParams["axes.unicode_minus"] = False

INK = "#1B2421"
MUTED = "#5C6762"
ACCENT = "#C45C26"
BLUE = "#2F5D8A"
TEAL = "#1E4D52"
GREEN = "#2F6B4F"
RED = "#8E3B32"
EDGE = "#7A8692"
EXT = "#9AA3AD"
PALE = "#F3F5F7"
ACCENT_BG = "#FFF4ED"


def box(ax, x, y, w, h, fc, ec, lw=1.2):
    p = FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.08",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2,
    )
    ax.add_patch(p)


def draw():
    # physical size ~183 mm x 78 mm
    fig_w = 183 / 25.4
    fig_h = 78 / 25.4
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=300)
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 6)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    slots = [0.35, 3.05, 5.75, 8.45, 11.15]
    w, h, y0 = 2.35, 3.55, 1.85
    styles = [
        ("white", EXT, 1.2),
        (ACCENT_BG, ACCENT, 1.8),
        (PALE, EDGE, 1.2),
        (PALE, EDGE, 1.2),
        (PALE, EDGE, 1.2),
    ]
    labels = [
        ("文献库", "Corpus"),
        ("概念抽取", "3B QLoRA"),
        ("概念图", "Co-occurrence"),
        ("向量编码", "MatSciBERT"),
        ("链接预测", "Link prediction"),
    ]

    for i, x in enumerate(slots):
        fc, ec, lw = styles[i]
        box(ax, x, y0, w, h, fc, ec, lw)
        # number badge
        cx, cy = x + 0.28, y0 + h - 0.32
        fill = ACCENT if i == 1 else "white"
        tc = "white" if i == 1 else "#4A5560"
        ax.add_patch(Circle((cx, cy), 0.18, facecolor=fill, edgecolor="#4A5560" if i != 1 else ACCENT, lw=1, zorder=4))
        ax.text(cx, cy, str(i + 1), ha="center", va="center", fontsize=7, fontweight="bold", color=tc, zorder=5)

    # icons
    # 1 docs
    x = slots[0]
    for dx, dy in [(0.85, 2.55), (1.05, 2.75)]:
        box(ax, x + dx, y0 + dy, 0.85, 1.05, "#F7F8FA", "#6B7580", 1.0)
    ax.plot([x + 1.2, x + 1.7], [y0 + 3.35, y0 + 3.35], color="#6B7580", lw=1)
    ax.plot([x + 1.2, x + 1.7], [y0 + 3.15, y0 + 3.15], color="#6B7580", lw=1)

    # 2 chip
    x = slots[1]
    box(ax, x + 0.45, y0 + 2.55, 1.45, 1.05, ACCENT, ACCENT, 0)
    for px in (0.75, 1.15, 1.55):
        ax.add_patch(Circle((x + px, y0 + 3.05), 0.1, facecolor="white", zorder=4))
    ax.plot([x + 0.75, x + 1.55], [y0 + 3.05, y0 + 3.05], color="white", lw=1.4, zorder=3)
    ax.annotate("", xy=(x + 1.15, y0 + 3.45), xytext=(x + 1.15, y0 + 3.2),
                arrowprops=dict(arrowstyle="->", color="white", lw=1.3), zorder=4)

    # 3 graph
    x = slots[2]
    nodes = [(0.7, 3.45), (1.7, 3.4), (1.2, 2.95), (0.95, 2.45), (1.55, 2.45)]
    edges = [(0, 2), (1, 2), (0, 1), (2, 3), (2, 4)]
    for a, b in edges:
        ax.plot(
            [x + nodes[a][0], x + nodes[b][0]],
            [y0 + nodes[a][1], y0 + nodes[b][1]],
            color="#4A5560", lw=1.1, zorder=3,
        )
    for i, (px, py) in enumerate(nodes):
        r = 0.14 if i == 2 else 0.12
        c = TEAL if i == 2 else BLUE
        ax.add_patch(Circle((x + px, y0 + py), r, facecolor=c, zorder=4))

    # 4 bars
    x = slots[3]
    heights = [0.9, 0.65, 1.05, 0.8, 0.95, 0.55]
    for i, hh in enumerate(heights):
        ax.add_patch(Rectangle((x + 0.45 + i * 0.25, y0 + 2.45), 0.16, hh, facecolor=GREEN, zorder=3))
    ax.text(x + w / 2, y0 + 2.25, "768d", ha="center", va="center", fontsize=5.5, color=GREEN)

    # 5 predict
    x = slots[4]
    ax.add_patch(Circle((x + 0.7, y0 + 3.15), 0.16, facecolor=BLUE, zorder=4))
    ax.add_patch(Circle((x + 1.65, y0 + 3.15), 0.16, facecolor=BLUE, zorder=4))
    ax.plot([x + 0.86, x + 1.49], [y0 + 3.15, y0 + 3.15], color=RED, lw=1.5, ls=(0, (2.5, 1.6)), zorder=3)
    # mini roc
    xs = [x + 0.55 + t * 1.3 for t in [0, 0.35, 0.7, 1.0]]
    ys = [y0 + 2.35, y0 + 2.45, y0 + 2.7, y0 + 2.95]
    ax.plot(xs, ys, color=RED, lw=1.3, zorder=3)
    ax.plot([xs[0], xs[-1]], [ys[0], ys[-1]], color=EXT, lw=0.8, ls="--", zorder=2)
    ax.plot([xs[0], xs[0], xs[-1]], [ys[-1], ys[0], ys[0]], color=EDGE, lw=0.8, zorder=2)

    # labels
    for i, x in enumerate(slots):
        cn, en = labels[i]
        color = ACCENT if i == 1 else INK
        ax.text(x + w / 2, y0 + 0.85, cn, ha="center", va="center", fontsize=7, fontweight="bold", color=color)
        ax.text(x + w / 2, y0 + 0.45, en, ha="center", va="center", fontsize=5.5, color="#8A4A28" if i == 1 else MUTED)

    # arrows between cards
    for i in range(4):
        x1 = slots[i] + w + 0.02
        x2 = slots[i + 1] - 0.02
        col = ACCENT if i == 1 else "#4A5560"
        ax.annotate(
            "",
            xy=(x2, y0 + h / 2),
            xytext=(x1, y0 + h / 2),
            arrowprops=dict(arrowstyle="-|>", color=col, lw=1.5, mutation_scale=10),
            zorder=1,
        )

    # legend
    box(ax, 0.35, 0.55, 0.35, 0.28, "white", EXT, 1.0)
    ax.text(0.85, 0.69, "外部数据", ha="left", va="center", fontsize=5.5, color=MUTED)
    box(ax, 2.4, 0.55, 0.35, 0.28, PALE, EDGE, 1.0)
    ax.text(2.9, 0.69, "既有模块", ha="left", va="center", fontsize=5.5, color=MUTED)
    box(ax, 4.5, 0.55, 0.35, 0.28, ACCENT_BG, ACCENT, 1.4)
    ax.text(5.0, 0.69, "本文贡献（3B 概念抽取）", ha="left", va="center", fontsize=5.5, color=MUTED)
    ax.plot([8.3, 8.9], [0.69, 0.69], color=RED, lw=1.4, ls=(0, (2.5, 1.6)))
    ax.text(9.05, 0.69, "预测边", ha="left", va="center", fontsize=5.5, color=MUTED)

    ax.text(
        7.0, 0.22,
        "he8995llama · temporal link prediction on high-entropy literature",
        ha="center", va="center", fontsize=5.5, color="#7A8692",
    )

    png = OUT / "fig_he_pipeline_schematic.png"
    pdf = OUT / "fig_he_pipeline_schematic.pdf"
    fig.savefig(png, bbox_inches="tight", facecolor="white", dpi=300)
    fig.savefig(pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", png)
    print("wrote", pdf)


if __name__ == "__main__":
    draw()
