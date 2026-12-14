#!/usr/bin/env python3
"""PNG/PDF preview of continuous-path HE schematic (no box-arrow cards)."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle
from matplotlib.path import Path as MPath
from matplotlib.patches import PathPatch

OUT = Path(r"F:\cursor_project\cursor_project\Matterchat\output\figures\paper_style")
font_manager.fontManager.addfont(r"C:\Windows\Fonts\msyh.ttc")
plt.rcParams["font.family"] = font_manager.FontProperties(fname=r"C:\Windows\Fonts\msyh.ttc").get_name()
plt.rcParams["axes.unicode_minus"] = False

ACCENT = "#C45C26"
BLUE = "#2F5D8A"
TEAL = "#1E4D52"
GREEN = "#2F6B4F"
RED = "#8E3B32"
INK = "#1B2421"
MUTED = "#5C6762"
EDGE = "#6B7580"


def ribbon(ax):
    xs = np.linspace(0.4, 13.5, 400)
    # gentle wave along x
    ys = 3.15 + 0.22 * np.sin((xs - 0.4) / 13.1 * 2 * np.pi)
    ax.plot(xs, ys, color="#E7EBEF", lw=28, solid_capstyle="round", zorder=1)
    ax.plot(xs, ys, color="#D5DCE3", lw=11, solid_capstyle="round", zorder=2)
    return xs, ys


def badge(ax, x, y, n, accent=False):
    fc = ACCENT if accent else "white"
    tc = "white" if accent else "#4A5560"
    ax.add_patch(Circle((x, y), 0.22, facecolor=fc, edgecolor=ACCENT if accent else "#4A5560", lw=1.1, zorder=6))
    ax.text(x, y, str(n), ha="center", va="center", fontsize=7, fontweight="bold", color=tc, zorder=7)


def main():
    fig_w = 183 / 25.4
    fig_h = 72 / 25.4
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=300)
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 5.5)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.patch.set_facecolor("white")

    ribbon(ax)

    # stations along path
    stations = [
        (1.4, 3.15, "文献", False),
        (4.0, 2.95, "抽取", True),
        (6.7, 3.05, "概念图", False),
        (9.5, 3.05, "编码", False),
        (12.2, 3.15, "预测", False),
    ]

    # 1 pages
    x, y = stations[0][0], stations[0][1]
    for dx, dy in [(-0.15, -0.05), (0.05, 0.15)]:
        ax.add_patch(
            FancyBboxPatch(
                (x - 0.35 + dx, y - 0.15 + dy), 0.7, 0.95,
                boxstyle="round,pad=0.01,rounding_size=0.05",
                facecolor="#F7F8FA", edgecolor=EDGE, lw=1.1, zorder=4,
            )
        )
    ax.plot([x - 0.15, x + 0.2], [y + 0.55, y + 0.55], color=EDGE, lw=1, zorder=5)
    ax.plot([x - 0.15, x + 0.2], [y + 0.35, y + 0.35], color=EDGE, lw=1, zorder=5)
    badge(ax, x, y + 1.35, 1)

    # 2 extraction accent
    x, y = stations[1][0], stations[1][1]
    ax.add_patch(Circle((x, y + 0.15), 0.95, facecolor="#FFF4ED", edgecolor="none", zorder=3))
    pts = [(x - 0.45, y - 0.15), (x - 0.05, y + 0.25), (x + 0.4, y + 0.55)]
    ax.plot([p[0] for p in pts], [p[1] for p in pts], color=ACCENT, lw=2.0, zorder=4)
    for px, py in pts:
        ax.add_patch(Circle((px, py), 0.13, facecolor=ACCENT, zorder=5))
    ax.annotate("", xy=(x + 0.4, y + 0.85), xytext=(x + 0.4, y + 0.62),
                arrowprops=dict(arrowstyle="->", color=ACCENT, lw=1.3), zorder=5)
    badge(ax, x, y + 1.35, 2, accent=True)

    # 3 graph
    x, y = stations[2][0], stations[2][1]
    nodes = [(x - 0.45, y + 0.45), (x + 0.5, y + 0.55), (x, y + 0.05), (x - 0.25, y - 0.45), (x + 0.35, y - 0.45)]
    for a, b in [(0, 2), (1, 2), (0, 1), (2, 3), (2, 4)]:
        ax.plot([nodes[a][0], nodes[b][0]], [nodes[a][1], nodes[b][1]], color="#4A5560", lw=1.2, zorder=4)
    for i, (px, py) in enumerate(nodes):
        ax.add_patch(Circle((px, py), 0.14 if i == 2 else 0.12, facecolor=TEAL if i == 2 else BLUE, zorder=5))
    badge(ax, x, y + 1.35, 3)

    # 4 bars
    x, y = stations[3][0], stations[3][1]
    heights = [0.85, 0.55, 1.0, 0.7, 0.9, 0.45]
    for i, hh in enumerate(heights):
        ax.add_patch(Rectangle((x - 0.55 + i * 0.2, y - 0.35), 0.14, hh, facecolor=GREEN, zorder=4))
    ax.text(x, y - 0.55, "768d", ha="center", va="center", fontsize=5.5, color=GREEN, zorder=5)
    badge(ax, x, y + 1.35, 4)

    # 5 prediction
    x, y = stations[4][0], stations[4][1]
    ax.add_patch(Circle((x - 0.4, y + 0.25), 0.16, facecolor=BLUE, zorder=5))
    ax.add_patch(Circle((x + 0.4, y + 0.25), 0.16, facecolor=BLUE, zorder=5))
    ax.plot([x - 0.24, x + 0.24], [y + 0.25, y + 0.25], color=RED, lw=1.6, ls=(0, (2.4, 1.5)), zorder=4)
    rx = np.linspace(x - 0.5, x + 0.5, 40)
    ry = y - 0.55 + 0.45 * ((rx - (x - 0.5)) / 1.0) ** 0.7
    ax.plot(rx, ry, color=RED, lw=1.4, zorder=4)
    ax.plot([rx[0], rx[-1]], [ry[0], ry[-1]], color="#9AA3AD", lw=0.8, ls="--", zorder=3)
    ax.plot([rx[0], rx[0], rx[-1]], [ry[-1], ry[0], ry[0]], color="#7A8692", lw=0.8, zorder=3)
    badge(ax, x, y + 1.35, 5)

    # labels under stations
    for x, y, lab, accent in stations:
        ax.text(
            x, 1.15, lab, ha="center", va="center", fontsize=8,
            fontweight="bold" if accent else "normal",
            color=ACCENT if accent else INK, zorder=6,
        )

    # legend
    ax.add_patch(Circle((0.7, 0.45), 0.14, facecolor="#FFF4ED", edgecolor=ACCENT, lw=1.2))
    ax.text(1.0, 0.45, "本文贡献（抽取）", ha="left", va="center", fontsize=5.5, color=MUTED)
    ax.plot([4.0, 4.6], [0.45, 0.45], color=RED, lw=1.5, ls=(0, (2.4, 1.5)))
    ax.text(4.8, 0.45, "预测边", ha="left", va="center", fontsize=5.5, color=MUTED)
    ax.text(13.3, 0.45, "he8995llama", ha="right", va="center", fontsize=5.5, color="#7A8692")

    png = OUT / "fig_he_pipeline_flow.png"
    pdf = OUT / "fig_he_pipeline_flow.pdf"
    fig.savefig(png, bbox_inches="tight", facecolor="white", dpi=300)
    fig.savefig(pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", png)
    print("wrote", pdf)


if __name__ == "__main__":
    main()
