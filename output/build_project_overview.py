#!/usr/bin/env python3
"""One-page visual overview of the HE concept-graph project."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.patches import Circle, FancyBboxPatch, Wedge

OUT = Path(r"F:\cursor_project\cursor_project\Matterchat\output\figures\paper_style")
font_manager.fontManager.addfont(r"C:\Windows\Fonts\msyh.ttc")
plt.rcParams["font.family"] = font_manager.FontProperties(fname=r"C:\Windows\Fonts\msyh.ttc").get_name()
plt.rcParams["axes.unicode_minus"] = False

INK = "#1B2421"
MUTED = "#5C6762"
TEAL = "#1E4D52"
BLUE = "#2F5D8A"
GREEN = "#2F6B4F"
ACCENT = "#C45C26"
RED = "#8E3B32"
PALE = "#F4F1EB"
LINE = "#E4DFD6"


def card(ax, x, y, w, h):
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.012,rounding_size=0.03",
            facecolor="white", edgecolor=LINE, linewidth=1.0, zorder=2,
        )
    )


def main():
    fig, ax = plt.subplots(figsize=(13.2, 7.4), dpi=200)
    ax.set_xlim(0, 13.2)
    ax.set_ylim(0, 7.4)
    ax.axis("off")
    fig.patch.set_facecolor(PALE)
    ax.set_facecolor(PALE)

    ax.text(0.45, 6.95, "高熵文献概念图 · 项目一览", fontsize=22, fontweight="bold", color=INK, va="center")
    ax.text(0.45, 6.52, "he8995llama  ·  3B 概念抽取 + MatSciBERT + 链接预测", fontsize=11, color=MUTED, va="center")

    # headline numbers
    headlines = [
        ("8995", "篇文献"),
        ("3395", "图节点"),
        ("20.2万", "共现边"),
        ("0.728", "测试 AUC"),
    ]
    colors = [BLUE, TEAL, GREEN, ACCENT]
    for i, ((num, lab), col) in enumerate(zip(headlines, colors)):
        x = 0.45 + i * 3.2
        card(ax, x, 5.15, 2.95, 1.15)
        ax.add_patch(Circle((x + 0.38, 5.72), 0.12, facecolor=col, zorder=3))
        ax.text(x + 0.62, 5.95, num, fontsize=22, fontweight="bold", color=INK, va="center")
        ax.text(x + 0.62, 5.45, lab, fontsize=11, color=MUTED, va="center")

    # year distribution
    card(ax, 0.45, 2.35, 4.15, 2.55)
    ax.text(0.7, 4.55, "文献年份", fontsize=13, fontweight="bold", color=INK)
    years = ["≤2020", "2021–23", "≥2024"]
    counts = np.array([1820, 2232, 4943])
    ymax = 5600
    for i, (lab, c, col) in enumerate(zip(years, counts, ["#8AA0B4", BLUE, TEAL])):
        h = 1.7 * c / ymax
        ax.add_patch(FancyBboxPatch((1.15 + i * 1.15, 2.7), 0.72, h,
                                    boxstyle="round,pad=0.004,rounding_size=0.04",
                                    facecolor=col, edgecolor="none", zorder=3))
        ax.text(1.51 + i * 1.15, 2.7 + h + 0.12, str(c), ha="center", fontsize=9, color=INK)
        ax.text(1.51 + i * 1.15, 2.52, lab, ha="center", fontsize=9, color=MUTED)

    # AUC comparison
    card(ax, 4.8, 2.35, 4.55, 2.55)
    ax.text(5.05, 4.55, "同一 MLP · 不同概念图", fontsize=13, fontweight="bold", color=INK)
    runs = [("he6868", 0.675), ("he8995", 0.685), ("he8995c", 0.696), ("he8995llama", 0.728)]
    for i, (name, auc) in enumerate(runs):
        y = 4.15 - i * 0.42
        ax.text(5.05, y, name, fontsize=10, color=INK, va="center")
        ax.add_patch(FancyBboxPatch((6.55, y - 0.1), 2.15, 0.2,
                                    boxstyle="round,pad=0.002,rounding_size=0.08",
                                    facecolor="#E7E4DE", edgecolor="none", zorder=3))
        width = 2.15 * (auc - 0.60) / 0.18
        col = ACCENT if name == "he8995llama" else TEAL
        ax.add_patch(FancyBboxPatch((6.55, y - 0.1), width, 0.2,
                                    boxstyle="round,pad=0.002,rounding_size=0.08",
                                    facecolor=col, edgecolor="none", zorder=4))
        ax.text(8.85, y, f"{auc:.3f}", fontsize=10, color=INK, va="center", ha="left")

    # QA donut
    card(ax, 9.55, 2.35, 3.2, 2.55)
    ax.text(9.8, 4.55, "标签抽检 40 篇", fontsize=13, fontweight="bold", color=INK)
    cx, cy, r = 11.15, 3.35, 0.72
    parts = [(21, GREEN, "A 可用"), (16, "#C4956A", "B 有噪"), (3, RED, "C 差")]
    start = 90
    total = 40
    for n, col, _ in parts:
        theta = 360 * n / total
        ax.add_patch(Wedge((cx, cy), r, start - theta, start, width=0.28, facecolor=col, edgecolor="white", lw=1.2, zorder=4))
        start -= theta
    ax.text(cx, cy, "92.5%", ha="center", va="center", fontsize=12, fontweight="bold", color=INK, zorder=5)
    ax.text(9.85, 2.55, "A 21   B 16   C 3", fontsize=10, color=MUTED)

    # status strip
    card(ax, 0.45, 0.35, 12.3, 1.75)
    ax.text(0.7, 1.75, "现在停在这里", fontsize=13, fontweight="bold", color=INK)
    done = "全表标注  ·  构图  ·  编码  ·  训练完成"
    nxt = "下一步：改清洗（去词尾误删、合并重复、丢掉残片），再决定是否重训"
    ax.text(0.7, 1.25, done, fontsize=12, color=TEAL)
    ax.text(0.7, 0.75, nxt, fontsize=12, color=INK)

    png = OUT / "fig_project_overview.png"
    pdf = OUT / "fig_project_overview.pdf"
    fig.savefig(png, bbox_inches="tight", facecolor=fig.get_facecolor(), dpi=200)
    fig.savefig(pdf, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(png)
    print(pdf)


if __name__ == "__main__":
    main()
