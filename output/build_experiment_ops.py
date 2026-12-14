#!/usr/bin/env python3
"""Experimental operations figure paired with the project overview."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Circle, FancyBboxPatch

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
PALE = "#F4F1EB"
LINE = "#E4DFD6"


def card(ax, x, y, w, h, edge=LINE, lw=1.0):
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.012,rounding_size=0.04",
            facecolor="white", edgecolor=edge, linewidth=lw, zorder=2,
        )
    )


def main():
    fig, ax = plt.subplots(figsize=(13.6, 7.8), dpi=200)
    ax.set_xlim(0, 13.6)
    ax.set_ylim(0, 7.8)
    ax.axis("off")
    fig.patch.set_facecolor(PALE)
    ax.set_facecolor(PALE)

    ax.text(0.4, 7.35, "关键实验操作", fontsize=22, fontweight="bold", color=INK, va="center")
    ax.text(0.4, 6.92, "he8995llama 实际执行步骤  ·  参数取自已跑完的脚本", fontsize=11, color=MUTED, va="center")

    stages = [
        (
            "1", BLUE, "语料合并",
            ["OpenAlex / S2 / WoS", "按 DOI 去重", "保留发表年份"],
            "8995 篇",
        ),
        (
            "2", ACCENT, "概念抽取",
            ["Qwen2.5-3B", "官方 200 条 QLoRA", "摘要 + #KEYWORDS#", "4bit · greedy · 128 token"],
            "清洗后 ≤20 / 篇",
        ),
        (
            "3", TEAL, "共现构图",
            ["同篇概念两两连边", "出现 ≥5 · 词数 2–8", "元素出现 ≥3"],
            "3395 节点 · 20.2万边",
        ),
        (
            "4", GREEN, "语境编码",
            ["MatSciBERT", "span 均值 · 768 维", "未命中用全文均值", "按 ≤2020 / ≤2023 平均"],
            "成对输入 1536",
        ),
        (
            "5", ACCENT, "链接分类",
            ["训练窗 ≤2020", "测试 5000 对 →2023", "MLP 1536-1024-819-10-1", "lr 0.001 · 200 epoch"],
            "AUC 0.728",
        ),
    ]

    x0, w, gap = 0.38, 2.48, 0.16
    y, h = 1.28, 5.35
    # rail behind the step numbers
    ax.plot([x0 + 0.35, x0 + 4 * (w + gap) + 0.35], [y + h - 0.42, y + h - 0.42], color="#D5D0C6", lw=2.0, zorder=1)

    for i, (num, col, title, ops, result) in enumerate(stages):
        x = x0 + i * (w + gap)
        edge = ACCENT if i in (1, 4) else LINE
        card(ax, x, y, w, h, edge=edge, lw=1.4 if i in (1, 4) else 1.0)
        cx = x + w / 2
        ax.add_patch(Circle((cx, y + h - 0.42), 0.22, facecolor=col, edgecolor="white", lw=1.5, zorder=4))
        ax.text(cx, y + h - 0.42, num, ha="center", va="center", fontsize=11, fontweight="bold", color="white", zorder=5)
        ax.text(cx, y + h - 0.95, title, ha="center", va="center", fontsize=14, fontweight="bold", color=INK)

        ty = y + h - 1.45
        for line in ops:
            ax.text(x + 0.18, ty, line, ha="left", va="center", fontsize=10.5, color=INK)
            ty -= 0.48

        ax.add_patch(
            FancyBboxPatch(
                (x + 0.16, y + 0.22), w - 0.32, 0.55,
                boxstyle="round,pad=0.006,rounding_size=0.08",
                facecolor="#F7F4EE", edgecolor="none", zorder=3,
            )
        )
        ax.text(cx, y + 0.49, result, ha="center", va="center", fontsize=12, fontweight="bold", color=col, zorder=4)

    ax.text(
        0.45, 0.72,
        "时间切分：正样本来自之后 3 年新出现的边；验证集监控 AUC，测试集报告 ROC。",
        fontsize=11, color=MUTED, va="center",
    )
    ax.text(
        0.45, 0.32,
        "抽检 40 篇：A 21 / B 16 / C 3。主要噪声是重复短语、词尾误删和化学式被拆开。",
        fontsize=11, color=INK, va="center",
    )

    png = OUT / "fig_experiment_ops.png"
    pdf = OUT / "fig_experiment_ops.pdf"
    fig.savefig(png, bbox_inches="tight", facecolor=fig.get_facecolor(), dpi=200)
    fig.savefig(pdf, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(png)
    print(pdf)


if __name__ == "__main__":
    main()
