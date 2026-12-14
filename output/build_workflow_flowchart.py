#!/usr/bin/env python3
"""Publication-grade HE concept-graph workflow flowchart (paper Fig.5 style)."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Rectangle

OUT = Path(r"F:\cursor_project\cursor_project\Matterchat\output\figures\paper_style")
OUT.mkdir(parents=True, exist_ok=True)

for _fp in (
    r"C:\Windows\Fonts\msyh.ttc",
    r"C:\Windows\Fonts\simhei.ttf",
    r"C:\Windows\Fonts\simsun.ttc",
):
    if Path(_fp).exists():
        font_manager.fontManager.addfont(_fp)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=_fp).get_name()
        plt.rcParams["axes.unicode_minus"] = False
        break

INK = "#1B2421"
MUTED = "#5C6762"
TEAL = "#1E4D52"
BLUE = "#2F5D8A"
ORANGE = "#A65B2E"
GREEN = "#2F6B4F"
RED = "#8E3B32"
CREAM = "#F7F5F1"
BOX = "#FFFFFF"
EDGE = "#C9C3B8"


def rounded(ax, x, y, w, h, fc=BOX, ec=EDGE, lw=1.3, rs=0.06, z=2):
    p = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.01,rounding_size={rs}",
        linewidth=lw,
        edgecolor=ec,
        facecolor=fc,
        zorder=z,
    )
    ax.add_patch(p)
    return p


def arrow(ax, x1, y1, x2, y2, color=MUTED):
    ax.add_patch(
        FancyArrowPatch(
            (x1, y1),
            (x2, y2),
            arrowstyle="-|>",
            mutation_scale=15,
            lw=1.6,
            color=color,
            zorder=1,
        )
    )


def txt(ax, x, y, s, size=10, color=INK, weight="normal", ha="center", va="center"):
    ax.text(
        x,
        y,
        s,
        fontsize=size,
        color=color,
        fontweight=weight,
        ha=ha,
        va=va,
        zorder=5,
        linespacing=1.25,
    )


def stage(ax, x, y, w, h, cn, en, bullets, accent):
    rounded(ax, x, y, w, h, fc=BOX, ec=EDGE, lw=1.25, rs=0.05)
    # solid header band
    header_h = 0.72
    ax.add_patch(Rectangle((x, y + h - header_h), w, header_h, facecolor=accent, edgecolor="none", zorder=3))
    # round top visually by covering only body edge
    txt(ax, x + w / 2, y + h - 0.28, cn, size=12, color="white", weight="bold")
    txt(ax, x + w / 2, y + h - 0.52, en, size=8, color="#F2F6F5")
    ty = y + h - header_h - 0.22
    for b in bullets:
        txt(ax, x + 0.12, ty, "•  " + b, size=9, color=INK, ha="left")
        ty -= 0.36


def build():
    fig, ax = plt.subplots(figsize=(14.0, 8.0), dpi=240)
    ax.set_xlim(0, 14.0)
    ax.set_ylim(0, 8.0)
    ax.axis("off")
    fig.patch.set_facecolor(CREAM)
    ax.set_facecolor(CREAM)

    txt(ax, 7.0, 7.62, "高熵陶瓷文献概念链接预测工作流", size=20, weight="bold")
    txt(
        ax,
        7.0,
        7.25,
        "Workflow for high-entropy concept-graph link prediction  ·  run: he8995llama",
        size=10.5,
        color=MUTED,
    )

    # legend chips under subtitle
    chips = [
        (1.3, BLUE, "输入：摘要文本"),
        (5.5, TEAL, "中间：概念图 + 768d 向量"),
        (10.2, RED, "输出：链接概率 / ROC"),
    ]
    for cx, col, lab in chips:
        ax.add_patch(Circle((cx, 6.88), 0.07, facecolor=col, edgecolor="none", zorder=4))
        txt(ax, cx + 0.16, 6.88, lab, size=9, color=MUTED, ha="left")

    w, h = 2.40, 3.05
    ys = 3.45
    xs = [0.40, 3.05, 5.70, 8.35, 11.00]
    accents = [BLUE, ORANGE, TEAL, GREEN, RED]
    stages = [
        ("① 文献收集", "Corpus curation", ["OpenAlex / S2 / WoS", "DOI 去重合并", "HE 8995 篇摘要", "保留发表时间戳"]),
        ("② 概念抽取", "Concept extraction", ["官方 train_xxl 口径", "Qwen2.5-3B QLoRA", "摘要 → 概念列表", "soft-clean 清洗"]),
        ("③ 概念图构建", "Concept graph", ["篇内概念共现成团", "频次与词数过滤", "3395 个节点", "~20 万带时序边"]),
        ("④ 向量编码", "MatSciBERT embed.", ["摘要 token 语境", "概念 span 取均值", "概念向量 768 维", "按 2020/2023 平均"]),
        ("⑤ 链接预测", "Link prediction", ["概念对拼接 1536d", "MLP 链接分类器", "训练窗 ≤2020", "测试窗 →2023"]),
    ]
    for x, acc, st in zip(xs, accents, stages):
        stage(ax, x, ys, w, h, st[0], st[1], st[2], acc)
    for i in range(4):
        arrow(ax, xs[i] + w + 0.04, ys + h / 2, xs[i + 1] - 0.04, ys + h / 2)

    txt(
        ax,
        7.0,
        3.15,
        "复现 Marwitz 等（Nat. Mach. Intell.）框架，适配高熵陶瓷 / 气凝胶文献子集",
        size=9,
        color=MUTED,
    )

    # bottom evaluation panel
    rounded(ax, 0.40, 0.28, 13.2, 2.65, fc="#FFFcf8", ec=EDGE, lw=1.2, rs=0.06)
    txt(ax, 7.0, 2.68, "评估与产出  ·  Evaluation & outputs", size=13, weight="bold", color=TEAL)

    bw, bh = 3.95, 1.85
    by = 0.48
    bottoms = [
        (0.65, BLUE, "数据划分", "Temporal split", ["正 / 负样本边构造", "验证集监控 AUC", "测试集报告 ROC"]),
        (5.025, GREEN, "性能对照", "Model comparison", ["he6868 / he8995 / he8995c", "he8995llama AUC = 0.728", "论文风格 ROC / 概念地图"]),
        (9.40, ORANGE, "下游应用", "Downstream use", ["新兴概念对推荐", "专家可读分析报告", "材料研究方向启发"]),
    ]
    for x, acc, cn, en, bullets in bottoms:
        rounded(ax, x, by, bw, bh, fc=BOX, ec=EDGE, lw=1.05, rs=0.05)
        ax.add_patch(Rectangle((x, by + bh - 0.42), bw, 0.42, facecolor=acc, edgecolor="none", zorder=3))
        txt(ax, x + bw / 2, by + bh - 0.21, f"{cn}  |  {en}", size=11, color="white", weight="bold")
        ty = by + bh - 0.68
        for b in bullets:
            txt(ax, x + 0.22, ty, "•  " + b, size=10, color=INK, ha="left")
            ty -= 0.34

    path_png = OUT / "fig_workflow_flowchart.png"
    path_pdf = OUT / "fig_workflow_flowchart.pdf"
    fig.savefig(path_png, bbox_inches="tight", facecolor=fig.get_facecolor())
    fig.savefig(path_pdf, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print("wrote", path_png)
    print("wrote", path_pdf)


if __name__ == "__main__":
    build()
