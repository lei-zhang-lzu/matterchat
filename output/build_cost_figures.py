#!/usr/bin/env python3
"""Cost / compute figures for the HE concept-link plan (paper-aligned)."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch

OUT = Path(r"F:\cursor_project\cursor_project\Matterchat\output\figures")
OUT.mkdir(parents=True, exist_ok=True)

for fp in (
    r"C:\Windows\Fonts\msyh.ttc",
    r"C:\Windows\Fonts\simhei.ttf",
    r"C:\Windows\Fonts\simsun.ttc",
):
    if Path(fp).exists():
        font_manager.fontManager.addfont(fp)
        name = font_manager.FontProperties(fname=fp).get_name()
        plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
        break
plt.rcParams["axes.unicode_minus"] = False

# Paper-ish muted academic palette (avoid purple AI defaults)
INK = "#1B2421"
MUTED = "#5C6762"
TEAL = "#1E4D52"
RED = "#8E3B32"
CREAM = "#F6F3EE"
WHITE = "#FFFcf8"
LINE = "#D5CCC2"


def style_axes(ax):
    ax.set_facecolor(CREAM)
    for spine in ax.spines.values():
        spine.set_color(LINE)
    ax.tick_params(colors=MUTED)
    ax.yaxis.label.set_color(INK)
    ax.xaxis.label.set_color(INK)
    ax.title.set_color(INK)


def fig_iterative_labeling():
    """Schematic analogous to Marwitz Fig.1 / Fig.6 iterative labeling."""
    fig, ax = plt.subplots(figsize=(11.2, 4.2), dpi=160)
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 4.2)
    ax.axis("off")
    fig.patch.set_facecolor(CREAM)

    boxes = [
        (0.3, 1.3, "1 人工标注\n约 100 篇", TEAL),
        (3.1, 1.3, "2 微调基座\nLLM + LoRA", RED),
        (5.9, 1.3, "3 自动抽取\n+ 人工改正\n再约 100 篇", TEAL),
        (8.7, 1.3, "4 再微调\n合计约 200 篇", RED),
    ]
    for x, y, text, color in boxes:
        patch = FancyBboxPatch(
            (x, y),
            2.4,
            1.8,
            boxstyle="round,pad=0.04,rounding_size=0.08",
            linewidth=1.2,
            edgecolor=color,
            facecolor=WHITE,
        )
        ax.add_patch(patch)
        ax.text(
            x + 1.2,
            y + 0.9,
            text,
            ha="center",
            va="center",
            fontsize=11,
            color=INK,
            fontfamily="sans-serif",
        )

    for x0 in (2.7, 5.5, 8.3):
        ax.annotate(
            "",
            xy=(x0 + 0.35, 2.2),
            xytext=(x0, 2.2),
            arrowprops=dict(arrowstyle="->", color=MUTED, lw=1.6),
        )

    ax.annotate(
        "",
        xy=(4.3, 1.15),
        xytext=(9.9, 1.15),
        arrowprops=dict(
            arrowstyle="->",
            color=RED,
            lw=1.4,
            connectionstyle="arc3,rad=-0.35",
        ),
    )
    ax.text(
        7.0,
        0.35,
        "可迭代：改正集并入后再次微调（论文停在约 200 篇）",
        ha="center",
        fontsize=10,
        color=MUTED,
    )
    ax.text(
        6.0,
        3.85,
        "概念标注迭代（对齐 Marwitz Fig. 1 / Methods）",
        ha="center",
        fontsize=13,
        color=INK,
        fontweight="bold",
    )
    fig.tight_layout()
    path = OUT / "fig_iterative_labeling.png"
    fig.savefig(path, bbox_inches="tight", facecolor=CREAM)
    plt.close(fig)
    return path


def fig_gpu_hours():
    """GPU-hour comparison: paper full vs HE-scale 13B vs local 3B wall time."""
    # Paper: 160 GPU-h for ~221k abstracts on A100.
    # HE-scale 13B infer ≈ 160 * 8995/221000 ≈ 6.5 h; +~1 h fine-tune ≈ 7.5
    # Local 3B: measured ~6–8 s/abs → ~15–20 h wall on RTX 5080 (not A100-h).
    labels = [
        "论文全库 13B\n推理\n(~22.1 万篇)",
        "折合到本项目规模\n13B 推理+微调\n(8995 篇)",
        "本项目 3B QLoRA\n全表推理墙钟\n(RTX 5080)",
        "本项目 3B\n微调墙钟",
    ]
    values = [160, 7.5, 18, 0.15]
    colors = [TEAL, TEAL, RED, RED]

    fig, ax = plt.subplots(figsize=(9.5, 4.6), dpi=160)
    fig.patch.set_facecolor(CREAM)
    style_axes(ax)
    bars = ax.bar(labels, values, color=colors, width=0.62, edgecolor=LINE)
    ax.set_ylabel("GPU / 墙钟小时")
    ax.set_title("算力对照：论文 13B 路径 vs 本项目 3B 路径", fontsize=13, pad=10)
    for bar, v in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(values) * 0.02,
            f"{v:g}",
            ha="center",
            va="bottom",
            fontsize=10,
            color=INK,
        )
    ax.set_ylim(0, max(values) * 1.18)
    ax.text(
        0.01,
        -0.22,
        "注：前两柱为 A100 GPU-小时量级（论文报告 ~160 h；按篇数比例折算）。"
        "后两柱为本机 RTX 5080 实测墙钟，硬件不可直接等价换算。",
        transform=ax.transAxes,
        fontsize=8,
        color=MUTED,
    )
    fig.tight_layout()
    path = OUT / "fig_gpu_hours.png"
    fig.savefig(path, bbox_inches="tight", facecolor=CREAM)
    plt.close(fig)
    return path


def fig_cost_scenarios():
    """Stacked-ish grouped cost ranges in CNY for decision scenarios."""
    # Midpoint estimates; error bars show ranges.
    scenarios = [
        "A 仅 RAKE\n对照闭环",
        "B 3B 本地\n全表标注\n(当前主线)",
        "C 13B 云\n仅 HE 8995",
        "D 13B 云\n论文全库级",
        "E DeepSeek API\n全表草稿\n(非主线)",
    ]
    # components mid: compute, API/data, contingency
    # A: openalex 500 mid, compute 0
    # B: electricity+amort ~50 mid, openalex 500, contingency 100
    # C: A100 ~7.5h * 12元 ≈ 90, plus storage/setup 100, openalex 500 → mid ~700; range 400-1200
    # D: 160h * 12 = 1920, +finetune +ops → mid 2500; range 1600-4500
    # E: deepseek tokens rough mid 40, +openalex
    mids = [500, 650, 750, 2800, 540]
    lows = [300, 350, 400, 1600, 320]
    highs = [1000, 1200, 1500, 4500, 900]
    yerr = [[m - lo for m, lo in zip(mids, lows)], [hi - m for m, hi in zip(mids, highs)]]

    fig, ax = plt.subplots(figsize=(9.8, 4.8), dpi=160)
    fig.patch.set_facecolor(CREAM)
    style_axes(ax)
    x = range(len(scenarios))
    ax.bar(
        x,
        mids,
        yerr=yerr,
        color=[TEAL, RED, TEAL, TEAL, MUTED],
        edgecolor=LINE,
        capsize=4,
        width=0.65,
        error_kw=dict(ecolor=INK, lw=1),
    )
    ax.set_xticks(list(x))
    ax.set_xticklabels(scenarios, fontsize=9)
    ax.set_ylabel("估算费用（人民币，中值；须见区间）")
    ax.set_title("费用情景对照（含 OpenAlex 余量；不含人员工资）", fontsize=13, pad=10)
    for i, m in enumerate(mids):
        ax.text(i, highs[i] + 80, f"{m}", ha="center", fontsize=9, color=INK)
    ax.set_ylim(0, max(highs) * 1.15)
    ax.text(
        0.0,
        -0.28,
        "假设云 A100≈8–15 元/小时取中；本机 5080 增量电费/折旧粗计。"
        "WoS 学校权限记 0。人员标注工时另计。",
        transform=ax.transAxes,
        fontsize=8,
        color=MUTED,
    )
    fig.tight_layout()
    path = OUT / "fig_cost_scenarios.png"
    fig.savefig(path, bbox_inches="tight", facecolor=CREAM)
    plt.close(fig)
    return path


def fig_vram():
    labels = ["Llama-2-13B\nFP16", "Llama-2-13B\n8-bit", "Qwen2.5-3B\nQLoRA 4-bit", "本机 RTX 5080"]
    vals = [26, 14, 8, 16]
    colors = [MUTED, TEAL, RED, INK]

    fig, ax = plt.subplots(figsize=(8.2, 4.2), dpi=160)
    fig.patch.set_facecolor(CREAM)
    style_axes(ax)
    bars = ax.barh(labels, vals, color=colors, edgecolor=LINE, height=0.55)
    ax.axvline(16, color=RED, ls="--", lw=1.2, label="5080 显存 16 GB")
    ax.set_xlabel("约需显存（GB）")
    ax.set_title("显存门槛：为何本机走 3B QLoRA 而非 13B", fontsize=13, pad=10)
    for bar, v in zip(bars, vals):
        ax.text(v + 0.3, bar.get_y() + bar.get_height() / 2, f"{v} GB", va="center", fontsize=10)
    ax.set_xlim(0, 32)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    path = OUT / "fig_vram.png"
    fig.savefig(path, bbox_inches="tight", facecolor=CREAM)
    plt.close(fig)
    return path


def fig_unit_cost():
    """Per-abstract inference cost comparison."""
    # 13B cloud: 7.5h * 12 yuan / 8995 ≈ 0.010 yuan
    # 3B local electricity rough 0.5 kWh/h * 1 yuan * 18h / 8995 ≈ 0.001
    # DeepSeek: assume ~0.005 yuan/abs mid
    labels = ["13B 云 A100\n(折 HE 规模)", "3B 本机 5080\n(电费粗计)", "DeepSeek API\n(草稿量级)"]
    vals = [0.010, 0.001, 0.004]
    fig, ax = plt.subplots(figsize=(7.5, 4.0), dpi=160)
    fig.patch.set_facecolor(CREAM)
    style_axes(ax)
    bars = ax.bar(labels, vals, color=[TEAL, RED, MUTED], edgecolor=LINE, width=0.55)
    ax.set_ylabel("约 元 / 篇")
    ax.set_title("单篇概念抽取边际成本（数量级）", fontsize=13, pad=10)
    for bar, v in zip(bars, vals):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            v + 0.0003,
            f"{v:.3f}",
            ha="center",
            fontsize=10,
        )
    fig.tight_layout()
    path = OUT / "fig_unit_cost.png"
    fig.savefig(path, bbox_inches="tight", facecolor=CREAM)
    plt.close(fig)
    return path


def main():
    paths = [
        fig_iterative_labeling(),
        fig_gpu_hours(),
        fig_cost_scenarios(),
        fig_vram(),
        fig_unit_cost(),
    ]
    for p in paths:
        print(p)


if __name__ == "__main__":
    main()
