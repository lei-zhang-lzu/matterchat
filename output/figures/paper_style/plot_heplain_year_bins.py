"""Three-period paper counts on a white background."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd

SKILL_SCRIPTS = Path(r"C:\Users\lzu\.agents\skills\nature-figure\scripts")
sys.path.insert(0, str(SKILL_SCRIPTS))
from audit_panel_alignment import require_matplotlib_panel_alignment  # noqa: E402

OUT = Path(r"F:\cursor_project\cursor_project\Matterchat\output\figures\paper_style")
BAR = "#104050"
GRID = "#D0D0D0"
INK = "#1B2421"
SPINE = "#8A8A8A"

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 8,
        "axes.labelsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.linewidth": 0.6,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.edgecolor": SPINE,
        "axes.facecolor": "white",
        "figure.facecolor": "white",
        "axes.unicode_minus": False,
    }
)


def main():
    counts = pd.read_csv(OUT / "heplain_papers_by_year.csv")
    bins = [
        ("Through 2020", int(counts.loc[counts.year <= 2020, "papers"].sum())),
        ("2021–2023", int(counts.loc[counts.year.between(2021, 2023), "papers"].sum())),
        ("From 2024", int(counts.loc[counts.year >= 2024, "papers"].sum())),
    ]
    labels, values = zip(*bins)
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    positions = range(len(values))
    ax.bar(positions, values, width=0.62, color=BAR, zorder=3)
    ax.set_xticks(list(positions), labels)
    ax.set_ylabel("Papers")
    ax.set_ylim(0, 30000)
    ax.set_yticks(range(0, 30001, 5000))
    ax.yaxis.grid(True, color=GRID, linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_color(SPINE)
    for pos, value in zip(positions, values):
        ax.text(pos, value + 600, f"{value:,}", ha="center", va="bottom", fontsize=8, color=INK)
    fig.subplots_adjust(left=0.12, right=0.97, bottom=0.12, top=0.94)
    stem = OUT / "fig_heplain_year_bins"
    require_matplotlib_panel_alignment(
        fig,
        json_out=str(stem.with_suffix(".alignment.json")),
        overlay_svg=str(stem.with_suffix(".alignment.svg")),
        strict=True,
    )
    fig.savefig(stem.with_suffix(".pdf"), facecolor=fig.get_facecolor())
    fig.savefig(stem.with_suffix(".svg"), facecolor=fig.get_facecolor())
    fig.savefig(stem.with_suffix(".png"), dpi=600, facecolor=fig.get_facecolor())
    plt.close(fig)
    print("wrote", stem, bins, "sum", sum(values))


if __name__ == "__main__":
    main()
