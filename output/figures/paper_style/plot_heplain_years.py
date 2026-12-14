"""Annual paper counts in the heplain works table."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd

SKILL_SCRIPTS = Path(r"C:\Users\lzu\.agents\skills\nature-figure\scripts")
sys.path.insert(0, str(SKILL_SCRIPTS))
from audit_panel_alignment import require_matplotlib_panel_alignment  # noqa: E402

ROOT = Path(r"F:\cursor_project\cursor_project\materials_concepts")
OUT = Path(r"F:\cursor_project\cursor_project\Matterchat\output\figures\paper_style")

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 7,
        "axes.labelsize": 7,
        "axes.titlesize": 7,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "axes.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.unicode_minus": False,
    }
)


def main():
    works = pd.read_csv(ROOT / "data/table/high-entropy.works.csv", usecols=["publication_date"])
    years = pd.to_datetime(works["publication_date"], errors="coerce").dt.year.astype(int)
    counts = years.value_counts().sort_index()
    frame = counts.rename_axis("year").reset_index(name="papers")
    frame.to_csv(OUT / "heplain_papers_by_year.csv", index=False)

    fig, ax = plt.subplots(figsize=(183 / 25.4, 78 / 25.4))
    ax.bar(frame["year"], frame["papers"], width=0.82, color="#1F4E79", linewidth=0)
    ax.set_xlim(frame["year"].min() - 0.6, frame["year"].max() + 0.6)
    ax.set_ylim(0, frame["papers"].max() * 1.06)
    ax.set_xticks(list(range(1960, 2030, 10)))
    ax.set_xlabel("Publication year")
    ax.set_ylabel("Papers")
    fig.subplots_adjust(left=0.08, right=0.985, bottom=0.16, top=0.94)
    stem = OUT / "fig_heplain_years"
    require_matplotlib_panel_alignment(
        fig,
        json_out=str(stem.with_suffix(".alignment.json")),
        overlay_svg=str(stem.with_suffix(".alignment.svg")),
        tolerance_pt=1.5,
        strict=True,
    )
    fig.savefig(stem.with_suffix(".pdf"))
    fig.savefig(stem.with_suffix(".svg"))
    fig.savefig(stem.with_suffix(".png"), dpi=300)
    plt.close(fig)
    peak = frame.loc[frame["papers"].idxmax()]
    print("wrote", stem, "peak", int(peak.year), int(peak.papers), "n", int(frame.papers.sum()))


if __name__ == "__main__":
    main()
