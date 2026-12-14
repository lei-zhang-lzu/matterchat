"""English figures for the heplain supplementary information."""
from __future__ import annotations

import re
import sys
from collections import Counter
from datetime import date, datetime
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

SKILL_SCRIPTS = Path(r"C:\Users\lzu\.agents\skills\nature-figure\scripts")
sys.path.insert(0, str(SKILL_SCRIPTS))
from audit_panel_alignment import require_matplotlib_panel_alignment  # noqa: E402

ROOT = Path(r"F:\cursor_project\cursor_project\materials_concepts")
OUT = Path(r"F:\cursor_project\cursor_project\Matterchat\output\si")
ORIGIN = date(1970, 1, 1)
TEAL = ["#D9E2EC", "#9FB6C9", "#5E86A6", "#1F4E79", "#0E2A43"]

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
        "legend.fontsize": 8,
        "legend.title_fontsize": 8,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.6,
        "legend.frameon": False,
        "axes.unicode_minus": False,
    }
)


def load_edges():
    import pickle

    with (ROOT / "data/graph/edges.heplain.pkl").open("rb") as handle:
        graph = pickle.load(handle)
    return np.asarray(graph["edges"])


def save(fig, stem):
    require_matplotlib_panel_alignment(
        fig,
        json_out=OUT / f"{stem}.alignment.json",
        overlay_svg=OUT / f"{stem}.alignment.svg",
        tolerance_pt=1.5,
        gutter_tolerance_pt=1.5,
        strict=True,
    )
    fig.savefig(OUT / f"{stem}.svg", bbox_inches="tight")
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_graph(edges):
    years = np.array(
        [datetime.fromordinal(ORIGIN.toordinal() + int(day)).year for _, _, day in edges]
    )
    deg = Counter()
    for a, b, _ in edges:
        deg[int(a)] += 1
        deg[int(b)] += 1
    vals = np.array(list(deg.values()))

    fig, axes = plt.subplots(1, 2, figsize=(7.20, 3.15))
    ax = axes[0]
    bins = np.logspace(np.log10(vals.min()), np.log10(vals.max()), 28)
    hist, bin_edges = np.histogram(vals, bins=bins)
    centers = np.sqrt(bin_edges[:-1] * bin_edges[1:])
    mask = hist > 0
    ax.scatter(centers[mask], hist[mask], s=12, c="#1F4E79", linewidths=0, zorder=3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    plain = plt.FuncFormatter(lambda value, _pos: f"{value:g}")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(plain)
        axis.set_minor_formatter(plt.NullFormatter())
    ax.set_xlabel("Node degree")
    ax.set_ylabel("Number of nodes")
    ax.set_title("(a)  Degree distribution")
    ax.grid(True, which="both", color="#E6E6E6", linewidth=0.4, zorder=0)

    ax = axes[1]
    for color, cutoff in zip(TEAL, (2016, 2018, 2020, 2023, 2025)):
        sub = edges[years <= cutoff]
        local = Counter()
        for a, b, _ in sub:
            local[int(a)] += 1
            local[int(b)] += 1
        ordered = np.array(sorted(local.values(), reverse=True), dtype=float)
        x = np.arange(1, len(ordered) + 1) / len(ordered)
        y = np.cumsum(ordered) / ordered.sum()
        ax.plot(x * 100, y * 100, color=color, lw=1.3, label=str(cutoff))
    ax.plot([0, 100], [0, 100], ls="--", color="#B0B7C3", lw=0.7, label="Equal share")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Nodes, ranked by degree (%)")
    ax.set_ylabel("Incident edge ends (%)")
    ax.set_title("(b)  Concentration by year")
    ax.legend(title="Graph through", loc="lower right", frameon=False, fontsize=8, title_fontsize=8)
    fig.tight_layout(w_pad=1.6)
    save(fig, "fig_heplain_graph")


def fig_auc():
    text = (ROOT / "logs/train-heplain.log").read_text(encoding="utf-8", errors="ignore")
    rows = [
        (int(epoch), float(auc))
        for epoch, auc in re.findall(r"Epoch: (\d+), Loss: [0-9.]+, AUC: ([0-9.]+)", text)
    ]
    xs, ys = zip(*rows)
    fig, ax = plt.subplots(figsize=(3.50, 3.15))
    ax.plot(xs, ys, color="#1F4E79", lw=1.3, marker="o", ms=2.6, label="heplain")
    best_i = int(np.argmax(ys))
    ax.scatter([xs[best_i]], [ys[best_i]], s=18, color="#1F4E79", zorder=4)
    ax.set_xlim(0, 210)
    ax.set_ylim(0.50, 0.80)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Test ROC-AUC")
    ax.set_title("Checkpoint evaluated on the test split")
    ax.legend(loc="lower right")
    ax.grid(axis="y", color="#E6E6E6", linewidth=0.4)
    fig.tight_layout()
    save(fig, "fig_heplain_auc")
    print("best", xs[best_i], ys[best_i], "last", xs[-1], ys[-1], "n", len(xs))


if __name__ == "__main__":
    fig_graph(load_edges())
    fig_auc()
