"""English-labeled supplementary figures for the high-entropy concept graph."""
from __future__ import annotations

import pickle
import re
import sys
from collections import Counter
from datetime import date, datetime
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SKILL_SCRIPTS = Path(r"C:\Users\lzu\.agents\skills\nature-figure\scripts")
sys.path.insert(0, str(SKILL_SCRIPTS))
from audit_panel_alignment import require_matplotlib_panel_alignment  # noqa: E402

ROOT = Path(r"F:\cursor_project\cursor_project\materials_concepts")
OUT = Path(r"F:\cursor_project\cursor_project\Matterchat\output\si")
ORIGIN = date(1970, 1, 1)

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

TEAL = ["#D9E2EC", "#9FB6C9", "#5E86A6", "#1F4E79", "#0E2A43"]
LLAMA = "#1F4E79"
CLEAN = "#C47B2B"


def load_edges(path: Path):
    with path.open("rb") as handle:
        graph = pickle.load(handle)
    return np.asarray(graph["edges"])


def years_of(edges):
    return np.array(
        [datetime.fromordinal(ORIGIN.toordinal() + int(day)).year for _, _, day in edges]
    )


def concentration_curve(edges, years, cutoff):
    sub = edges[years <= cutoff]
    deg = Counter()
    for a, b, _ in sub:
        deg[int(a)] += 1
        deg[int(b)] += 1
    ordered = np.array(sorted(deg.values(), reverse=True), dtype=float)
    x = np.arange(1, len(ordered) + 1) / len(ordered)
    y = np.cumsum(ordered) / ordered.sum()
    return x, y, len(ordered), len(sub)


def share_at(x, y, fraction):
    return float(y[np.searchsorted(x, fraction, side="left")])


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


def fig_graph():
    edges = load_edges(ROOT / "data/graph/edges.he8995clean.pkl")
    years = years_of(edges)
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
    ax.xaxis.set_major_formatter(plain)
    ax.yaxis.set_major_formatter(plain)
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.yaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_xlabel("Node degree")
    ax.set_ylabel("Number of nodes")
    ax.set_title("(a)  Degree distribution")
    ax.grid(True, which="both", color="#E6E6E6", linewidth=0.4, zorder=0)

    ax = axes[1]
    cutoffs = (2016, 2018, 2020, 2023, 2025)
    print("CONCENTRATION")
    for color, cutoff in zip(TEAL, cutoffs):
        x, y, n_nodes, n_edges = concentration_curve(edges, years, cutoff)
        ax.plot(x * 100, y * 100, color=color, lw=1.3, label=str(cutoff))
        p10 = share_at(x, y, 0.10)
        p20 = share_at(x, y, 0.20)
        print(cutoff, "nodes", n_nodes, "edges", n_edges, "p10", round(p10, 4), "p20", round(p20, 4))
    ax.plot([0, 100], [0, 100], ls="--", color="#B0B7C3", lw=0.7, label="Equal share")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Nodes, ranked by degree (%)")
    ax.set_ylabel("Incident edge ends (%)")
    ax.set_title("(b)  Concentration by year")
    ax.legend(
        title="Graph through",
        loc="lower right",
        frameon=False,
        fontsize=8,
        title_fontsize=8,
    )
    fig.tight_layout(w_pad=1.6)
    save(fig, "fig_si_graph")
    print("mode", int(Counter(vals).most_common(1)[0][0]), "count", int(Counter(vals).most_common(1)[0][1]))
    print("nodes", len(vals), "min", int(vals.min()), "max", int(vals.max()))


def fig_auc():
    fig, ax = plt.subplots(figsize=(3.50, 3.15))
    series = (
        ("he8995llama", "Before tag cleanup", LLAMA),
        ("he8995clean", "After tag cleanup", CLEAN),
    )
    for run, label, color in series:
        text = (ROOT / f"logs/train-{run}.log").read_text(encoding="utf-8", errors="ignore")
        rows = [
            (int(epoch), float(auc))
            for epoch, auc in re.findall(r"Epoch: (\d+), Loss: [0-9.]+, AUC: ([0-9.]+)", text)
        ]
        xs, ys = zip(*rows)
        ax.plot(xs, ys, color=color, lw=1.3, marker="o", ms=2.4, label=label)
        best_i = int(np.argmax(ys))
        ax.scatter([xs[best_i]], [ys[best_i]], s=16, color=color, zorder=4)
        print(run, "best", xs[best_i], round(ys[best_i], 4), "last", xs[-1], round(ys[-1], 4))
    ax.set_xlim(0, 210)
    ax.set_ylim(0.50, 0.80)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Test ROC-AUC")
    ax.set_title("Checkpoint evaluated on the test split")
    ax.legend(loc="lower right")
    ax.grid(axis="y", color="#E6E6E6", linewidth=0.4)
    fig.tight_layout()
    save(fig, "fig_si_test_auc")


def aerogel_nodes():
    lookup = pd.read_csv(ROOT / "data/table/lookup/lookup.he8995clean.csv")
    hit = lookup[lookup["concept"].str.contains("aerogel", case=False, na=False)]
    print("AEROGEL_NODES", len(hit))
    print(hit["concept"].head(12).tolist())


if __name__ == "__main__":
    fig_graph()
    fig_auc()
    aerogel_nodes()
