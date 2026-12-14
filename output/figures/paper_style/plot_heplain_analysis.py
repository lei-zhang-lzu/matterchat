"""Remaining heplain analysis figures: concept map, growth, hubs, example clique.

The map is a t-SNE of the 2026 MatSciBERT vectors. UMAP is not installed here,
so the figure does not use that name. Grid labels follow the paper's rule:
the highest-degree concept in each cell.
"""
from __future__ import annotations

import gzip
import pickle
import sys
from ast import literal_eval
from collections import Counter
from datetime import date, datetime
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, NullFormatter
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

SKILL_SCRIPTS = Path(r"C:\Users\lzu\.agents\skills\nature-figure\scripts")
sys.path.insert(0, str(SKILL_SCRIPTS))
from audit_panel_alignment import require_matplotlib_panel_alignment  # noqa: E402

ROOT = Path(r"F:\cursor_project\cursor_project\materials_concepts")
OUT = Path(r"F:\cursor_project\cursor_project\Matterchat\output\figures\paper_style")
ORIGIN = date(1970, 1, 1)
INK = "#1F4E79"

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
        "axes.linewidth": 0.6,
        "legend.frameon": False,
        "axes.unicode_minus": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def save(fig, stem, exclude=()):
    require_matplotlib_panel_alignment(
        fig,
        json_out=str(OUT / f"{stem}.alignment.json"),
        overlay_svg=str(OUT / f"{stem}.alignment.svg"),
        exclude_axes=exclude,
        tolerance_pt=1.5,
        gutter_tolerance_pt=1.5,
        strict=True,
    )
    fig.savefig(OUT / f"{stem}.pdf")
    fig.savefig(OUT / f"{stem}.svg")
    fig.savefig(OUT / f"{stem}.png", dpi=300)
    plt.close(fig)
    print("wrote", stem)


def load_edges():
    with (ROOT / "data/graph/edges.heplain.pkl").open("rb") as handle:
        edges = np.asarray(pickle.load(handle)["edges"])
    return edges


def degrees(edges):
    deg = Counter()
    for a, b, _ in edges:
        deg[int(a)] += 1
        deg[int(b)] += 1
    return deg


def plain_log(ax):
    fmt = FuncFormatter(lambda value, _pos: f"{value:g}")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(fmt)
        axis.set_minor_formatter(NullFormatter())


def fig_map(edges):
    lookup = pd.read_csv(ROOT / "data/table/lookup/lookup.heplain.csv")
    names = {int(row.id): str(row.concept) for _, row in lookup.iterrows()}
    cache = OUT / "heplain_tsne_xy.npz"
    if cache.exists():
        stored = np.load(cache)
        xy = stored["xy"]
        ids = stored["ids"].tolist()
        rank = stored["rank"]
        print("map cache", len(ids))
    else:
        deg = degrees(edges)
        with gzip.open(ROOT / "data/model/heplain/word-embs.2026.pkl.gz", "rb") as handle:
            embs = pickle.load(handle)
        ids = sorted(int(key) for key in embs if int(key) in deg)
        print("map points", len(ids))
        matrix = np.stack([np.asarray(embs[i], dtype=np.float32) for i in ids])
        reduced = PCA(n_components=50, random_state=42).fit_transform(matrix)
        xy = TSNE(
            n_components=2,
            perplexity=30,
            learning_rate="auto",
            init="pca",
            random_state=42,
            max_iter=750,
        ).fit_transform(reduced)
        rank = np.array([deg[i] for i in ids], dtype=float)
        np.savez(cache, xy=xy, ids=np.array(ids), rank=rank)
    fig, ax = plt.subplots(figsize=(183 / 25.4, 120 / 25.4))
    ax.scatter(
        xy[:, 0],
        xy[:, 1],
        s=3 + 8 * np.sqrt(rank / rank.max()),
        c=INK,
        alpha=0.35,
        linewidths=0,
        rasterized=True,
    )
    x_edges = np.linspace(xy[:, 0].min(), xy[:, 0].max(), 5)
    y_edges = np.linspace(xy[:, 1].min(), xy[:, 1].max(), 5)
    candidates = []
    for i in range(4):
        for j in range(4):
            mask = (
                (xy[:, 0] >= x_edges[i])
                & (xy[:, 0] <= x_edges[i + 1])
                & (xy[:, 1] >= y_edges[j])
                & (xy[:, 1] <= y_edges[j + 1])
            )
            chosen = np.where(mask)[0]
            if len(chosen) == 0:
                continue
            best = chosen[np.argmax(rank[chosen])]
            label = names.get(ids[best], "")
            if len(label) > 28:
                label = label[:26] + "…"
            candidates.append((rank[best], xy[best, 0], xy[best, 1], label))
    candidates.sort(reverse=True)
    kept = []
    min_dx = 0.11 * (xy[:, 0].max() - xy[:, 0].min())
    min_dy = 0.09 * (xy[:, 1].max() - xy[:, 1].min())
    for score, x, y, label in candidates:
        if any(abs(x - px) < min_dx and abs(y - py) < min_dy for _, px, py, _ in kept):
            continue
        kept.append((score, x, y, label))
        ax.annotate(
            label,
            (x, y),
            fontsize=7,
            ha="center",
            va="bottom",
            color="#1A1A1A",
            xytext=(0, 3),
            textcoords="offset points",
        )
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    ax.set_title("Highest-degree concept in each cell  ·  MatSciBERT, 2026")
    for spine in ax.spines.values():
        spine.set_visible(True)
    fig.subplots_adjust(left=0.06, right=0.98, bottom=0.08, top=0.90)
    save(fig, "fig_heplain_map")


def fig_growth(edges):
    years = np.array(
        [datetime.fromordinal(ORIGIN.toordinal() + int(day)).year for _, _, day in edges]
    )
    works = pd.read_csv(
        ROOT / "data/table/high-entropy.works.csv", usecols=["publication_date"]
    )
    works["year"] = pd.to_datetime(works["publication_date"], errors="coerce").dt.year
    paper_years = works["year"].dropna().astype(int)
    grid = list(range(int(paper_years.min()), int(paper_years.max()) + 1))
    papers = [(paper_years <= year).sum() for year in grid]
    nodes = []
    seen = set()
    order = np.argsort(years)
    cursor = 0
    ends = edges[:, :2].astype(int)
    for year in grid:
        while cursor < len(order) and years[order[cursor]] <= year:
            a, b = ends[order[cursor]]
            seen.add(int(a))
            seen.add(int(b))
            cursor += 1
        nodes.append(len(seen))
    fig, ax = plt.subplots(figsize=(120 / 25.4, 78 / 25.4))
    ax.plot(grid, papers, color=INK, lw=1.3, marker="o", ms=2.4, label="Papers")
    ax.plot(grid, nodes, color="#C47B2B", lw=1.3, marker="o", ms=2.4, label="Concepts in the graph")
    ax.set_xlabel("Year")
    ax.set_ylabel("Cumulative count")
    ax.set_xlim(grid[0], grid[-1])
    ax.legend(loc="upper left", fontsize=8)
    fig.subplots_adjust(left=0.14, right=0.97, bottom=0.16, top=0.94)
    save(fig, "fig_heplain_growth")
    print("growth", grid[0], grid[-1], "papers", papers[-1], "nodes", nodes[-1])


def fig_hubs():
    lookup = pd.read_csv(ROOT / "data/table/lookup/lookup.heplain.csv")
    top = lookup[lookup.in_graph].nlargest(12, "count").iloc[::-1]
    fig, ax = plt.subplots(figsize=(120 / 25.4, 88 / 25.4))
    ax.barh(top["concept"], top["count"], color=INK, height=0.62)
    ax.set_xlabel("Papers containing the concept")
    ax.tick_params(axis="y", length=0)
    fig.subplots_adjust(left=0.42, right=0.96, bottom=0.12, top=0.96)
    save(fig, "fig_heplain_hubs")


def parse_concepts(value):
    if not isinstance(value, str) or not value.strip():
        return []
    try:
        parsed = literal_eval(value)
        if isinstance(parsed, (list, tuple, set)):
            return [str(item).lower() for item in parsed]
    except (SyntaxError, ValueError):
        pass
    return [part.strip().lower() for part in value.split(",") if part.strip()]


def fig_clique(edges):
    deg = degrees(edges)
    lookup = pd.read_csv(ROOT / "data/table/lookup/lookup.heplain.csv")
    in_graph = set(lookup.loc[lookup.in_graph, "concept"].str.lower())
    works = pd.read_csv(
        ROOT / "data/table/high-entropy.works.csv",
        usecols=["id", "publication_date", "llama_concepts"],
    )
    works["year"] = pd.to_datetime(works["publication_date"], errors="coerce").dt.year
    works["concepts"] = works["llama_concepts"].map(parse_concepts)
    works["kept"] = works["concepts"].map(lambda items: [c for c in items if c in in_graph])
    early = works[(works.year <= 2018) & (works.kept.map(len).between(4, 7))]
    late = works[(works.year >= 2024) & (works.kept.map(len).between(4, 7))]
    early = early.sample(min(400, len(early)), random_state=7)
    late = late.sample(min(400, len(late)), random_state=11)
    chosen = None
    for _, left in early.iterrows():
        left_set = set(left.kept)
        for _, right in late.iterrows():
            shared = left_set & set(right.kept)
            union = left_set | set(right.kept)
            if len(shared) == 1 and 6 <= len(union) <= 9:
                chosen = (left, right, shared)
                break
        if chosen:
            break
    if chosen is None:
        raise SystemExit("no example clique")
    left, right, shared = chosen
    print("clique", left.id, int(left.year), right.id, int(right.year), shared)
    nodes = list(dict.fromkeys(left.kept + right.kept))
    pos_angle = np.linspace(0, 2 * np.pi, len(nodes), endpoint=False)
    pos = {node: (np.cos(angle), np.sin(angle)) for node, angle in zip(nodes, pos_angle)}
    fig, ax = plt.subplots(figsize=(140 / 25.4, 110 / 25.4))
    early_nodes = [node for node in left.kept if node not in shared]
    late_nodes = [node for node in right.kept if node not in shared]
    def draw_clique(members, color):
        for i, a in enumerate(members):
            for b in members[i + 1 :]:
                ax.plot([pos[a][0], pos[b][0]], [pos[a][1], pos[b][1]], color=color, lw=0.8, zorder=1)
    draw_clique(left.kept, INK)
    draw_clique(right.kept, "#C47B2B")
    # Candidate links between the two papers that are not already co-mentioned.
    late_only = [node for node in right.kept if node not in left.kept]
    early_only = [node for node in left.kept if node not in right.kept]
    for a in early_only:
        for b in late_only:
            ax.plot(
                [pos[a][0], pos[b][0]],
                [pos[a][1], pos[b][1]],
                color="#B0B7C3",
                lw=0.6,
                ls=(0, (1, 1.4)),
                zorder=0,
            )
    ax.scatter([pos[n][0] for n in early_nodes], [pos[n][1] for n in early_nodes], s=28, c=INK, zorder=3)
    ax.scatter([pos[n][0] for n in late_nodes], [pos[n][1] for n in late_nodes], s=28, c="#C47B2B", zorder=3)
    for node in shared:
        ax.scatter([pos[node][0]], [pos[node][1]], s=36, c="#1A1A1A", zorder=4)
    for node, (x, y) in pos.items():
        ax.text(
            x * 1.38,
            y * 1.38,
            node,
            fontsize=7,
            ha="left" if x >= 0 else "right",
            va="center",
            color="#1A1A1A",
        )
    ax.set_xlim(-2.15, 2.15)
    ax.set_ylim(-1.85, 1.75)
    ax.set_axis_off()
    ax.set_title(
        f"Solid edges co-occur in one abstract    {int(left.year)} navy    {int(right.year)} orange\n"
        "Black node is in both abstracts; dotted edges are not",
        pad=2,
    )
    fig.subplots_adjust(left=0.04, right=0.96, bottom=0.04, top=0.86)
    save(fig, "fig_heplain_clique")


def main():
    edges = load_edges()
    wanted = set(sys.argv[1:]) or {"growth", "hubs", "clique", "map"}
    if "growth" in wanted:
        fig_growth(edges)
    if "hubs" in wanted:
        fig_hubs()
    if "clique" in wanted:
        fig_clique(edges)
    if "map" in wanted:
        fig_map(edges)


if __name__ == "__main__":
    main()
