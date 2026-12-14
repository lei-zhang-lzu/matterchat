#!/usr/bin/env python3
"""Paper-style figures for HE concept-graph runs (Marwitz NMI style)."""

from __future__ import annotations

import gzip
import pickle
import re
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import torch
from matplotlib.ticker import ScalarFormatter
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import roc_auc_score, roc_curve
from torch import nn

ROOT = Path(r"F:\cursor_project\cursor_project\materials_concepts")
OUT = Path(r"F:\cursor_project\cursor_project\Matterchat\output\figures\paper_style")
OUT.mkdir(parents=True, exist_ok=True)

RUNS = [
    ("he6868", "he6868 (RAKE)", "#4C78A8"),
    ("he8995", "he8995 (RAKE raw)", "#F58518"),
    ("he8995c", "he8995c (RAKE clean)", "#E45756"),
    ("he8995llama", "he8995llama (3B QLoRA)", "#54A24B"),
]
LAYERS = [1536, 1024, 819, 10, 1]
DROPOUT = 0.1
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.titlesize": 14,
        "axes.labelsize": 12,
        "figure.dpi": 160,
        "savefig.dpi": 220,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


class BaselineNetwork(nn.Module):
    def __init__(self, layer_dims, dropout):
        super().__init__()
        layers = []
        for in_, out_ in zip(layer_dims[:-1], layer_dims[1:]):
            layers += [
                nn.Linear(in_, out_),
                nn.BatchNorm1d(out_),
                nn.ReLU(),
                nn.Dropout(p=dropout),
            ]
        layers.pop()
        layers.pop()
        layers.append(nn.Sigmoid())
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def load_pickle(path: Path):
    with open(path, "rb") as f:
        return pickle.load(f)


def load_gz(path: Path):
    with gzip.open(path, "rb") as f:
        return pickle.load(f)


def as_np(v):
    if hasattr(v, "detach"):
        v = v.detach().cpu().numpy()
    return np.asarray(v, dtype=np.float32)


def concat_pair(embs, i, j):
    return np.concatenate([as_np(embs[i]), as_np(embs[j])])


@torch.no_grad()
def predict_run(run: str):
    data = load_pickle(ROOT / f"data/model/{run}/data.pkl")
    embs = load_gz(ROOT / f"data/model/{run}/word-embs.2023.pkl.gz")
    pairs = data["X_test"]
    y = np.asarray(data["y_test"], dtype=np.float32)
    X = np.stack([concat_pair(embs, int(a), int(b)) for a, b in pairs]).astype(np.float32)
    model = BaselineNetwork(LAYERS, DROPOUT).to(DEVICE)
    state = torch.load(ROOT / f"data/model/{run}/model.pt", map_location=DEVICE)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    model.load_state_dict(state)
    model.eval()
    preds = []
    bs = 2048
    for i in range(0, len(X), bs):
        t = torch.tensor(X[i : i + bs], device=DEVICE)
        preds.append(model(t).detach().cpu().numpy().ravel())
    return y, np.concatenate(preds)


def fig_roc():
    fig, (ax, zoom) = plt.subplots(1, 2, figsize=(10.8, 5.2))
    rows = []
    handles = []
    for run, label, color in RUNS:
        y, p = predict_run(run)
        fpr, tpr, _ = roc_curve(y, p)
        auc = roc_auc_score(y, p)
        rows.append((run, auc, int(y.sum()), len(y)))
        (line,) = ax.plot(fpr, tpr, color=color, lw=2.0, label=f"{label}    AUC = {auc:.3f}")
        zoom.plot(fpr, tpr, color=color, lw=2.0)
        handles.append(line)
    (rand,) = ax.plot([0, 1], [0, 1], ls="--", color="#8899AA", lw=1.2, label="Random")
    zoom.plot([0, 0.25], [0, 0.25], ls="--", color="#8899AA", lw=1.2)
    handles.append(rand)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Full ROC")
    ax.grid(alpha=0.2)
    zoom.set_xlim(0, 0.25)
    zoom.set_ylim(0, 0.70)
    zoom.set_xlabel("False Positive Rate")
    zoom.set_ylabel("True Positive Rate")
    zoom.set_title("Low-FPR zoom")
    zoom.grid(alpha=0.25)
    fig.suptitle("Link prediction ROC  ·  test window 2020–2023", fontsize=14)
    fig.legend(
        handles,
        [h.get_label() for h in handles],
        loc="lower center",
        bbox_to_anchor=(0.5, -0.02),
        ncol=2,
        frameon=False,
        fontsize=9,
        handlelength=2.4,
        columnspacing=1.6,
    )
    fig.tight_layout(rect=(0, 0.16, 1, 0.94))
    path = OUT / "fig_roc_he_models.png"
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    pd.DataFrame(rows, columns=["run", "auc", "n_pos", "n_test"]).to_csv(
        OUT / "roc_auc_summary.csv", index=False
    )
    print("wrote", path, rows)


def fig_training_curves():
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    for run, label, color in RUNS:
        text = (ROOT / f"logs/train-{run}.log").read_text(encoding="utf-8", errors="ignore")
        rows = [
            (int(a), float(c))
            for a, _, c in re.findall(
                r"Epoch: (\d+), Loss: ([0-9.]+), AUC: ([0-9.]+)", text
            )
        ]
        if not rows:
            continue
        xs, ys = zip(*rows)
        ax.plot(xs, ys, marker="o", ms=3.5, lw=1.8, color=color, label=label)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation AUC")
    ax.set_title("Training progress (validation AUC)")
    ax.legend(frameon=False, fontsize=9)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    path = OUT / "fig_train_auc_curves.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("wrote", path)


def fig_degree_dist():
    g = load_pickle(ROOT / "data/graph/edges.he8995llama.pkl")
    edges = g["edges"]
    deg = Counter()
    for a, b, _ in edges:
        deg[int(a)] += 1
        deg[int(b)] += 1
    vals = np.array(list(deg.values()))
    # histogram on log-log
    fig, ax = plt.subplots(figsize=(6.8, 5.2))
    bins = np.logspace(np.log10(max(1, vals.min())), np.log10(vals.max()), 35)
    hist, edges_b = np.histogram(vals, bins=bins)
    centers = np.sqrt(edges_b[:-1] * edges_b[1:])
    mask = hist > 0
    ax.scatter(centers[mask], hist[mask], s=28, c="#1E4D52", alpha=0.85)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Node degree")
    ax.set_ylabel("Count")
    ax.set_title("Degree distribution · he8995llama concept graph")
    ax.grid(True, which="both", alpha=0.25)
    fig.tight_layout()
    path = OUT / "fig_degree_distribution.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("wrote", path, "nodes", len(deg), "maxdeg", vals.max())


def fig_concept_growth():
    works = pd.read_csv(ROOT / "data/table/high-entropy.works.csv")
    works["publication_date"] = pd.to_datetime(works["publication_date"], errors="coerce")
    works = works.dropna(subset=["publication_date"])
    works["year"] = works["publication_date"].dt.year.astype(int)
    from ast import literal_eval

    def parse(x):
        try:
            return set(c.lower() for c in literal_eval(x)) if pd.notna(x) else set()
        except Exception:
            return set()

    works["concepts"] = works["llama_concepts"].apply(parse)
    years = sorted(y for y in works["year"].unique() if 2000 <= y <= 2026)
    cum = set()
    n_concepts = []
    n_papers = []
    for y in years:
        for s in works.loc[works["year"] == y, "concepts"]:
            cum |= s
        n_concepts.append(len(cum))
        n_papers.append(int((works["year"] <= y).sum()))

    g = load_pickle(ROOT / "data/graph/edges.he8995llama.pkl")
    # ORIGIN_DAY based day index — approximate year from publication using works map harder;
    # instead count unique undirected edges using year from works via day? edges store days.
    # Use cumulative unique concept count vs year + paper count dual axis.
    fig, ax1 = plt.subplots(figsize=(7.4, 5.0))
    ax1.plot(years, n_concepts, "o-", color="#1E4D52", lw=2, label="Cumulative concepts")
    ax1.set_xlabel("Year")
    ax1.set_ylabel("Accumulated unique concepts", color="#1E4D52")
    ax2 = ax1.twinx()
    ax2.plot(years, n_papers, "s--", color="#8E3B32", lw=1.8, label="Cumulative papers")
    ax2.set_ylabel("Accumulated papers", color="#8E3B32")
    ax1.set_title("Evolution of HE concept coverage (3B tags)")
    ax1.yaxis.set_major_formatter(ScalarFormatter(useOffset=False))
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, frameon=False, loc="upper left")
    ax1.grid(alpha=0.25)
    fig.tight_layout()
    path = OUT / "fig_concept_growth.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("wrote", path)


def fig_umap_map():
    # Paper Fig.1 style: 2D projection of concept embeddings + top-degree labels
    embs = load_gz(ROOT / "data/model/he8995llama/word-embs.2026.pkl.gz")
    lookup = pd.read_csv(ROOT / "data/table/lookup/lookup.he8995llama.csv")
    g = load_pickle(ROOT / "data/graph/edges.he8995llama.pkl")
    deg = Counter()
    for a, b, _ in g["edges"]:
        deg[int(a)] += 1
        deg[int(b)] += 1

    ids = sorted(int(k) for k in embs.keys() if int(k) in deg)
    X = np.stack([np.asarray(embs[i], dtype=np.float32) for i in ids])
    # PCA -> t-SNE (UMAP unavailable offline)
    X50 = PCA(n_components=50, random_state=42).fit_transform(X)
    xy = TSNE(
        n_components=2,
        perplexity=30,
        learning_rate="auto",
        init="pca",
        random_state=42,
    ).fit_transform(X50)

    degrees = np.array([deg[i] for i in ids], dtype=float)
    fig, ax = plt.subplots(figsize=(8.2, 7.0))
    sc = ax.scatter(
        xy[:, 0],
        xy[:, 1],
        c=np.log1p(degrees),
        s=8 + 0.02 * degrees,
        cmap="viridis",
        alpha=0.75,
        linewidths=0,
    )
    cb = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("log(1 + degree)")

    # annotate highest-degree concepts in a coarse grid
    name = {int(r.id): str(r.concept) for _, r in lookup.iterrows()}
    gx = np.linspace(xy[:, 0].min(), xy[:, 0].max(), 5)
    gy = np.linspace(xy[:, 1].min(), xy[:, 1].max(), 5)
    labeled = set()
    for i in range(len(gx) - 1):
        for j in range(len(gy) - 1):
            mask = (
                (xy[:, 0] >= gx[i])
                & (xy[:, 0] < gx[i + 1])
                & (xy[:, 1] >= gy[j])
                & (xy[:, 1] < gy[j + 1])
            )
            idxs = np.where(mask)[0]
            if len(idxs) == 0:
                continue
            best = idxs[np.argmax(degrees[idxs])]
            cid = ids[best]
            if cid in labeled:
                continue
            labeled.add(cid)
            ax.text(
                xy[best, 0],
                xy[best, 1],
                name.get(cid, str(cid))[:28],
                fontsize=7,
                ha="center",
                va="bottom",
                color="#1B2421",
            )

    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(
        "Map of HE concepts (t-SNE of MatSciBERT 768d)\nhe8995llama · color ~ node degree"
    )
    fig.tight_layout()
    path = OUT / "fig_concept_map_tsne.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("wrote", path, "n", len(ids), "labels", len(labeled))


def fig_example_clique():
    """Fig.8-style: clique from one early + one later paper, dotted possible edges."""
    works = pd.read_csv(ROOT / "data/table/high-entropy.works.csv")
    works["publication_date"] = pd.to_datetime(works["publication_date"], errors="coerce")
    from ast import literal_eval

    def parse(x):
        try:
            return [c.lower() for c in literal_eval(x)] if pd.notna(x) else []
        except Exception:
            return []

    works["concepts"] = works["llama_concepts"].apply(parse)
    works = works.dropna(subset=["publication_date"])
    # pick two papers with overlap and enough concepts
    early = works[(works["publication_date"].dt.year <= 2019) & (works["concepts"].map(len) >= 4)]
    late = works[(works["publication_date"].dt.year >= 2022) & (works["concepts"].map(len) >= 4)]
    chosen = None
    for _, r1 in early.sample(min(80, len(early)), random_state=7).iterrows():
        s1 = set(r1.concepts)
        for _, r2 in late.sample(min(80, len(late)), random_state=11).iterrows():
            s2 = set(r2.concepts)
            inter = s1 & s2
            if len(inter) >= 1 and len(s1 | s2) <= 10 and len(s1 | s2) >= 5:
                chosen = (r1, r2, inter)
                break
        if chosen:
            break
    if not chosen:
        # fallback: force from top concepts
        r1 = early.iloc[0]
        r2 = late.iloc[0]
        chosen = (r1, r2, set(r1.concepts) & set(r2.concepts))

    r1, r2, inter = chosen
    nodes_early = list(dict.fromkeys(r1.concepts))[:6]
    nodes_late = list(dict.fromkeys(r2.concepts))[:6]
    G = nx.Graph()
    for n in nodes_early:
        G.add_node(n, year="early")
    for n in nodes_late:
        G.add_node(n, year="late")
    for a in nodes_early:
        for b in nodes_early:
            if a < b:
                G.add_edge(a, b, kind="early")
    for a in nodes_late:
        for b in nodes_late:
            if a < b:
                G.add_edge(a, b, kind="late")

    # possible cross edges not already present
    possible = []
    for a in nodes_early:
        for b in nodes_late:
            if a == b:
                continue
            if not G.has_edge(a, b):
                possible.append((a, b))

    pos = nx.spring_layout(G, seed=3, k=0.9)
    fig, ax = plt.subplots(figsize=(8.0, 6.2))
    early_nodes = [n for n, d in G.nodes(data=True) if d.get("year") == "early" and n not in nodes_late]
    late_nodes = [n for n, d in G.nodes(data=True) if d.get("year") == "late" and n not in nodes_early]
    both = [n for n in G.nodes if n in nodes_early and n in nodes_late]
    nx.draw_networkx_nodes(G, pos, nodelist=early_nodes, node_color="#4C78A8", node_size=700, ax=ax, label="≤2019 paper")
    nx.draw_networkx_nodes(G, pos, nodelist=late_nodes, node_color="#F58518", node_size=700, ax=ax, label="≥2022 paper")
    if both:
        nx.draw_networkx_nodes(G, pos, nodelist=both, node_color="#54A24B", node_size=850, ax=ax, label="overlap")
    nx.draw_networkx_edges(
        G,
        pos,
        edgelist=[(u, v) for u, v, d in G.edges(data=True) if d.get("kind") == "early"],
        edge_color="#4C78A8",
        width=1.6,
        ax=ax,
    )
    nx.draw_networkx_edges(
        G,
        pos,
        edgelist=[(u, v) for u, v, d in G.edges(data=True) if d.get("kind") == "late"],
        edge_color="#F58518",
        width=1.6,
        ax=ax,
    )
    # dotted possible
    for a, b in possible[:8]:
        if a in pos and b in pos:
            ax.plot(
                [pos[a][0], pos[b][0]],
                [pos[a][1], pos[b][1]],
                ls=":",
                color="#8899AA",
                lw=1.2,
                zorder=0,
            )
    labels = {n: (n if len(n) <= 22 else n[:20] + "…") for n in G.nodes}
    nx.draw_networkx_labels(G, pos, labels=labels, font_size=7, ax=ax)
    ax.set_axis_off()
    ax.set_title(
        "Example concept-graph clique (paper Fig.8 style)\n"
        f"solid = co-occurrence in one abstract; dotted = candidate future links\n"
        f"papers: {r1.id} ({r1.publication_date.date()}) / {r2.id} ({r2.publication_date.date()})"
    )
    ax.legend(frameon=False, loc="lower left", fontsize=8)
    fig.tight_layout()
    path = OUT / "fig_example_concept_graph.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("wrote", path)


def fig_top_concepts():
    lu = pd.read_csv(ROOT / "data/table/lookup/lookup.he8995llama.csv")
    top = lu.nlargest(20, "count")
    fig, ax = plt.subplots(figsize=(8.0, 6.0))
    ax.barh(top["concept"][::-1], top["count"][::-1], color="#1E4D52")
    ax.set_xlabel("Document frequency")
    ax.set_title("Top-20 concepts in he8995llama graph")
    fig.tight_layout()
    path = OUT / "fig_top20_concepts.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("wrote", path)


def fig_auc_bars():
    # from logs best AUC for quick comparison bar (also recompute if roc csv exists)
    vals = []
    for run, label, color in RUNS:
        text = (ROOT / f"logs/train-{run}.log").read_text(encoding="utf-8", errors="ignore")
        rows = [float(c) for _, _, c in re.findall(r"Epoch: (\d+), Loss: ([0-9.]+), AUC: ([0-9.]+)", text)]
        vals.append((label, max(rows), color))
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    labels, aucs, colors = zip(*vals)
    bars = ax.bar(range(len(labels)), aucs, color=colors, width=0.65)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylim(0.55, 0.80)
    ax.set_ylabel("Best validation AUC")
    ax.set_title("HE link-prediction models (same MLP, different concept graphs)")
    for b, a in zip(bars, aucs):
        ax.text(b.get_x() + b.get_width() / 2, a + 0.005, f"{a:.3f}", ha="center", fontsize=10)
    ax.axhline(0.5, color="#8899AA", ls="--", lw=1)
    fig.tight_layout()
    path = OUT / "fig_auc_bars.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("wrote", path)


def main():
    print("device", DEVICE)
    fig_auc_bars()
    fig_training_curves()
    fig_degree_dist()
    fig_concept_growth()
    fig_top_concepts()
    fig_example_clique()
    fig_roc()  # heavier
    fig_umap_map()  # heaviest
    print("ALL FIGURES ->", OUT)


if __name__ == "__main__":
    main()
