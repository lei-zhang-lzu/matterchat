"""heplain link-prediction ROC in the layout of Marwitz et al. Fig. 3.

Panel a is every test pair. Panels b and c keep pairs whose shortest-path
distance in the graph through 2023-12-31 is 2 or 3. The marker is the
threshold 0.5 operating point. Scores come from the saved epoch-70 checkpoint
and the 2023 concept embeddings used at training time.
"""
from __future__ import annotations

import gzip
import pickle
import sys
from datetime import date
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.lines import Line2D
from sklearn.metrics import roc_auc_score, roc_curve
from torch import nn

SKILL_SCRIPTS = Path(r"C:\Users\lzu\.agents\skills\nature-figure\scripts")
sys.path.insert(0, str(SKILL_SCRIPTS))
from audit_panel_alignment import require_matplotlib_panel_alignment  # noqa: E402

ROOT = Path(r"F:\cursor_project\cursor_project\materials_concepts")
OUT = Path(r"F:\cursor_project\cursor_project\Matterchat\output\figures\paper_style")
ORIGIN = date(1970, 1, 1)
CUTOFF = (date(2023, 12, 31) - ORIGIN).days
LAYERS = [1536, 1024, 819, 10, 1]
INK = "#1F4E79"
MARK = "#C47B2B"
RAND = "#8A93A0"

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
        "axes.spines.top": True,
        "axes.spines.right": True,
    }
)


class BaselineNetwork(nn.Module):
    def __init__(self, layer_dims, dropout):
        super().__init__()
        layers = []
        for in_, out_ in zip(layer_dims[:-1], layer_dims[1:]):
            layers += [nn.Linear(in_, out_), nn.BatchNorm1d(out_), nn.ReLU(), nn.Dropout(dropout)]
        layers.pop()
        layers.pop()
        layers.append(nn.Sigmoid())
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def as_np(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=np.float32)


def load_scores():
    with (ROOT / "data/model/heplain/data.pkl").open("rb") as handle:
        data = pickle.load(handle)
    with gzip.open(ROOT / "data/model/heplain/word-embs.2023.pkl.gz", "rb") as handle:
        embs = pickle.load(handle)
    pairs = np.asarray(data["X_test"])
    y = np.asarray(data["y_test"], dtype=np.float32)
    rows = []
    for a, b in pairs:
        rows.append(np.concatenate([as_np(embs[int(a)]), as_np(embs[int(b)])]))
    x = np.stack(rows)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = BaselineNetwork(LAYERS, 0.1).to(device)
    state = torch.load(ROOT / "data/model/heplain/model.pt", map_location=device, weights_only=False)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    model.load_state_dict(state)
    model.eval()
    preds = []
    with torch.no_grad():
        for start in range(0, len(x), 2048):
            batch = torch.tensor(x[start : start + 2048], device=device)
            preds.append(model(batch).detach().cpu().numpy().ravel())
    return pairs.astype(int), y, np.concatenate(preds)


def previous_distance(pairs):
    with (ROOT / "data/graph/edges.heplain.pkl").open("rb") as handle:
        edges = np.asarray(pickle.load(handle)["edges"])
    keep = edges[:, 2] <= CUTOFF
    ends = edges[keep, :2].astype(np.int64)
    size = int(ends.max()) + 1
    adj = [set() for _ in range(size)]
    for a, b in ends:
        if a == b:
            continue
        adj[a].add(int(b))
        adj[b].add(int(a))

    def distance(u, v):
        if v in adj[u]:
            return 1
        left, right = (u, v) if len(adj[u]) <= len(adj[v]) else (v, u)
        if adj[left] & adj[right]:
            return 2
        target = adj[right]
        for node in adj[left]:
            if target & adj[node]:
                return 3
        return 4

    return np.fromiter((distance(int(a), int(b)) for a, b in pairs), dtype=np.int16, count=len(pairs))


def operating_point(y, score):
    pred = score >= 0.5
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fpr = fp / (fp + tn) if (fp + tn) else np.nan
    tpr = tp / (tp + fn) if (tp + fn) else np.nan
    return fpr, tpr, tp, fp, fn, tn


def draw_roc(ax, y, score, inset=False):
    fpr, tpr, _ = roc_curve(y, score)
    auc = roc_auc_score(y, score)
    ax.plot([0, 1], [0, 1], ls=(0, (2, 1.5)), color=RAND, lw=0.7, zorder=1)
    ax.plot(fpr, tpr, color=INK, lw=1.15, zorder=2)
    px, py, tp, fp, fn, tn = operating_point(y, score)
    ax.scatter([px], [py], s=18, facecolor="white", edgecolor=MARK, linewidth=0.9, zorder=3)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    child = None
    if inset:
        # Below both the ROC and the diagonal, so neither stroke crosses the inset.
        # Paths are cut to the inset window. A line drawn to (1, 1) is stored past
        # the small axes and crosses the neighbouring panel label.
        child = ax.inset_axes([0.57, 0.08, 0.39, 0.34])
        child.set_facecolor("white")
        child.plot([0, 0.05], [0, 0.05], ls=(0, (2, 1.5)), color=RAND, lw=0.6, zorder=2, clip_on=True)
        inside = fpr <= 0.05
        inset_x = np.append(fpr[inside], 0.05)
        inset_y = np.append(tpr[inside], tpr[inside][-1])
        child.plot(inset_x, inset_y, color=INK, lw=1.0, zorder=3, clip_on=True)
        child.set_xlim(0, 0.05)
        child.set_ylim(0, 0.45)
        child.set_xticks([0.025])
        child.set_xticklabels(["0.025"])
        child.set_yticks([0.4])
        child.tick_params(labelsize=7, length=2, pad=1)
        for spine in child.spines.values():
            spine.set_linewidth(0.4)
        child.set_zorder(5)
    return auc, (px, py, tp, fp, fn, tn), fpr, tpr, child


def main():
    pairs, y, score = load_scores()
    dist = previous_distance(pairs)
    table = pd.DataFrame(
        {
            "node_a": pairs[:, 0],
            "node_b": pairs[:, 1],
            "label": y.astype(int),
            "score": score,
            "d_prev": dist,
        }
    )
    table.to_csv(OUT / "heplain_roc_scores.csv", index=False)
    print("auc", roc_auc_score(y, score), "pos", int(y.sum()), "n", len(y))
    print("threshold", operating_point(y, score))
    print(table.groupby(["d_prev", "label"]).size())

    panels = [("a", "All test pairs", np.ones(len(y), dtype=bool), True)]
    for letter, distance in (("b", 2), ("c", 3)):
        mask = dist == distance
        if int(y[mask].sum()) >= 1 and int(mask.sum()) >= 2:
            panels.append((letter, f"d_prev = {distance}", mask, False))

    width = 183 / 25.4
    height = 92 / 25.4 if len(panels) > 1 else 88 / 25.4
    fig, axes = plt.subplots(1, len(panels), figsize=(width, height), squeeze=False)
    insets = []
    summaries = []
    for ax, (letter, title, mask, use_inset) in zip(axes[0], panels):
        auc, point, fpr, tpr, child = draw_roc(ax, y[mask], score[mask], inset=use_inset)
        recovered = point[2]
        positives = int(y[mask].sum())
        ax.set_title(
            f"{title}\n{positives} positives / {int(mask.sum()):,} pairs\n{recovered} of {positives} at threshold 0.5",
            pad=2,
        )
        ax.text(-0.22, 1.14, letter, transform=ax.transAxes, fontsize=8, fontweight="bold", ha="left", va="bottom")
        if child is not None:
            insets.append(child)
        summaries.append((letter, auc, point, int(mask.sum()), int(y[mask].sum())))
        pd.DataFrame({"fpr": fpr, "tpr": tpr}).to_csv(OUT / f"heplain_roc_curve_{letter}.csv", index=False)
    fig.legend(
        handles=[
            Line2D([0], [0], color=INK, lw=1.15, label="heplain"),
            Line2D([0], [0], color=RAND, lw=0.7, ls=(0, (2, 1.5)), label="Random"),
            Line2D(
                [0],
                [0],
                marker="o",
                color="none",
                markerfacecolor="white",
                markeredgecolor=MARK,
                markeredgewidth=0.9,
                markersize=4.5,
                label="Threshold 0.5",
            ),
        ],
        loc="lower center",
        bbox_to_anchor=(0.53, 0.0),
        ncol=3,
        fontsize=8,
        handlelength=1.8,
        columnspacing=1.2,
        frameon=False,
    )
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.16, top=0.76, wspace=0.50)
    stem = OUT / "fig_heplain_roc"
    require_matplotlib_panel_alignment(
        fig,
        json_out=str(stem.with_suffix(".alignment.json")),
        overlay_svg=str(stem.with_suffix(".alignment.svg")),
        exclude_axes=insets,
        tolerance_pt=1.5,
        gutter_tolerance_pt=1.5,
        strict=True,
    )
    fig.savefig(stem.with_suffix(".pdf"))
    fig.savefig(stem.with_suffix(".svg"))
    fig.savefig(stem.with_suffix(".png"), dpi=300)
    plt.close(fig)
    print("wrote", stem)
    for row in summaries:
        print(row)


if __name__ == "__main__":
    main()
