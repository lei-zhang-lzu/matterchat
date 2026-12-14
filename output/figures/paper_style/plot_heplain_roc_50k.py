"""ROC for a new 50,000-pair heplain test draw.

The saved data.pkl test split stays at 5,000 pairs. This script samples
50,000 pairs with the same rule (unconnected through 2023-12-31, positive if
linked by 2026-12-31), scores the saved checkpoint, and does not write
data.pkl or model.pt.
"""
from __future__ import annotations

import gzip
import os
import pickle
import random
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score, roc_curve
from torch import nn

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

SKILL_SCRIPTS = Path(r"C:\Users\lzu\.agents\skills\nature-figure\scripts")
sys.path.insert(0, str(SKILL_SCRIPTS))
from audit_panel_alignment import require_matplotlib_panel_alignment  # noqa: E402

ROOT = Path(r"F:\cursor_project\cursor_project\materials_concepts")
sys.path.insert(0, str(ROOT / "materials_concepts" / "model"))
from create_data import DataGenerator  # noqa: E402

OUT = Path(r"F:\cursor_project\cursor_project\Matterchat\output\figures\paper_style")
MODEL = ROOT / "data" / "model" / "heplain"
PAIRS = MODEL / "test50k.pkl"
LAYERS = [1536, 1024, 819, 10, 1]
N_TEST = 50_000
SEED = 42
DEVICE = torch.device("cpu")
INK = "#1F4E79"

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 7,
        "axes.labelsize": 7,
        "axes.titlesize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "axes.linewidth": 0.6,
        "legend.frameon": False,
        "axes.unicode_minus": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


class BaselineNetwork(nn.Module):
    def __init__(self, layer_dims, dropout=0.1):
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


def load_pairs():
    if PAIRS.exists():
        with PAIRS.open("rb") as handle:
            stored = pickle.load(handle)
        if stored.get("n") == N_TEST and stored.get("seed") == SEED:
            return stored["X"], np.asarray(stored["y"], dtype=np.float32)
    random.seed(SEED)
    np.random.seed(SEED)
    generator = DataGenerator(
        str(ROOT / "data" / "graph" / "edges.heplain.pkl"),
        training_data=False,
        year_start=2023,
        year_delta=3,
        verbose=True,
    )
    X, y = generator.generate(edges_used=N_TEST, train_val_split=None, min_links=1)
    payload = {
        "n": N_TEST,
        "seed": SEED,
        "year_test": 2023,
        "year_delta": 3,
        "X": X,
        "y": np.asarray(y),
    }
    with PAIRS.open("wb") as handle:
        pickle.dump(payload, handle)
    return X, np.asarray(y, dtype=np.float32)


@torch.no_grad()
def score_pairs(pairs, y):
    with gzip.open(MODEL / "word-embs.2023.pkl.gz", "rb") as handle:
        embs = pickle.load(handle)
    features = np.stack(
        [np.concatenate([as_np(embs[int(a)]), as_np(embs[int(b)])]) for a, b in pairs]
    ).astype(np.float32)
    model = BaselineNetwork(LAYERS).to(DEVICE)
    state = torch.load(MODEL / "model.pt", map_location=DEVICE, weights_only=False)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    model.load_state_dict(state)
    model.eval()
    chunks = []
    for start in range(0, len(features), 2048):
        batch = torch.tensor(features[start : start + 2048], device=DEVICE)
        chunks.append(model(batch).detach().cpu().numpy().ravel())
    return y, np.concatenate(chunks)


def main():
    pairs, labels = load_pairs()
    y, score = score_pairs(pairs, labels)
    fpr, tpr, _ = roc_curve(y, score)
    auc = float(roc_auc_score(y, score))
    n_pos = int(y.sum())
    pd.DataFrame({"fpr": fpr, "tpr": tpr}).to_csv(OUT / "heplain_roc_curve_50k.csv", index=False)
    pd.DataFrame([{"n": len(y), "n_pos": n_pos, "auc": auc, "seed": SEED}]).to_csv(
        OUT / "heplain_roc_50k_summary.csv", index=False
    )
    print("n", len(y), "pos", n_pos, "auc", auc)

    fig, (full, zoom) = plt.subplots(1, 2, figsize=(7.20, 3.45))
    label = f"heplain MLP   AUC = {auc:.3f}"
    (line,) = full.plot(fpr, tpr, color=INK, lw=1.2, label=label)
    zoom.plot(fpr, tpr, color=INK, lw=1.2)
    full.plot([0, 1], [0, 1], ls=(0, (3, 2)), color="#8A93A0", lw=0.8, label="Random")
    zoom.plot([0, 0.25], [0, 0.25], ls=(0, (3, 2)), color="#8A93A0", lw=0.8)

    full.set_xlim(0, 1)
    full.set_ylim(0, 1)
    full.set_xlabel("False positive rate")
    full.set_ylabel("True positive rate")
    full.set_title("Full ROC", loc="left", fontweight="bold")
    full.grid(color="#D5D5D5", linewidth=0.4)
    full.set_axisbelow(True)

    zoom.set_xlim(0, 0.25)
    tpr_at = float(tpr[fpr <= 0.25][-1]) if np.any(fpr <= 0.25) else 0.7
    zoom.set_ylim(0, max(0.70, min(1.0, tpr_at + 0.08)))
    zoom.set_xlabel("False positive rate")
    zoom.set_ylabel("True positive rate")
    zoom.set_title("Low-FPR zoom", loc="left", fontweight="bold")
    zoom.set_xticks([0.00, 0.05, 0.10, 0.15, 0.20, 0.25])
    zoom.grid(color="#D5D5D5", linewidth=0.4)
    zoom.set_axisbelow(True)

    fig.suptitle(
        f"heplain test ROC  ·  {N_TEST:,} pairs, {n_pos} positives  ·  unconnected through 2023, linked by 2026",
        fontsize=8,
        y=0.98,
    )
    fig.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 0.02),
        ncol=2,
        frameon=False,
        fontsize=7,
        handlelength=2.2,
    )
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.22, top=0.84, wspace=0.32)
    stem = OUT / "fig_heplain_roc_50k"
    require_matplotlib_panel_alignment(
        fig,
        json_out=str(stem.with_suffix(".alignment.json")),
        overlay_svg=str(stem.with_suffix(".alignment.svg")),
        strict=True,
    )
    fig.savefig(stem.with_suffix(".pdf"))
    fig.savefig(stem.with_suffix(".svg"))
    fig.savefig(stem.with_suffix(".png"), dpi=600)
    plt.close(fig)
    print("wrote", stem)


if __name__ == "__main__":
    main()
