"""Redraw the four-run test ROC.

Each run stores year_test=2023 and year_delta=3. A test pair is unconnected
through 2023-12-31; the label is whether the concepts are linked by 2026-12-31.
The four test sets are separate. Scores are the saved checkpoints on
word-embs.2023.pkl.gz.
"""
from __future__ import annotations

import gzip
import os
import pickle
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
OUT = Path(r"F:\cursor_project\cursor_project\Matterchat\output\figures\paper_style")
LAYERS = [1536, 1024, 819, 10, 1]
DEVICE = torch.device("cpu")

RUNS = [
    ("he6868", "he6868 (RAKE)", "#4C78A8", 0.6750432160804021),
    ("he8995", "he8995 (RAKE raw)", "#F58518", 0.6850794500925049),
    ("he8995c", "he8995c (RAKE clean)", "#E45756", 0.6959539638496676),
    ("he8995llama", "he8995llama (3B QLoRA)", "#54A24B", 0.7281961038560094),
]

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


def load_pickle(path: Path):
    with open(path, "rb") as handle:
        return pickle.load(handle)


def load_gz(path: Path):
    with gzip.open(path, "rb") as handle:
        return pickle.load(handle)


@torch.no_grad()
def predict_run(run: str):
    folder = ROOT / "data" / "model" / run
    data = load_pickle(folder / "data.pkl")
    if data.get("year_test") != 2023 or data.get("year_delta") != 3 or data.get("year_train") != 2020:
        raise SystemExit(f"{run} year fields are {data.get('year_train'), data.get('year_test'), data.get('year_delta')}")
    embs = load_gz(folder / "word-embs.2023.pkl.gz")
    pairs = data["X_test"]
    y = np.asarray(data["y_test"], dtype=np.float32)
    features = np.stack([np.concatenate([as_np(embs[int(a)]), as_np(embs[int(b)])]) for a, b in pairs]).astype(np.float32)
    model = BaselineNetwork(LAYERS).to(DEVICE)
    state = torch.load(folder / "model.pt", map_location=DEVICE, weights_only=False)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    model.load_state_dict(state)
    model.eval()
    scores = []
    for start in range(0, len(features), 2048):
        batch = torch.tensor(features[start : start + 2048], device=DEVICE)
        scores.append(model(batch).detach().cpu().numpy().ravel())
    return y, np.concatenate(scores)


def main():
    fig, (full, zoom) = plt.subplots(1, 2, figsize=(7.20, 3.55))
    summary = []
    handles = []
    for run, label, color, expected in RUNS:
        y, score = predict_run(run)
        fpr, tpr, _ = roc_curve(y, score)
        auc = float(roc_auc_score(y, score))
        if abs(auc - expected) > 1e-6:
            raise SystemExit(f"{run} AUC {auc} does not match the saved summary {expected}")
        summary.append((run, auc, int(y.sum()), len(y)))
        (line,) = full.plot(fpr, tpr, color=color, lw=1.2, label=f"{label}   AUC = {auc:.3f}")
        zoom.plot(fpr, tpr, color=color, lw=1.2)
        handles.append(line)
        pd.DataFrame({"fpr": fpr, "tpr": tpr}).to_csv(OUT / f"roc_curve_{run}.csv", index=False)
    (random_line,) = full.plot([0, 1], [0, 1], ls=(0, (3, 2)), color="#8A93A0", lw=0.8, label="Random")
    zoom.plot([0, 0.25], [0, 0.25], ls=(0, (3, 2)), color="#8A93A0", lw=0.8)
    # This Matplotlib fills the legend down each column.
    ordered = [handles[0], handles[1], handles[2], handles[3], random_line]

    full.set_xlim(0, 1)
    full.set_ylim(0, 1)
    full.set_xlabel("False positive rate")
    full.set_ylabel("True positive rate")
    full.set_title("Full ROC", loc="left", fontweight="bold")
    full.grid(color="#D5D5D5", linewidth=0.4)
    full.set_axisbelow(True)

    zoom.set_xlim(0, 0.25)
    zoom.set_ylim(0, 0.70)
    zoom.set_xlabel("False positive rate")
    zoom.set_ylabel("True positive rate")
    zoom.set_title("Low-FPR zoom", loc="left", fontweight="bold")
    zoom.set_xticks([0.00, 0.05, 0.10, 0.15, 0.20, 0.25])
    zoom.grid(color="#D5D5D5", linewidth=0.4)
    zoom.set_axisbelow(True)

    fig.suptitle(
        "Link prediction ROC  ·  unconnected through 2023, linked by 2026",
        fontsize=8,
        y=0.98,
    )
    fig.legend(
        ordered,
        [handle.get_label() for handle in ordered],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.01),
        ncol=2,
        frameon=False,
        fontsize=7,
        handlelength=2.2,
        columnspacing=1.4,
    )
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.28, top=0.84, wspace=0.32)
    stem = OUT / "fig_roc_he_models"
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
    pd.DataFrame(summary, columns=["run", "auc", "n_pos", "n_test"]).to_csv(OUT / "roc_auc_summary.csv", index=False)
    print("wrote", stem)
    for row in summary:
        print(row)


if __name__ == "__main__":
    main()
