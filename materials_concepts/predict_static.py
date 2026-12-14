"""Run the published Marwitz static ONNX predictors on named concepts.

Uses the browser-demo weights (baseline MLP and GraphSAGE decoder), not the
full figshare training stack. A suggestion is a concept that does not already
share an abstract edge with the query.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "static" / "data"
OUT = ROOT / "outputs"

SEEDS = (
    "high melting point",
    "low thermal conductivity",
    "ultralow thermal conductivity",
    "multiphase ceramic",
    "dual phase",
    "high entropy oxide",
    "hafnium dioxide",
    "pyrochlore structure",
    "fluorite structure",
    "thermal barrier coating",
)
TOP_K = 12
BATCH = 20000


def load_index():
    concept_to_id = json.loads((DATA / "concept_to_id.json").read_text(encoding="utf-8"))
    id_to_concept = {int(i): name for name, i in concept_to_id.items()}
    features = np.fromfile(DATA / "features.bin", dtype=np.float32).reshape(-1, 10)
    indptr = np.fromfile(DATA / "adjacency" / "indptr.bin", dtype=np.int32)
    indices = np.concatenate(
        [
            np.fromfile(DATA / "adjacency" / f"indices_{i}.bin", dtype=np.int32)
            for i in range(3)
        ]
    )
    n = features.shape[0]
    if indptr.shape[0] != n + 1:
        raise RuntimeError(f"indptr {indptr.shape[0]} does not match {n} nodes")
    if indices.shape[0] != int(indptr[-1]):
        raise RuntimeError(f"indices {indices.shape[0]} != indptr end {int(indptr[-1])}")
    return concept_to_id, id_to_concept, features, indptr, indices


def unconnected(src: int, indptr: np.ndarray, indices: np.ndarray, n: int) -> np.ndarray:
    nbr = indices[int(indptr[src]) : int(indptr[src + 1])]
    mask = np.ones(n, dtype=bool)
    mask[src] = False
    mask[nbr] = False
    return np.flatnonzero(mask).astype(np.int32)


def session(path: Path) -> tuple[ort.InferenceSession, str, str]:
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return sess, sess.get_inputs()[0].name, sess.get_outputs()[0].name


def score_batches(sess, in_name, out_name, rows: np.ndarray) -> np.ndarray:
    scores = np.empty(rows.shape[0], dtype=np.float32)
    for start in range(0, rows.shape[0], BATCH):
        chunk = rows[start : start + BATCH]
        out = sess.run([out_name], {in_name: chunk})[0]
        scores[start : start + chunk.shape[0]] = np.asarray(out).reshape(-1)
    return scores


def top_from_scores(candidates, scores, id_to_concept, k: int):
    pick = np.argpartition(scores, -k)[-k:]
    pick = pick[np.argsort(scores[pick])[::-1]]
    return [
        {"concept": id_to_concept[int(candidates[i])], "score": float(scores[i])}
        for i in pick
    ]


def predict_baseline(sess, in_name, out_name, src, candidates, features):
    src_feat = features[src]
    rows = np.empty((candidates.shape[0], 20), dtype=np.float32)
    rows[:, :10] = src_feat
    rows[:, 10:] = features[candidates]
    return score_batches(sess, in_name, out_name, rows)


def predict_gnn(sess, in_name, out_name, src, candidates, embeddings):
    z_u = embeddings[src]
    z_v = embeddings[candidates]
    rows = np.empty((candidates.shape[0], 512), dtype=np.float32)
    rows[:, 0:128] = z_u
    rows[:, 128:256] = z_v
    rows[:, 256:384] = np.abs(z_u - z_v)
    rows[:, 384:512] = z_u * z_v
    return score_batches(sess, in_name, out_name, rows)


def load_gnn_embeddings(n: int) -> np.ndarray:
    parts = [np.fromfile(DATA / "gnn" / f"gnn_embeddings_{i}.bin", dtype=np.float32) for i in range(3)]
    emb = np.concatenate(parts)
    if emb.size != n * 128:
        raise RuntimeError(f"gnn embeddings {emb.size} != {n * 128}")
    return emb.reshape(n, 128)


def main() -> None:
    concept_to_id, id_to_concept, features, indptr, indices = load_index()
    n = features.shape[0]
    base_sess, base_in, base_out = session(DATA / "baseline.onnx")
    gnn_sess, gnn_in, gnn_out = session(DATA / "gnn" / "decoder.onnx")
    embeddings = load_gnn_embeddings(n)
    OUT.mkdir(parents=True, exist_ok=True)

    lines = [
        "# Marwitz concept predictions",
        "",
        "Static demo models. Scores are the ONNX outputs for concept pairs that do not already co-occur.",
        "GraphSAGE is the stronger of the two released browser models. The MatSciBERT mixture is not in this demo bundle.",
        "",
    ]
    for seed in SEEDS:
        if seed not in concept_to_id:
            lines.append(f"## {seed}")
            lines.append("")
            lines.append("missing from the concept graph")
            lines.append("")
            continue
        src = int(concept_to_id[seed])
        candidates = unconnected(src, indptr, indices, n)
        print(f"{seed}: {candidates.size} unconnected", flush=True)
        base_scores = predict_baseline(base_sess, base_in, base_out, src, candidates, features)
        gnn_scores = predict_gnn(gnn_sess, gnn_in, gnn_out, src, candidates, embeddings)
        lines.append(f"## {seed}")
        lines.append("")
        lines.append(f"unconnected candidates: {candidates.size}")
        lines.append("")
        lines.append("### GraphSAGE")
        lines.append("")
        for row in top_from_scores(candidates, gnn_scores, id_to_concept, TOP_K):
            lines.append(f"- {row['concept']}: {row['score']:.4f}")
        lines.append("")
        lines.append("### baseline MLP")
        lines.append("")
        for row in top_from_scores(candidates, base_scores, id_to_concept, TOP_K):
            lines.append(f"- {row['concept']}: {row['score']:.4f}")
        lines.append("")

    report = OUT / "predictions.md"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {report}", flush=True)


if __name__ == "__main__":
    main()
