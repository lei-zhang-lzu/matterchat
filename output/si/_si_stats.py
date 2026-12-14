"""Numbers for the high-entropy concept-graph supplementary information.

Reads finished artifacts only. Does not touch the running plain-library inference.
"""
from __future__ import annotations

import json
import pickle
from ast import literal_eval
from collections import Counter
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"F:\cursor_project\cursor_project\materials_concepts")
OUT = Path(r"F:\cursor_project\cursor_project\Matterchat\output\si")
OUT.mkdir(parents=True, exist_ok=True)
ORIGIN = date(1970, 1, 1)


def load_pickle(path: Path):
    with path.open("rb") as f:
        return pickle.load(f)


def load_gz(path: Path):
    import gzip

    with gzip.open(path, "rb") as f:
        return pickle.load(f)


def parse_list(value):
    if not isinstance(value, str) or not value.strip():
        return []
    try:
        parsed = literal_eval(value)
    except (SyntaxError, ValueError):
        return []
    return list(parsed) if isinstance(parsed, (list, tuple)) else []


def degree_and_years(edge_path: Path):
    graph = load_pickle(edge_path)
    edges = np.asarray(graph["edges"])
    deg = Counter()
    years = []
    for row in edges:
        a, b, day = int(row[0]), int(row[1]), int(row[2])
        deg[a] += 1
        deg[b] += 1
        years.append(datetime.fromordinal(ORIGIN.toordinal() + day).year)
    return edges, deg, np.asarray(years)


def centralization(edges, years, cutoff):
    mask = years <= cutoff
    sub = edges[mask]
    if len(sub) == 0:
        return None
    deg = Counter()
    for row in sub:
        deg[int(row[0])] += 1
        deg[int(row[1])] += 1
    ordered = np.array(sorted(deg.values(), reverse=True), dtype=float)
    total = ordered.sum()
    nodes = np.arange(1, len(ordered) + 1) / len(ordered)
    stubs = np.cumsum(ordered) / total
    # store a decimated curve
    idx = np.linspace(0, len(ordered) - 1, 200).astype(int)
    return {
        "year": cutoff,
        "n_nodes": int(len(ordered)),
        "n_edges": int(len(sub)),
        "x": nodes[idx].round(4).tolist(),
        "y": stubs[idx].round(4).tolist(),
    }


def top_table(lookup_path: Path, deg: Counter, n=25):
    lookup = pd.read_csv(lookup_path)
    lookup["degree"] = lookup["id"].map(lambda i: int(deg.get(int(i), 0)))
    in_graph = lookup[lookup["in_graph"] == True].copy()  # noqa: E712
    top = in_graph.sort_values(["count", "degree"], ascending=False).head(n)
    rows = [
        {
            "concept": str(r.concept),
            "occurrence": int(r.count),
            "degree": int(r.degree),
        }
        for r in top.itertuples(index=False)
    ]
    return rows, {
        "n_lookup": int(len(lookup)),
        "n_in_graph": int(in_graph["in_graph"].sum()) if "in_graph" in lookup else int(len(in_graph)),
        "degree_min": int(min(deg.values())),
        "degree_max": int(max(deg.values())),
        "degree_mode": int(Counter(deg.values()).most_common(1)[0][0]),
        "degree_mode_count": int(Counter(deg.values()).most_common(1)[0][1]),
        "max_concept": str(in_graph.loc[in_graph["degree"].idxmax(), "concept"]),
        "min_concept": str(in_graph.loc[in_graph["degree"].idxmin(), "concept"]),
    }


def neighbors(emb_path, lookup_path, queries, k=5):
    embs = load_gz(emb_path)
    lookup = pd.read_csv(lookup_path)
    name = {int(r.id): str(r.concept) for r in lookup.itertuples(index=False)}
    ids = [i for i in name if i in embs or str(i) in embs]

    def vec(i):
        value = embs[i] if i in embs else embs[str(i)]
        return np.asarray(value, dtype=np.float32)

    matrix = np.stack([vec(i) for i in ids])
    id_index = {i: n for n, i in enumerate(ids)}
    by_name = {name[i]: i for i in ids}
    out = []
    for query in queries:
        if query not in by_name:
            out.append({"concept": query, "found": False})
            continue
        i = by_name[query]
        diff = matrix - matrix[id_index[i]]
        dist = np.sqrt((diff * diff).sum(axis=1))
        order = np.argsort(dist)
        rows = []
        for j in order:
            if ids[j] == i:
                continue
            rows.append({"neighbor": name[ids[j]], "distance": round(float(dist[j]), 3)})
            if len(rows) == k:
                break
        out.append({"concept": query, "found": True, "neighbors": rows})
    return out


def label_counts(path: Path):
    if not path.exists():
        return None
    data = load_pickle(path)
    result = {}
    for key in ("year_train", "year_test", "year_delta"):
        if key in data:
            result[key] = int(data[key])
    for split in ("y_train", "y_val", "y_test"):
        if split in data:
            y = np.asarray(data[split])
            result[split] = {
                "n": int(len(y)),
                "n_pos": int(np.sum(y == 1)),
                "n_neg": int(np.sum(y == 0)),
            }
    return result


def containment(works_path, lookup_path):
    works = pd.read_csv(works_path, usecols=["abstract", "llama_concepts"])
    lookup = pd.read_csv(lookup_path)
    vocab = set(lookup.loc[lookup["in_graph"] == True, "concept"].str.lower())  # noqa: E712
    hit = miss = papers_all_miss = 0
    for abstract, concepts in zip(works["abstract"], works["llama_concepts"]):
        text = str(abstract).lower() if pd.notna(abstract) else ""
        tags = [c.lower() for c in parse_list(concepts) if c.lower() in vocab]
        if not tags:
            continue
        local_hit = 0
        for tag in tags:
            if tag in text:
                hit += 1
                local_hit += 1
            else:
                miss += 1
        if local_hit == 0:
            papers_all_miss += 1
    total = hit + miss
    return {
        "hit": hit,
        "miss": miss,
        "rate": round(hit / total, 3) if total else None,
        "papers_all_miss": papers_all_miss,
    }


def examples(works_path, n=3):
    works = pd.read_csv(works_path)
    works["publication_date"] = pd.to_datetime(works["publication_date"], errors="coerce")
    rows = []
    for _, row in works.iterrows():
        title = str(row.display_name)
        low = title.lower()
        if "high-entropy" not in low and "high entropy" not in low:
            continue
        if not any(w in low for w in ("ceramic", "aerogel", "oxide", "carbide")):
            continue
        abstract = str(row.abstract) if pd.notna(row.abstract) else ""
        concepts = parse_list(row.llama_concepts)
        if not (500 <= len(abstract) <= 1800 and 8 <= len(concepts) <= 16):
            continue
        rows.append(
            {
                "id": str(row.id),
                "year": int(row.publication_date.year) if pd.notna(row.publication_date) else None,
                "title": title,
                "abstract": abstract,
                "concepts": concepts,
            }
        )
        if len(rows) >= n:
            break
    return rows


def main():
    edges, deg, years = degree_and_years(ROOT / "data/graph/edges.he8995clean.pkl")
    top, degree_summary = top_table(ROOT / "data/table/lookup/lookup.he8995clean.csv", deg)
    curves = [centralization(edges, years, y) for y in (2016, 2018, 2020, 2023, 2025)]
    curves = [c for c in curves if c and c["n_nodes"] >= 30]

    snap = pd.read_csv(
        ROOT / "data/table/high-entropy.works.he8995clean.csv",
        usecols=["id", "doi", "publication_date"],
    )
    snap["year"] = pd.to_datetime(snap["publication_date"], errors="coerce").dt.year
    year = snap["year"]
    train_csv = pd.read_csv(ROOT / "data/llama_he/train_official_xxl.csv")

    llama_edges, llama_deg, _ = degree_and_years(ROOT / "data/graph/edges.he8995llama.pkl")
    stats = {
        "snapshot_n": int(len(snap)),
        "year_le_2020": int((year <= 2020).sum()),
        "year_2021_2023": int(((year >= 2021) & (year <= 2023)).sum()),
        "year_ge_2024": int((year >= 2024).sum()),
        "doi_nonempty": int(snap["doi"].fillna("").astype(str).str.len().gt(0).sum()),
        "id_W": int(snap["id"].astype(str).str.startswith("W").sum()),
        "id_WOS": int(snap["id"].astype(str).str.upper().str.startswith("WOS").sum()),
        "train_xxl_rows": int(len(train_csv)),
        "clean_graph": {
            "n_nodes_with_edges": int(len(deg)),
            "n_edges": int(len(edges)),
            **degree_summary,
        },
        "llama_graph": {
            "n_nodes_with_edges": int(len(llama_deg)),
            "n_edges": int(len(llama_edges)),
            "degree_max": int(max(llama_deg.values())),
        },
        "top25_clean": top,
        "centralization": curves,
        "neighbors": neighbors(
            ROOT / "data/model/he8995clean/word-embs.2026.pkl.gz",
            ROOT / "data/table/lookup/lookup.he8995clean.csv",
            [
                "high entropy oxide",
                "thermal barrier coating",
                "spark plasma sintering",
                "x ray diffraction",
                "pyrochlore",
                "fluorite",
                "aerogel",
            ],
        ),
        "containment_clean": containment(
            ROOT / "data/table/high-entropy.works.he8995clean.csv",
            ROOT / "data/table/lookup/lookup.he8995clean.csv",
        ),
        "splits": {
            "he8995clean": label_counts(ROOT / "data/model/he8995clean/data.pkl"),
            "he8995llama": label_counts(ROOT / "data/model/he8995llama/data.pkl"),
            "he8995c": label_counts(ROOT / "data/model/he8995c/data.pkl"),
            "he8995": label_counts(ROOT / "data/model/he8995/data.pkl"),
            "he6868": label_counts(ROOT / "data/model/he6868/data.pkl"),
        },
        "examples": examples(ROOT / "data/table/high-entropy.works.he8995clean.csv"),
        "degree_values_clean": [int(v) for v in deg.values()],
    }
    # degree values can be large; keep them for the plot, drop from the readable json
    degree_values = np.array(stats.pop("degree_values_clean"))
    np.save(OUT / "degree_values_clean.npy", degree_values)
    (OUT / "si_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("snapshot", stats["snapshot_n"], "edges", stats["clean_graph"]["n_edges"])
    print("degree mode", degree_summary["degree_mode"], "x", degree_summary["degree_mode_count"])
    print("max", degree_summary["max_concept"], degree_summary["degree_max"])
    print("containment", stats["containment_clean"])
    print("splits", json.dumps(stats["splits"], ensure_ascii=False))
    print("neighbors found", [n["concept"] for n in stats["neighbors"] if n["found"]])
    print("examples", [e["id"] for e in stats["examples"]])


if __name__ == "__main__":
    main()
