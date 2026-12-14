"""Numbers for the heplain supplementary information. Read-only."""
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
ORIGIN = date(1970, 1, 1)


def parse_list(value):
    if not isinstance(value, str) or not value.strip():
        return []
    try:
        parsed = literal_eval(value)
    except (SyntaxError, ValueError):
        return [part.strip() for part in value.split(",") if part.strip()]
    return list(parsed) if isinstance(parsed, (list, tuple)) else []


def tag_stats(path: Path):
    frame = pd.read_csv(path, usecols=["id", "tags"])
    lengths = frame["tags"].map(lambda value: len(parse_list(value)))
    return {
        "n": int(len(frame)),
        "mean": round(float(lengths.mean()), 2),
        "empty": int((lengths == 0).sum()),
        "median": float(lengths.median()),
    }


def main():
    works = pd.read_csv(
        ROOT / "data/table/high-entropy.works.csv",
        usecols=["id", "doi", "publication_date", "source_id", "llama_concepts", "abstract"],
    )
    works["year"] = pd.to_datetime(works["publication_date"], errors="coerce").dt.year
    ident = works["id"].astype(str)
    snapshot = ROOT / "data/table/high-entropy.works.he8995clean.csv"
    snap_ids = set()
    if snapshot.exists():
        snap_ids = set(pd.read_csv(snapshot, usecols=["id"])["id"].astype(str))
    backup = ROOT / "data/table/high-entropy.works.bak_before_plain_20261206_180809.csv"
    backup_ids = set(pd.read_csv(backup, usecols=["id"])["id"].astype(str)) if backup.exists() else set()

    graph = pickle.load((ROOT / "data/graph/edges.heplain.pkl").open("rb"))
    edges = np.asarray(graph["edges"])
    deg = Counter()
    years = []
    for row in edges:
        a, b, day = int(row[0]), int(row[1]), int(row[2])
        deg[a] += 1
        deg[b] += 1
        years.append(datetime.fromordinal(ORIGIN.toordinal() + day).year)
    years = np.asarray(years)
    degree_values = np.array(list(deg.values()))

    lookup = pd.read_csv(ROOT / "data/table/lookup/lookup.heplain.csv")
    in_graph = lookup[lookup["in_graph"] == True].copy()  # noqa: E712
    in_graph["degree"] = in_graph["id"].map(lambda i: int(deg.get(int(i), 0)))
    top = in_graph.sort_values(["count", "degree"], ascending=False).head(25)

    def share(cutoff, fraction):
        mask = years <= cutoff
        sub = edges[mask]
        local = Counter()
        for row in sub:
            local[int(row[0])] += 1
            local[int(row[1])] += 1
        ordered = np.array(sorted(local.values(), reverse=True), dtype=float)
        total = ordered.sum()
        take = max(1, int(np.ceil(fraction * len(ordered))))
        return {
            "year": cutoff,
            "nodes": int(len(ordered)),
            "edges": int(len(sub)),
            "share": round(float(ordered[:take].sum() / total), 4),
        }

    # substring containment for in-graph concepts
    vocab = {str(row.concept).lower(): int(row.id) for row in in_graph.itertuples()}
    hit = miss = 0
    papers_all_miss = 0
    for concepts, abstract in zip(works["llama_concepts"], works["abstract"].fillna("")):
        text = str(abstract).lower()
        names = [name.lower() for name in parse_list(concepts) if name.lower() in vocab]
        if not names:
            continue
        matched = sum(name in text for name in names)
        hit += matched
        miss += len(names) - matched
        if matched == 0:
            papers_all_miss += 1

    import gzip

    with gzip.open(ROOT / "data/model/heplain/word-embs.2026.pkl.gz", "rb") as handle:
        embs = pickle.load(handle)
    id_to_name = dict(zip(in_graph["id"].astype(int), in_graph["concept"].astype(str)))
    name_to_id = {name.lower(): int(i) for i, name in id_to_name.items()}

    def neighbors(query, k=5):
        qid = name_to_id.get(query.lower())
        if qid is None or qid not in embs:
            return {"query": query, "present": False, "neighbors": []}
        q = np.asarray(embs[qid], dtype=np.float32)
        dists = []
        for cid, vec in embs.items():
            if int(cid) == qid:
                continue
            v = np.asarray(vec, dtype=np.float32)
            dists.append((float(np.linalg.norm(q - v)), id_to_name.get(int(cid), str(cid))))
        dists.sort()
        return {
            "query": query,
            "present": True,
            "neighbors": [{"concept": name, "distance": round(dist, 3)} for dist, name in dists[:k]],
        }

    queries = [
        "high entropy oxide",
        "high entropy ceramic",
        "aerogel",
        "ceramic aerogel",
        "thermal barrier coating",
        "alumina",
        "Al2O3",
    ]
    mode_degree, mode_count = Counter(degree_values.tolist()).most_common(1)[0]
    stats = {
        "works_n": int(len(works)),
        "doi_n": int(works["doi"].fillna("").astype(str).str.strip().ne("").sum()),
        "year_le_2020": int((works["year"] <= 2020).sum()),
        "year_2021_2023": int(((works["year"] >= 2021) & (works["year"] <= 2023)).sum()),
        "year_ge_2024": int((works["year"] >= 2024).sum()),
        "year_na": int(works["year"].isna().sum()),
        "id_openalex": int((ident.str.startswith("W") & ~ident.str.startswith("WOS")).sum()),
        "id_wos": int(ident.str.startswith("WOS").sum()),
        "id_other": int((~ident.str.startswith("W")).sum()),
        "in_he8995_snapshot": int(ident.isin(snap_ids).sum()) if snap_ids else None,
        "snapshot_n": len(snap_ids),
        "backup_n": len(backup_ids),
        "in_backup": int(ident.isin(backup_ids).sum()) if backup_ids else None,
        "new_after_backup": int((~ident.isin(backup_ids)).sum()) if backup_ids else None,
        "source_id_top": works["source_id"].fillna("(empty)").astype(str).value_counts().head(8).to_dict(),
        "raw_tags": tag_stats(ROOT / "data/llama_he/plain.tags.csv"),
        "clean_tags": tag_stats(ROOT / "data/llama_he/plain.tags.clean.csv"),
        "graph_nodes": int(graph["num_of_vertices"]),
        "graph_edges": int(len(edges)),
        "degree_min": int(degree_values.min()),
        "degree_max": int(degree_values.max()),
        "degree_mode": int(mode_degree),
        "degree_mode_n": int(mode_count),
        "max_concept": str(in_graph.loc[in_graph["degree"].idxmax(), "concept"]),
        "max_degree_count": int(in_graph.loc[in_graph["degree"].idxmax(), "count"]),
        "top_count_concept": str(top.iloc[0]["concept"]),
        "top": [
            {"concept": str(row.concept), "count": int(row.count), "degree": int(row.degree)}
            for row in top.itertuples()
        ],
        "concentration_p10": [share(year, 0.10) for year in (2016, 2018, 2020, 2023, 2025)],
        "concentration_p20": [share(year, 0.20) for year in (2016, 2018, 2020, 2023, 2025)],
        "containment": {
            "hit": hit,
            "miss": miss,
            "rate": round(hit / (hit + miss), 3) if hit + miss else None,
            "papers_all_miss": papers_all_miss,
        },
        "aerogel_nodes": in_graph.loc[
            in_graph["concept"].str.contains("aerogel", case=False), ["concept", "count", "degree"]
        ].sort_values("count", ascending=False).head(8).to_dict("records"),
        "neighbors": [neighbors(query) for query in queries],
        "emb_n": len(embs),
    }
    out = OUT / "heplain_stats.json"
    out.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print("works", stats["works_n"], "nodes", stats["graph_nodes"], "edges", stats["graph_edges"])
    print("containment", stats["containment"])
    print("top", stats["top"][:5])
    print("conc", stats["concentration_p10"])
    print("aerogel", stats["aerogel_nodes"][:5])
    print("wrote", out)


if __name__ == "__main__":
    main()
