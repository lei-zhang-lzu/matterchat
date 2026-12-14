"""Sample HE works into Marwitz-style annotation TXT.

Format (see aimat-lab/materials_concept_extraction tagging/README.md):
  Wxxxx
  <wrapped abstract>
  §
  concept one
  concept two
  §
  ================================================================================

RAKE phrases are written as #hint lines inside the § block so annotators can
keep / edit / delete them. Lines starting with # are ignored by parse_annotations.
"""

from __future__ import annotations

import argparse
import textwrap
from ast import literal_eval
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WORKS = ROOT / "data" / "table" / "high-entropy.works.csv"
DEFAULT_OUT_DIR = ROOT / "data" / "llama_he"
SEP = "=" * 80


def year_of(row) -> int:
    s = str(row.get("publication_date", "") or "")
    try:
        return int(s[:4])
    except ValueError:
        return 0


def load_concepts(cell) -> list[str]:
    if pd.isna(cell):
        return []
    if isinstance(cell, list):
        return [str(x) for x in cell]
    try:
        val = literal_eval(str(cell))
        if isinstance(val, list):
            return [str(x) for x in val]
    except (ValueError, SyntaxError):
        pass
    return []


def sample_frame(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    df = df.copy()
    df["_year"] = df.apply(year_of, axis=1)
    df = df[df.abstract.astype(str).str.len() >= 200].copy()
    # Prefer diversity across years; fall back to random if bins are thin.
    bins = [
        ("pre2015", df["_year"] < 2015),
        ("2015_2019", (df["_year"] >= 2015) & (df["_year"] <= 2019)),
        ("2020_2022", (df["_year"] >= 2020) & (df["_year"] <= 2022)),
        ("2023plus", df["_year"] >= 2023),
    ]
    per = max(1, n // len(bins))
    parts = []
    for _, mask in bins:
        chunk = df.loc[mask]
        if len(chunk) == 0:
            continue
        parts.append(chunk.sample(n=min(per, len(chunk)), random_state=seed))
    out = pd.concat(parts).drop_duplicates(subset=["id"])
    if len(out) < n:
        rest = df[~df.id.isin(out.id)].sample(
            n=min(n - len(out), len(df) - len(out)), random_state=seed + 1
        )
        out = pd.concat([out, rest])
    return out.sample(frac=1, random_state=seed).head(n).reset_index(drop=True)


def write_annotation_txt(df: pd.DataFrame, path: Path, with_rake_hints: bool) -> None:
    blocks = []
    for _, row in df.iterrows():
        abstract = textwrap.fill(str(row.abstract), width=80)
        hints = load_concepts(row.llama_concepts)
        hint_lines = [f"#hint {h}" for h in hints] if with_rake_hints else []
        body = "\n".join(
            [
                str(row.id),
                "",
                abstract,
                "",
                "§",
                *hint_lines,
                # blank line reserved for human concepts
                "§",
                "",
                SEP,
                "",
            ]
        )
        blocks.append(body)
    path.write_text("\n".join(blocks), encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--works", type=Path, default=DEFAULT_WORKS)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-rake-hints", action="store_true")
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.works)
    sampled = sample_frame(df, args.n, args.seed)

    sample_csv = args.out_dir / f"sample_{args.n}.csv"
    annotate_txt = args.out_dir / f"annotate_{args.n}.txt"
    sampled.to_csv(sample_csv, index=False)
    write_annotation_txt(sampled, annotate_txt, with_rake_hints=not args.no_rake_hints)

    meta = {
        "n": len(sampled),
        "seed": args.seed,
        "works": str(args.works),
        "years": sampled["_year"].value_counts().sort_index().to_dict(),
        "annotate_txt": str(annotate_txt),
        "sample_csv": str(sample_csv),
    }
    (args.out_dir / "sample_meta.json").write_text(
        __import__("json").dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"wrote {sample_csv} ({len(sampled)} rows)", flush=True)
    print(f"wrote {annotate_txt}", flush=True)
    print("years:", meta["years"], flush=True)


if __name__ == "__main__":
    main()
