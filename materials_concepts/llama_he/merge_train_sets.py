"""Merge HE annotations with official Marwitz train(_xxl).csv."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OFFICIAL = (
    ROOT.parent
    / "materials_concept_extraction"
    / "data"
    / "train_xxl.csv"
)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("he_train_csv", type=Path)
    p.add_argument("--official", type=Path, default=OFFICIAL)
    p.add_argument(
        "--out",
        type=Path,
        default=ROOT / "data" / "llama_he" / "train_merged.csv",
    )
    args = p.parse_args()

    he = pd.read_csv(args.he_train_csv)
    off = pd.read_csv(args.official)
    for name, df in ("he", he), ("official", off):
        if not {"id", "tags", "abstract"}.issubset(df.columns):
            raise SystemExit(f"{name} needs id,tags,abstract")

    # HE rows win on id collision
    merged = pd.concat([off, he], ignore_index=True)
    before = len(merged)
    merged = merged.drop_duplicates(subset=["id"], keep="last")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(args.out, index=False)
    print(
        f"official={len(off)} he={len(he)} merged={len(merged)} "
        f"dropped_dupes={before - len(merged)} -> {args.out}",
        flush=True,
    )


if __name__ == "__main__":
    main()
