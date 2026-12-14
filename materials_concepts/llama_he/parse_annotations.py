"""Parse Marwitz-style annotate_*.txt into train CSV (id, tags, abstract)."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WORKS = ROOT / "data" / "table" / "high-entropy.works.csv"
SEP = "=" * 80
TAG = "§"


def clean_line(line: str) -> str:
    return line.strip().lower().replace("-", " ")


def extract_tags(lines: list[str]) -> list[str]:
    start = lines.index(TAG) + 1
    end = lines.index(TAG, start)
    tags = []
    for line in lines[start:end]:
        if not line or line.startswith("#"):
            continue
        tags.append(line)
    return tags


def parse_file(text: str) -> list[dict]:
    rows = []
    for block in text.split(SEP):
        lines = [clean_line(x) for x in block.splitlines() if x.strip()]
        if len(lines) < 2:
            continue
        work_id = lines[0].upper()
        if not work_id.startswith("W"):
            # tolerate accidental lowercase after clean
            work_id = lines[0].upper()
        try:
            tags = extract_tags(lines)
        except ValueError:
            tags = []
        rows.append({"id": work_id, "tags": ",".join(tags), "n_tags": len(tags)})
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("annotate_txt", type=Path)
    p.add_argument(
        "--works",
        type=Path,
        default=DEFAULT_WORKS,
        help="Works CSV used to attach abstracts",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output train CSV (default: same stem + .train.csv)",
    )
    p.add_argument(
        "--min-tags",
        type=int,
        default=1,
        help="Drop rows with fewer than this many non-hint concepts",
    )
    args = p.parse_args()

    text = args.annotate_txt.read_text(encoding="utf-8")
    parsed = parse_file(text)
    tags_df = pd.DataFrame(parsed)
    works = pd.read_csv(args.works)[["id", "abstract"]]
    # IDs in works may be W... ; normalize case
    works = works.copy()
    works["id"] = works["id"].astype(str)
    tags_df["id"] = tags_df["id"].astype(str)

    out = tags_df.merge(works, on="id", how="left")
    missing_abs = out.abstract.isna().sum()
    empty = (out.n_tags < args.min_tags).sum()
    kept = out[out.n_tags >= args.min_tags].drop(columns=["n_tags"])

    out_path = args.out or args.annotate_txt.with_suffix(".train.csv")
    kept.to_csv(out_path, index=False)
    print(
        f"parsed={len(tags_df)} kept={len(kept)} empty_or_below_min={empty} "
        f"missing_abstract={missing_abs} -> {out_path}",
        flush=True,
    )
    if len(kept):
        print(
            "mean_tags",
            kept.tags.apply(lambda s: len([x for x in str(s).split(",") if x])).mean(),
            flush=True,
        )


if __name__ == "__main__":
    main()
