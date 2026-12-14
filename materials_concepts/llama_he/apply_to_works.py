"""Replace llama_concepts on high-entropy.works.csv from LLM tag CSV.

Input train/infer CSV must have columns: id, tags
where tags is a comma-separated string (Marwitz train.csv format).

Keeps a backup beside the works file.
"""

from __future__ import annotations

import argparse
import shutil
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WORKS = ROOT / "data" / "table" / "high-entropy.works.csv"


def tags_to_list_repr(tags: str) -> str:
    items = [t.strip() for t in str(tags).split(",") if t.strip()]
    return repr(items)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tags_csv", type=Path, help="CSV with id,tags[,abstract]")
    p.add_argument("--works", type=Path, default=DEFAULT_WORKS)
    p.add_argument(
        "--mode",
        choices=["merge", "replace_all"],
        default="merge",
        help="merge: only overwrite ids present in tags_csv; replace_all: require full coverage",
    )
    args = p.parse_args()

    works = pd.read_csv(args.works)
    tags = pd.read_csv(args.tags_csv)
    if "tags" not in tags.columns or "id" not in tags.columns:
        raise SystemExit("tags_csv needs columns: id, tags")

    tags = tags.copy()
    tags["id"] = tags["id"].astype(str)
    works["id"] = works["id"].astype(str)
    mapping = {
        i: tags_to_list_repr(t) for i, t in zip(tags.id, tags.tags, strict=False)
    }

    if args.mode == "replace_all":
        missing = set(works.id) - set(mapping)
        if missing:
            raise SystemExit(
                f"replace_all requires tags for every work; missing {len(missing)} "
                f"(e.g. {next(iter(missing))})"
            )

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    bak = args.works.with_name(args.works.stem + f".bak_before_llama_{stamp}.csv")
    shutil.copy2(args.works, bak)

    updated = 0
    new_col = []
    for wid, old in zip(works.id, works.llama_concepts, strict=False):
        if wid in mapping:
            new_col.append(mapping[wid])
            updated += 1
        else:
            new_col.append(old)
    works["llama_concepts"] = new_col
    works.to_csv(args.works, index=False)
    print(f"backup {bak}", flush=True)
    print(f"updated {updated}/{len(works)} rows in {args.works}", flush=True)


if __name__ == "__main__":
    main()
