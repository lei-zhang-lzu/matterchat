"""Soft-clean LLM tags.

Rules:
- do not strip a trailing s unless the last word is on an explicit plural list
- merge near-duplicates inside one abstract (word containment or one suffix)
- drop short fragments that are not elements, formulas, or known abbreviations
"""

from __future__ import annotations

import argparse
import re
from difflib import SequenceMatcher
from pathlib import Path

import pandas as pd

GENERIC = {
    "alloy",
    "material",
    "property",
    "result",
    "sample",
    "method",
    "process",
    "system",
    "study",
    "effect",
    "performance",
    "application",
    "temperature",
    "composition",
    "element",
    "content",
    "value",
    "analysis",
    "test",
    "high",
    "low",
    "new",
    "good",
    "entropy",
    "structure",
    "metal",
    "ceramic",
    "oxide",
}

# Last-word plurals only. Never strip an arbitrary trailing s (analysis, synthesis).
PLURAL = {
    "oxides": "oxide",
    "ceramics": "ceramic",
    "alloys": "alloy",
    "nitrides": "nitride",
    "carbides": "carbide",
    "borides": "boride",
    "silicides": "silicide",
    "fluorides": "fluoride",
    "sulfides": "sulfide",
    "sulphides": "sulphide",
    "phosphates": "phosphate",
    "coatings": "coating",
    "films": "film",
    "layers": "layer",
    "particles": "particle",
    "nanoparticles": "nanoparticle",
    "powders": "powder",
    "composites": "composite",
    "electrolytes": "electrolyte",
    "batteries": "battery",
    "electrodes": "electrode",
    "catalysts": "catalyst",
    "substrates": "substrate",
    "phases": "phase",
    "metals": "metal",
    "compounds": "compound",
    "properties": "property",
    "structures": "structure",
    "elements": "element",
}

ELEMENTS = {
    "h", "he", "li", "be", "b", "c", "n", "o", "f", "ne", "na", "mg", "al", "si", "p", "s", "cl",
    "ar", "k", "ca", "sc", "ti", "v", "cr", "mn", "fe", "co", "ni", "cu", "zn", "ga", "ge", "as",
    "se", "br", "kr", "rb", "sr", "y", "zr", "nb", "mo", "tc", "ru", "rh", "pd", "ag", "cd", "in",
    "sn", "sb", "te", "i", "xe", "cs", "ba", "la", "ce", "pr", "nd", "pm", "sm", "eu", "gd", "tb",
    "dy", "ho", "er", "tm", "yb", "lu", "hf", "ta", "w", "re", "os", "ir", "pt", "au", "hg", "tl",
    "pb", "bi", "po", "at", "rn", "fr", "ra", "ac", "th", "pa", "u",
}
ABBREV = {"fcc", "bcc", "hcp", "xrd", "sem", "tem", "dft", "her", "oer", "orr", "cmas", "sps", "cvd", "pvd", "ald"}
SUFFIX = {"s", "es", "ed", "ing", "ly", "er", "al"}
FORMULA = re.compile(r"^[a-z]{1,2}\d+[a-z0-9]*$")
# Tokens produced by cut-off generation, not real words.
FRAGMENT = {"ate", "bia", "mechan", "analysi", "synthesi"}
ALLOW_SHORT = {"x", "ray", "ion", "gas", "sol", "gel", "arc"}


def normalize(tag: str) -> str:
    t = tag.strip().lower().replace("-", " ")
    t = re.sub(r"\s+", " ", t)
    t = re.sub(r"[^\w\s./0-9]", "", t).strip()
    words = t.split()
    if words and words[-1] in PLURAL:
        words[-1] = PLURAL[words[-1]]
        t = " ".join(words)
    return t


def _kept_short(tag: str) -> bool:
    words = tag.split()
    if not words or len(tag) < 4 and tag not in ELEMENTS and tag not in ABBREV:
        return False
    if any(word in FRAGMENT for word in words):
        return False
    if any(len(word) == 1 and word not in ELEMENTS and word not in ALLOW_SHORT for word in words):
        return False
    if len(words) == 1:
        word = words[0]
        return word in ELEMENTS or word in ABBREV or word in ALLOW_SHORT or bool(FORMULA.match(word)) or len(word) >= 4
    return True


def _contained(short: str, long: str) -> bool:
    sw, lw = short.split(), long.split()
    if not sw or len(sw) >= len(lw):
        return False
    i = 0
    for word in lw:
        if i < len(sw) and word == sw[i]:
            i += 1
    return i == len(sw)


def _morph_variant(a: str, b: str) -> bool:
    wa, wb = a.split(), b.split()
    if len(wa) != len(wb) or not wa:
        return False
    diffs = 0
    for left, right in zip(wa, wb):
        if left == right:
            continue
        diffs += 1
        if diffs > 1:
            return False
        short, long = (left, right) if len(left) <= len(right) else (right, left)
        extra = long[len(short) :] if long.startswith(short) else ""
        close = left[0] == right[0] and SequenceMatcher(None, left, right).ratio() >= 0.80
        if extra not in SUFFIX and not close:
            return False
    return diffs == 1


def merge_near_duplicates(tags: list[str]) -> list[str]:
    kept: list[str] = []
    for tag in tags:
        drop = False
        next_kept: list[str] = []
        placed = False
        for old in kept:
            if tag == old or _contained(tag, old):
                drop = True
                next_kept.append(old)
            elif _contained(old, tag) or _morph_variant(tag, old):
                prefer = tag if len(tag) >= len(old) else old
                if not placed:
                    next_kept.append(prefer)
                    placed = True
                if prefer != tag:
                    drop = True
            else:
                next_kept.append(old)
        if not drop and not placed:
            next_kept.append(tag)
        kept = next_kept
    out, seen = [], set()
    for tag in kept:
        if tag not in seen:
            seen.add(tag)
            out.append(tag)
    return out


def clean_tag_list(tags: str, max_tags: int) -> list[str]:
    items = [normalize(x) for x in str(tags).split(",") if x.strip()]
    out, seen = [], set()
    for tag in items:
        if not tag or tag in GENERIC or not tag[0].isalpha():
            continue
        words = tag.split()
        if len(words) > 12 or not _kept_short(tag):
            continue
        if tag in seen:
            continue
        seen.add(tag)
        out.append(tag)
    return merge_near_duplicates(out)[:max_tags]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tags_csv", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-tags", type=int, default=20)
    args = parser.parse_args()

    df = pd.read_csv(args.tags_csv)
    cleaned = [",".join(clean_tag_list(tags, args.max_tags)) for tags in df.tags.fillna("")]
    out = df.copy()
    out["tags"] = cleaned

    def count(series: pd.Series) -> pd.Series:
        return series.fillna("").apply(lambda s: len([x for x in str(s).split(",") if x.strip()]))

    before, after = count(df.tags), count(out.tags)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    words = [w for row in cleaned for w in re.findall(r"[a-z0-9]+", row)]
    print(
        f"rows={len(out)} mean_tags {before.mean():.1f}->{after.mean():.1f} "
        f"empty {int((after == 0).sum())} -> {args.out}",
        flush=True,
    )
    print(
        "whole-word analysi="
        f"{words.count('analysi')} synthesi={words.count('synthesi')} ate={words.count('ate')}",
        flush=True,
    )


if __name__ == "__main__":
    main()
