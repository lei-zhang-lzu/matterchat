#!/usr/bin/env python3
"""Unify RAKE concepts on high-entropy.works.csv with normalization and stop generics.

Does not rebuild abstracts/elements; only refreshes llama_concepts on the current table.
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import pandas as pd
from rake_nltk import Rake

WORKS = Path(__file__).resolve().parent / "high-entropy.works.csv"
BACKUP = WORKS.with_suffix(".csv.bak_before_refine")
MIN_DF = 3
MAX_PER_PAPER = 12
MAX_CANDIDATES = 30

# High-frequency but low-signal phrases for this HE ceramics/oxides corpus
# Store already-normalized forms (after singularize / hyphen collapse).
GENERIC_STOP = {
    "mechanical property",
    "room temperature",
    "high temperature",
    "elevated temperature",
    "based material",
    "present work",
    "present study",
    "recent year",
    "wide range",
    "good agreement",
    "experimental result",
    "result show",
    "result indicate",
    "result suggest",
    "result demonstrate",
    "et al",
    "ray diffraction",
    "electron microscopy",
    "scanning electron",
    "transmission electron",
    "first time",
    "phase composition",
    "crystal structure",
    "excellent property",
    "superior property",
    "outstanding property",
    "practical application",
    "potential application",
    "synergistic effect",
    "work provide",
    "study provide",
    "paper present",
    "this work",
    "this study",
    "this paper",
}

# Canonical merges after light singularization
CANONICAL = {
    "entropy alloys": "entropy alloy",
    "high entropy alloys": "high entropy alloy",
    "entropy oxides": "entropy oxide",
    "high entropy oxides": "high entropy oxide",
    "entropy ceramics": "entropy ceramic",
    "high entropy ceramics": "high entropy ceramic",
    "entropy carbides": "entropy carbide",
    "high entropy carbides": "high entropy carbide",
    "entropy nitrides": "entropy nitride",
    "refractory high entropy": "refractory high-entropy",
}


def singularize_token(token: str) -> str:
    if token.endswith("ies") and len(token) > 4:
        return token[:-3] + "y"
    if token.endswith("sses"):
        return token[:-2]
    if token.endswith("s") and not token.endswith(("ss", "us", "is", "ous")):
        return token[:-1]
    return token


def normalize_phrase(phrase: str) -> str:
    phrase = phrase.lower().strip()
    phrase = phrase.replace("-", " ")
    phrase = re.sub(r"[^a-z0-9\s]", " ", phrase)
    phrase = re.sub(r"\s+", " ", phrase).strip()
    tokens = [singularize_token(t) for t in phrase.split() if t]
    phrase = " ".join(tokens)
    phrase = CANONICAL.get(phrase, phrase)
    return phrase


def rake_raw(text: str) -> list[str]:
    rake = Rake(min_length=2, max_length=4)
    rake.extract_keywords_from_text(text)
    out = []
    seen = set()
    for phrase in rake.get_ranked_phrases():
        phrase = normalize_phrase(phrase)
        if not phrase or phrase in seen:
            continue
        if phrase in GENERIC_STOP:
            continue
        if re.search(r"\b\d+\b", phrase):
            continue
        words = phrase.split()
        if not (2 <= len(words) <= 4):
            continue
        if len(phrase) < 5 or len(phrase) > 80:
            continue
        # drop phrases that are only stop-ish glue words
        if all(w in {"high", "low", "good", "new", "novel", "based", "using", "via"} for w in words):
            continue
        seen.add(phrase)
        out.append(phrase)
        if len(out) >= MAX_CANDIDATES:
            break
    return out


def main() -> None:
    frame = pd.read_csv(WORKS)
    print(f"loaded rows={len(frame)}", flush=True)
    abstracts = frame["abstract"].fillna("").astype(str).tolist()
    extracted = [rake_raw(text) for text in abstracts]

    df_counts: Counter[str] = Counter()
    for phrases in extracted:
        df_counts.update(set(phrases))
    vocab = {p for p, c in df_counts.items() if c >= MIN_DF}
    print(
        f"candidates={sum(len(x) for x in extracted)} unique={len(df_counts)} vocab_df>={MIN_DF}: {len(vocab)}",
        flush=True,
    )
    print("top20 after normalize:", df_counts.most_common(20), flush=True)

    assigned = []
    empty = 0
    for phrases, abstract in zip(extracted, abstracts):
        lower = abstract.lower()
        kept = []
        seen = set()
        for phrase in phrases:
            if phrase not in vocab or phrase in seen:
                continue
            # phrase must appear in abstract in a hyphen-insensitive way
            loose = phrase.replace(" ", r"[\s\-]+")
            if not re.search(loose, lower):
                # after singularization it may not match literally; accept if all tokens present
                if not all(tok in lower for tok in phrase.split()):
                    continue
            seen.add(phrase)
            kept.append(phrase)
            if len(kept) >= MAX_PER_PAPER:
                break
        if not kept:
            empty += 1
        assigned.append(repr(kept))

    if not BACKUP.exists():
        BACKUP.write_bytes(WORKS.read_bytes())
        print(f"backup -> {BACKUP}", flush=True)

    frame["llama_concepts"] = assigned
    frame.to_csv(WORKS, index=False)
    print(f"wrote {WORKS} empty_concept_rows={empty}", flush=True)


if __name__ == "__main__":
    main()
