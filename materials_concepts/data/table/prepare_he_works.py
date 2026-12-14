#!/usr/bin/env python3
"""Turn the Semantic Scholar high-entropy export into the paper table schema.

Columns match materials-science.llama2.works.csv. OpenAlex supplies id, concepts, and source_id. llama_concepts are RAKE
phrases that occur in at least 3 abstracts.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
from rake_nltk import Rake

from materials_concepts.dataset.preparation.chem.chem_tokenizer import (
    filter_element_tokens,
    get_tokens,
    merge_tokens,
)

COMMON_ERRORS = {
    "In", "At", "VIP", "C", "K", "As", "I", "II", "III", "IV", "V", "Pa", "UV", "U", "K1",
}

SRC = Path(
    r"F:\cursor_project\cursor_project\Matterchat\data\hec_abstracts\abstracts.enriched.jsonl"
)
OUT = Path(__file__).resolve().parent / "high-entropy.works.csv"
MIN_LEN = 250
MAX_LEN = 3000
MIN_DF = 3
MAX_PER_PAPER = 12


def rake_phrases(text: str) -> list[str]:
    rake = Rake(min_length=2, max_length=4)
    rake.extract_keywords_from_text(text)
    phrases = []
    seen = set()
    for phrase in rake.get_ranked_phrases():
        phrase = re.sub(r"\s+", " ", phrase.lower()).strip()
        if phrase in seen:
            continue
        if re.search(r"\b\d+\b", phrase):
            continue
        if not (2 <= len(phrase.split()) <= 4):
            continue
        if len(phrase) < 5 or len(phrase) > 80:
            continue
        seen.add(phrase)
        phrases.append(phrase)
        if len(phrases) >= 25:
            break
    return phrases


def main() -> None:
    rows = []
    for line in SRC.open(encoding="utf-8"):
        record = json.loads(line)
        abstract = (record.get("abstract") or "").strip()
        year = record.get("year")
        if record.get("is_retracted") or record.get("is_paratext"):
            continue
        if not abstract or not (MIN_LEN <= len(abstract) <= MAX_LEN):
            continue
        if re.search(r"\\[a-z]+", abstract):
            continue
        if not isinstance(year, int) or year < 1960 or year > 2026:
            continue
        date = record.get("publication_date") or ""
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date):
            date = f"{year}-01-01"
        doi = record.get("doi") or ""
        if doi and not doi.lower().startswith("http"):
            doi = f"https://doi.org/{doi}"
        paper_id = (
            record.get("openalex_id")
            or record.get("semantic_scholar_id")
            or doi
            or record.get("title")
        )
        concepts = record.get("concepts") or []
        if isinstance(concepts, str):
            concept_cell = concepts
        else:
            concept_cell = repr(
                [(name, int(level), str(score)) for name, level, score in concepts]
            )
        rows.append(
            {
                "id": paper_id,
                "doi": doi,
                "display_name": record.get("title") or "",
                "publication_date": date,
                "abstract": abstract,
                "concepts": concept_cell,
                "source_id": record.get("source_id") or "",
                "year": year,
            }
        )

    frame = pd.DataFrame(rows).drop_duplicates("id")
    print(f"rows after length filter: {len(frame)}", flush=True)
    extracted = [rake_phrases(text) for text in frame.abstract]
    counts: dict[str, int] = {}
    for phrases in extracted:
        for phrase in set(phrases):
            counts[phrase] = counts.get(phrase, 0) + 1
    vocab = {phrase for phrase, count in counts.items() if count >= MIN_DF}
    print(f"shared phrases: {len(vocab)}", flush=True)

    assigned = []
    for phrases, abstract in zip(extracted, frame.abstract.str.lower()):
        kept = [phrase for phrase in phrases if phrase in vocab and phrase in abstract]
        assigned.append(kept[:MAX_PER_PAPER])
    frame["llama_concepts"] = [repr(items) for items in assigned]

    tokens = frame.abstract.map(get_tokens)
    frame["abstract"] = tokens.map(merge_tokens)
    frame["elements"] = tokens.map(
        lambda item: ",".join(sorted(filter_element_tokens(item) - COMMON_ERRORS))
    )
    enriched = frame
    enriched = enriched[
        [
            "id",
            "doi",
            "display_name",
            "publication_date",
            "abstract",
            "concepts",
            "source_id",
            "elements",
            "llama_concepts",
        ]
    ]
    enriched.to_csv(OUT, index=False)
    print(f"wrote {OUT} rows={len(enriched)}", flush=True)


if __name__ == "__main__":
    main()
