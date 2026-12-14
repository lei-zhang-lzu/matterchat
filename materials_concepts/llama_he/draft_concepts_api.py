"""Draft concepts via an OpenAI-compatible Chat API (human must correct).

Uses the same system rules as materials_concept_extraction/fine_tuning/system_prompt.txt.
Does not call any model unless OPENAI_API_KEY (or --api-key) is set.

Example:
  set OPENAI_API_KEY=...
  set OPENAI_BASE_URL=https://api.openai.com/v1   # or a local/proxy endpoint
  python llama_he/draft_concepts_api.py data/llama_he/sample_50.csv --model gpt-4o-mini
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import time
from pathlib import Path

import pandas as pd
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
PROMPTS = Path(__file__).resolve().parent / "prompts"
SYSTEM = (PROMPTS / "system_prompt.txt").read_text(encoding="utf-8")


def parse_list(text: str) -> list[str]:
    text = text.strip()
    # Prefer a Python/JSON list literal
    for candidate in (text, text[text.find("[") : text.rfind("]") + 1]):
        if not candidate or "[" not in candidate:
            continue
        try:
            val = ast.literal_eval(candidate)
            if isinstance(val, list):
                return [str(x).strip().lower() for x in val if str(x).strip()]
        except (ValueError, SyntaxError):
            pass
        try:
            val = json.loads(candidate.replace("'", '"'))
            if isinstance(val, list):
                return [str(x).strip().lower() for x in val if str(x).strip()]
        except json.JSONDecodeError:
            pass
    # Fallback: one concept per line
    lines = []
    for line in text.splitlines():
        line = line.strip(" -*\t")
        if line and not line.startswith("#"):
            lines.append(line.lower())
    return lines


def chat_complete(base_url: str, api_key: str, model: str, abstract: str) -> str:
    # Use raw HTTP to avoid openai-sdk / httpx version conflicts on some Windows envs.
    import urllib.error
    import urllib.request

    user = (
        "Provide concepts for the following abstract. "
        "Only include concepts that appear in the abstract below:\n\n"
        f"{abstract}"
    )
    payload = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": 512,
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": user},
        ],
    }
    url = base_url.rstrip("/") + "/chat/completions"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {e.code}: {detail[:500]}") from e
    return body["choices"][0]["message"]["content"] or ""


def write_annotation_from_drafts(
    df: pd.DataFrame, drafts: dict[str, list[str]], out_txt: Path
) -> None:
    import textwrap

    sep = "=" * 80
    blocks = []
    for _, row in df.iterrows():
        wid = str(row.id)
        concepts = drafts.get(wid, [])
        abstract = textwrap.fill(str(row.abstract), width=80)
        concept_lines = concepts if concepts else ["# TODO annotate"]
        blocks.append(
            "\n".join(
                [
                    wid,
                    "",
                    abstract,
                    "",
                    "§",
                    *concept_lines,
                    "§",
                    "",
                    sep,
                    "",
                ]
            )
        )
    out_txt.write_text("\n".join(blocks), encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sample_csv", type=Path)
    p.add_argument("--model", default=os.getenv("OPENAI_MODEL", "gpt-4o-mini"))
    p.add_argument(
        "--base-url",
        default=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
    )
    p.add_argument("--api-key", default=os.getenv("OPENAI_API_KEY", ""))
    p.add_argument("--sleep", type=float, default=0.3)
    p.add_argument("--limit", type=int, default=0, help="0 = all rows")
    p.add_argument(
        "--out-csv",
        type=Path,
        default=None,
        help="Draft CSV with id,raw,tags",
    )
    p.add_argument(
        "--out-annotate",
        type=Path,
        default=None,
        help="Also write Marwitz TXT for human correction",
    )
    args = p.parse_args()

    if not args.api_key:
        raise SystemExit(
            "Missing API key. Set OPENAI_API_KEY or pass --api-key. "
            "For a local vLLM/Ollama OpenAI-compatible server, also set OPENAI_BASE_URL."
        )

    df = pd.read_csv(args.sample_csv)
    if args.limit > 0:
        df = df.head(args.limit)

    rows = []
    drafts: dict[str, list[str]] = {}
    for _, row in tqdm(df.iterrows(), total=len(df)):
        wid = str(row.id)
        raw = chat_complete(args.base_url, args.api_key, args.model, str(row.abstract))
        tags = parse_list(raw)
        drafts[wid] = tags
        rows.append({"id": wid, "raw": raw, "tags": ",".join(tags)})
        time.sleep(args.sleep)

    out_csv = args.out_csv or args.sample_csv.with_name(
        args.sample_csv.stem + ".draft.csv"
    )
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"wrote {out_csv}", flush=True)

    out_txt = args.out_annotate or args.sample_csv.with_name(
        args.sample_csv.stem + ".draft.annotate.txt"
    )
    write_annotation_from_drafts(df, drafts, out_txt)
    print(f"wrote {out_txt} (correct this file, then parse_annotations.py)", flush=True)


if __name__ == "__main__":
    main()
