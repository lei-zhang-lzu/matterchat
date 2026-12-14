"""Full-table concept draft via OpenAI-compatible API with resume.

Uses official system_prompt.txt rules. Designed for DeepSeek etc.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd
from tqdm import tqdm

PROMPTS = Path(__file__).resolve().parent / "prompts"
SYSTEM = (PROMPTS / "system_prompt.txt").read_text(encoding="utf-8")


def parse_list(text: str) -> list[str]:
    text = (text or "").strip()
    for candidate in (text, text[text.find("[") : text.rfind("]") + 1] if "[" in text else ""):
        if not candidate:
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
    return [
        ln.strip(" -*\t").lower()
        for ln in text.splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]


def chat_complete(base_url: str, api_key: str, model: str, abstract: str) -> str:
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
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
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


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--works", type=Path, required=True)
    p.add_argument("--out-csv", type=Path, required=True)
    p.add_argument("--model", default=os.getenv("OPENAI_MODEL", "deepseek-chat"))
    p.add_argument(
        "--base-url",
        default=os.getenv("OPENAI_BASE_URL", "https://api.deepseek.com"),
    )
    p.add_argument("--api-key", default=os.getenv("OPENAI_API_KEY", ""))
    p.add_argument("--sleep", type=float, default=0.12)
    p.add_argument("--save-every", type=int, default=20)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--retries", type=int, default=3)
    args = p.parse_args()
    if not args.api_key:
        raise SystemExit("Set OPENAI_API_KEY or pass --api-key")

    df = pd.read_csv(args.works)
    df["id"] = df["id"].astype(str)
    if args.limit > 0:
        df = df.head(args.limit)

    done = {}
    if args.out_csv.exists():
        prev = pd.read_csv(args.out_csv)
        done = {
            str(i): str(t) if pd.notna(t) else ""
            for i, t in zip(prev.id, prev.tags, strict=False)
        }
    todo = df[~df.id.isin(done.keys())]
    print(f"total={len(df)} done={len(done)} todo={len(todo)}", flush=True)

    since = 0
    for _, row in tqdm(todo.iterrows(), total=len(todo)):
        last_err = None
        raw = ""
        for attempt in range(args.retries):
            try:
                raw = chat_complete(
                    args.base_url, args.api_key, args.model, str(row.abstract)
                )
                last_err = None
                break
            except Exception as e:  # noqa: BLE001
                last_err = e
                time.sleep(1.5 * (attempt + 1))
        if last_err is not None:
            print(f"FAIL {row.id}: {last_err}", flush=True)
            tags = []
        else:
            tags = parse_list(raw)
        done[str(row.id)] = ",".join(tags)
        since += 1
        if since >= args.save_every:
            pd.DataFrame({"id": list(done.keys()), "tags": list(done.values())}).to_csv(
                args.out_csv, index=False
            )
            since = 0
        time.sleep(args.sleep)

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"id": list(done.keys()), "tags": list(done.values())}).to_csv(
        args.out_csv, index=False
    )
    print(f"wrote {args.out_csv} ({len(done)})", flush=True)


if __name__ == "__main__":
    main()
