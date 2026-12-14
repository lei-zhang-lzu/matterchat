"""Run QLoRA concept extraction on works CSV with resume checkpoints."""

from __future__ import annotations

import argparse
import ast
import json
import re
from pathlib import Path

import pandas as pd
import torch
from peft import PeftModel
from tqdm import tqdm
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    StoppingCriteria,
    StoppingCriteriaList,
)


def parse_keywords(text: str) -> list[str]:
    if "#KEYWORDS#" in text:
        text = text.split("#KEYWORDS#", 1)[1]
    elif "KEYWORDS:" in text:
        text = text.split("KEYWORDS:", 1)[1]
    text = text.replace("</s>", "").replace("<s>", "").strip()
    m = re.search(r"\[.*?\]", text, flags=re.S)
    if m:
        try:
            val = ast.literal_eval(m.group(0))
            if isinstance(val, list):
                return _clean([str(x) for x in val])
        except (ValueError, SyntaxError):
            pass
    lines = []
    for line in text.splitlines():
        line = line.strip(" -*\t")
        if not line:
            continue
        if line.lower().startswith(("the ", "this ", "some ", "key points", "1.", "2.")):
            break
        if "," in line and "[" not in line:
            lines.extend(line.split(","))
        else:
            lines.append(line)
    return _clean(lines)


def _clean(items: list[str]) -> list[str]:
    out, seen = [], set()
    for x in items:
        t = str(x).strip().lower().strip("'\"")
        if not t or t in seen:
            continue
        seen.add(t)
        out.append(t)
    return out


class StopOnListClose(StoppingCriteria):
    """Stop once a closing bracket appears after generation starts."""

    def __init__(self, tokenizer, prompt_len: int):
        self.tokenizer = tokenizer
        self.prompt_len = prompt_len

    def __call__(self, input_ids, scores, **kwargs):
        gen = input_ids[0, self.prompt_len :]
        if gen.numel() == 0:
            return False
        text = self.tokenizer.decode(gen, skip_special_tokens=True)
        return "]" in text and "[" in text


def load_done(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    df = pd.read_csv(path)
    if "id" not in df.columns or "tags" not in df.columns:
        return {}
    return {str(i): str(t) if pd.notna(t) else "" for i, t in zip(df.id, df.tags)}


def save_rows(path: Path, mapping: dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"id": list(mapping.keys()), "tags": list(mapping.values())}).to_csv(
        path, index=False
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--works", type=Path, required=True)
    p.add_argument("--adapter", type=Path, required=True)
    p.add_argument("--base-model", default=None)
    p.add_argument("--out-csv", type=Path, required=True)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--max-new-tokens", type=int, default=160)
    p.add_argument("--save-every", type=int, default=25)
    p.add_argument("--max-input-tokens", type=int, default=900)
    args = p.parse_args()

    settings_path = args.adapter / "train_settings.json"
    base = args.base_model
    if base is None and settings_path.exists():
        base = json.loads(settings_path.read_text(encoding="utf-8")).get("model")
    if not base:
        raise SystemExit("Pass --base-model or train with train_qlora.py first")

    df = pd.read_csv(args.works)
    if args.limit > 0:
        df = df.head(args.limit)
    df["id"] = df["id"].astype(str)

    done = load_done(args.out_csv)
    todo = df[~df.id.isin(done.keys())].copy()
    print(
        f"total={len(df)} done={len(done)} todo={len(todo)} -> {args.out_csv}",
        flush=True,
    )
    if len(todo) == 0:
        return

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        else torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    tok = AutoTokenizer.from_pretrained(args.adapter, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        base, quantization_config=bnb, device_map="auto", trust_remote_code=True
    )
    model = PeftModel.from_pretrained(model, str(args.adapter))
    model.eval()

    since_save = 0
    for _, row in tqdm(todo.iterrows(), total=len(todo)):
        abstract = str(row.abstract)
        prompt = f"<s>{abstract}#KEYWORDS#"
        inputs = tok(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=args.max_input_tokens,
            add_special_tokens=False,
        )
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
        prompt_len = inputs["input_ids"].shape[1]
        stopping = StoppingCriteriaList([StopOnListClose(tok, prompt_len)])
        with torch.inference_mode():
            out = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
                stopping_criteria=stopping,
            )
        decoded = tok.decode(out[0], skip_special_tokens=False)
        tags = parse_keywords(decoded)
        done[str(row.id)] = ",".join(tags)
        since_save += 1
        if since_save >= args.save_every:
            save_rows(args.out_csv, done)
            since_save = 0

    save_rows(args.out_csv, done)
    print(f"wrote {args.out_csv} ({len(done)} rows)", flush=True)


if __name__ == "__main__":
    main()
