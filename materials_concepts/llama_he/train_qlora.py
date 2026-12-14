"""QLoRA fine-tune for concept extraction (fits ~16 GB with 7B/8B).

Format matches the official extraction repo spirit:
  <s>{abstract}#KEYWORDS#{['c1', 'c2', ...]}</s>

Default base model: meta-llama/Llama-3.1-8B-Instruct (needs HF access),
or pass any causal LM that works with bitsandbytes 4-bit (e.g. Qwen2.5-7B).

This is intentionally separate from the 2023 Llama-2-13B 8-bit scripts in
materials_concept_extraction/training — those assume local converted weights
and >16 GB for comfortable 13B runs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)


def row_text(abstract: str, tags: str) -> str:
    # Match materials_concept_extraction/training/base/train.py format.
    concepts = [t.strip() for t in str(tags).split(",") if t.strip()]
    return f"<s>{abstract}#KEYWORDS#{concepts}</s>"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train-csv", type=Path, required=True)
    p.add_argument(
        "--model",
        default="Qwen/Qwen2.5-7B-Instruct",
        help="HF model id or local path",
    )
    p.add_argument("--out-dir", type=Path, default=Path("data/llama_he/qlora_out"))
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--max-length", type=int, default=1024)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    df = pd.read_csv(args.train_csv)
    if not {"abstract", "tags"}.issubset(df.columns):
        raise SystemExit("train-csv needs abstract, tags columns")
    texts = [row_text(a, t) for a, t in zip(df.abstract, df.tags, strict=False)]
    ds = Dataset.from_dict({"text": texts})

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        else torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        quantization_config=bnb,
        device_map="auto",
        trust_remote_code=True,
    )
    model = prepare_model_for_kbit_training(model)
    lora = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    def tokenize(batch):
        return tok(
            batch["text"],
            truncation=True,
            max_length=args.max_length,
            padding="max_length",
        )

    tokenized = ds.map(tokenize, batched=True, remove_columns=["text"])
    collator = DataCollatorForLanguageModeling(tok, mlm=False)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    targs = TrainingArguments(
        output_dir=str(args.out_dir),
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        logging_steps=1,
        save_strategy="epoch",
        bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        fp16=not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()),
        optim="paged_adamw_8bit",
        report_to=[],
        seed=args.seed,
    )
    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=tokenized,
        data_collator=collator,
    )
    trainer.train()
    model.save_pretrained(args.out_dir)
    tok.save_pretrained(args.out_dir)
    (args.out_dir / "train_settings.json").write_text(
        json.dumps(vars(args), default=str, indent=2), encoding="utf-8"
    )
    print(f"saved adapter to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
