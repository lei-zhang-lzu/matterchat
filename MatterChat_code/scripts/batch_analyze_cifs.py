#!/usr/bin/env python
"""
批量用 MatterChat 分析 SCIGEN（或其它来源）生成的 CIF。

SCIGEN 默认 CIF 目录:
  {scigen_root}/eval_gen_{label}/
  例如: F:/cursor_project/cursor_project/SCIGEN/models/mp_20/eval_gen_sc_kag20_000/

用法（在 MatterChat_code 目录下）:
  conda activate test_env
  python scripts/batch_analyze_cifs.py --label sc_kag20_000
  python scripts/batch_analyze_cifs.py --cif-dir "F:/.../eval_gen_sc_kag20_000"
  python scripts/batch_analyze_cifs.py --label sc_kag20_000 --limit 2
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import traceback
from datetime import datetime
from pathlib import Path

# 允许从 scripts/ 子目录 import chat_agent
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from chat_agent import ask, load_material_model, load_structure  # noqa: E402

DEFAULT_SCIGEN_ROOT = Path(r"F:/cursor_project/cursor_project/SCIGEN/models/mp_20")

# MatterChat 训练/demo 中较可靠的英文 prompt
DEFAULT_PROMPTS: list[tuple[str, str]] = [
    ("formula", "what is the chemical formula of this material?"),
    ("space_group", "what is the space group of this material?"),
    ("stable", "Is this material stable?"),
    ("exp_observe", "Is the material experimentally observed or not?"),
    ("bandgap", "What is the bandgap of this material?"),
    ("metallic", "Is this material metallic or not metallic?"),
    ("magnetic", "Is this material magnetic or nonmagnetic?"),
    ("formation_energy", "What is the formation energy value for this material?"),
    ("energy_above_hull", "What is the energy above the hull for this material?"),
]


def resolve_cif_dir(label: str | None, cif_dir: str | None, scigen_root: Path) -> Path:
    if cif_dir:
        path = Path(cif_dir).expanduser().resolve()
        if not path.is_dir():
            raise FileNotFoundError(f"CIF 目录不存在: {path}")
        return path

    if not label:
        raise ValueError("请指定 --label 或 --cif-dir")

    path = (scigen_root / f"eval_gen_{label}").resolve()
    if not path.is_dir():
        raise FileNotFoundError(
            f"SCIGEN 输出目录不存在: {path}\n"
            f"请先运行 SCIGEN 生成并: python script/save_cif.py --label {label}"
        )
    return path


def list_cif_files(cif_dir: Path) -> list[Path]:
    files = sorted(p for p in cif_dir.glob("*.cif") if p.is_file())
    if not files:
        raise FileNotFoundError(f"目录下没有 .cif 文件: {cif_dir}")
    return files


def parse_prompt_keys(raw: str | None) -> list[tuple[str, str]]:
    if not raw:
        return DEFAULT_PROMPTS
    key_map = {k: p for k, p in DEFAULT_PROMPTS}
    selected: list[tuple[str, str]] = []
    for key in raw.split(","):
        key = key.strip()
        if key not in key_map:
            valid = ", ".join(key_map)
            raise ValueError(f"未知 prompt 键: {key!r}，可选: {valid}")
        selected.append((key, key_map[key]))
    return selected


def write_csv(rows: list[dict], path: Path, prompt_keys: list[str]) -> None:
    fieldnames = ["cif", "formula", "error"] + prompt_keys
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="批量 MatterChat 分析 SCIGEN CIF")
    parser.add_argument(
        "--label",
        help="SCIGEN out_name，如 sc_kag20_000 → eval_gen_sc_kag20_000/",
    )
    parser.add_argument(
        "--cif-dir",
        help="CIF 目录（直接指定时忽略 --label）",
    )
    parser.add_argument(
        "--scigen-root",
        default=str(DEFAULT_SCIGEN_ROOT),
        help=f"SCIGEN mp_20 模型目录（默认: {DEFAULT_SCIGEN_ROOT}）",
    )
    parser.add_argument(
        "--config",
        default=str(_ROOT / "config" / "inference_MatterChat.yaml"),
        help="MatterChat 推理配置",
    )
    parser.add_argument(
        "--prompts",
        help="逗号分隔的 prompt 键，默认全部。"
        f" 可选: {', '.join(k for k, _ in DEFAULT_PROMPTS)}",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="最多分析前 N 个 CIF（0=全部）",
    )
    parser.add_argument(
        "--output",
        help="JSON 输出路径（默认写在 CIF 目录下 matterchat_results.json）",
    )
    args = parser.parse_args()

    scigen_root = Path(args.scigen_root).expanduser().resolve()
    cif_dir = resolve_cif_dir(args.label, args.cif_dir, scigen_root)
    cif_files = list_cif_files(cif_dir)
    if args.limit > 0:
        cif_files = cif_files[: args.limit]

    prompt_items = parse_prompt_keys(args.prompts)
    prompt_keys = [k for k, _ in prompt_items]

    out_json = Path(args.output) if args.output else cif_dir / "matterchat_results.json"
    out_csv = out_json.with_suffix(".csv")

    print(f"CIF dir: {cif_dir}")
    print(f"Files:   {len(cif_files)}")
    print(f"Prompts: {', '.join(prompt_keys)}")
    print("Loading MatterChat model (may take several minutes)...")

    model, config = load_material_model(args.config)
    print("Model loaded.\n")

    results: dict = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "cif_dir": str(cif_dir),
        "label": args.label,
        "config": args.config,
        "device": str(config.get("device")),
        "prompts": {k: p for k, p in prompt_items},
        "materials": [],
    }
    csv_rows: list[dict] = []

    for i, cif_path in enumerate(cif_files, start=1):
        name = cif_path.name
        print(f"[{i}/{len(cif_files)}] {name}")
        entry: dict = {"cif": name, "path": str(cif_path), "answers": {}, "error": None}
        row: dict = {"cif": name, "formula": "", "error": ""}

        try:
            structure = load_structure(str(cif_path))
            entry["formula"] = structure.composition.reduced_formula
            row["formula"] = entry["formula"]

            for key, prompt in prompt_items:
                print(f"  {key} ... ", end="", flush=True)
                answer, _ = ask(model, structure, prompt)
                entry["answers"][key] = answer
                row[key] = answer
                print("done")
        except Exception as e:
            entry["error"] = str(e)
            row["error"] = str(e)
            print(f"  ERROR: {e}")
            traceback.print_exc()

        results["materials"].append(entry)
        csv_rows.append(row)

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    write_csv(csv_rows, out_csv, prompt_keys)

    print(f"\nSaved JSON: {out_json}")
    print(f"Saved CSV:  {out_csv}")


if __name__ == "__main__":
    main()
