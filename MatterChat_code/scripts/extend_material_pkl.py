#!/usr/bin/env python
"""
向 MatterChat 材料 pkl 合并新性质标签（如 gibbs_free_energy）。

CSV 格式（必须有 material_id 或 sample_id 列）:
  material_id,gibbs_free_energy
  mp-149,-0.123
  mp-1143,0.045

若 pkl 的 key 不是 mp-id，可提供 sample_id 列与 pkl 内部 key 对齐。

用法:
  cd MatterChat_code
  python scripts/extend_material_pkl.py \\
    --input ./data_sample/Material_data_postprocess1_out_correct_train.pkl \\
    --output ./data_sample/Material_data_with_gibbs_train.pkl \\
    --csv ./data_sample/gibbs_free_energy.csv \\
    --field gibbs_free_energy
"""
from __future__ import annotations

import argparse
import csv
import pickle
import sys
from pathlib import Path

_CODE_ROOT = Path(__file__).resolve().parents[1]
if str(_CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(_CODE_ROOT))

from property_specs import get_property_spec  # noqa: E402


def load_pkl(path: Path) -> dict:
    with open(path, "rb") as f:
        data = pickle.load(f)
    if not isinstance(data, dict):
        raise TypeError("仅支持 dict 型 pkl（MatterChat 标准格式）")
    return data


def load_csv_labels(path: Path, field: str, id_col: str) -> dict[str, float]:
    labels: dict[str, float] = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if id_col not in reader.fieldnames:
            raise KeyError(f"CSV 缺少列 {id_col!r}，当前: {reader.fieldnames}")
        if field not in reader.fieldnames:
            raise KeyError(f"CSV 缺少性质列 {field!r}")
        for row in reader:
            sid = (row.get(id_col) or "").strip()
            raw = (row.get(field) or "").strip()
            if not sid or not raw:
                continue
            labels[sid] = float(raw)
    return labels


def sample_lookup_keys(sample_id: str, sample: dict) -> list[str]:
    keys = [sample_id]
    for k in ("material_id", "mp_id", "id"):
        v = sample.get(k)
        if v:
            keys.append(str(v))
    rf = sample.get("reduced_formula")
    if rf:
        keys.append(str(rf))
    return keys


def main() -> None:
    ap = argparse.ArgumentParser(description="向材料 pkl 合并新性质标签")
    ap.add_argument("--input", required=True, help="原始 pkl")
    ap.add_argument("--output", required=True, help="输出 pkl")
    ap.add_argument("--csv", required=True, help="标签 CSV")
    ap.add_argument("--field", required=True, help="写入 pkl 的字段名，如 gibbs_free_energy")
    ap.add_argument("--id-col", default="material_id", help="CSV 中 ID 列名")
    args = ap.parse_args()

    spec = get_property_spec(args.field)
    if spec and spec.pkl_field != args.field:
        print(f"提示: property_specs 中 {spec.key}.pkl_field={spec.pkl_field}")

    data = load_pkl(Path(args.input))
    labels = load_csv_labels(Path(args.csv), args.field, args.id_col)

    matched = 0
    for sample_id, sample in data.items():
        hit = None
        for key in sample_lookup_keys(sample_id, sample):
            if key in labels:
                hit = labels[key]
                break
        if hit is not None:
            sample[args.field] = hit
            matched += 1

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as f:
        pickle.dump(data, f)

    print(f"完成: 匹配 {matched}/{len(data)} 条，字段={args.field}")
    print(f"输出: {out}")
    if matched == 0:
        print("警告: 无任何匹配，请检查 CSV 的 material_id 是否与 pkl key 一致。")


if __name__ == "__main__":
    main()
