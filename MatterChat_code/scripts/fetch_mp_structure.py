#!/usr/bin/env python
"""
从 Materials Project 拉取晶体结构并保存为 CIF。

依赖: mp-api（已在 conda_env.yaml 中）
API Key: 在 https://materialsproject.org/ 注册，并设置环境变量 MP_API_KEY

示例:
  # 按材料 ID 下载（支持 mp-149 或 mp149）
  python scripts/fetch_mp_structure.py mp-149

  # 按化学式搜索并下载（默认取 energy above hull 最低的一条）
  python scripts/fetch_mp_structure.py Fe2O3 --formula

  # 列出化学式对应候选
  python scripts/fetch_mp_structure.py Fe2O3 --formula --list

  # 指定输出路径
  python scripts/fetch_mp_structure.py mp-149 -o data_sample/Si.cif
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from dataclasses import dataclass
from typing import Any


@dataclass
class MPMaterialHit:
    material_id: str
    formula_pretty: str
    space_group: str
    energy_above_hull: float | None
    is_stable: bool | None
    formation_energy_per_atom: float | None = None
    structure: Any = None


def normalize_mp_id(raw: str) -> str:
    """将 mp10198 / MP-10198 规范为 mp-10198。"""
    s = raw.strip().lower().replace("_", "-")
    if re.fullmatch(r"mp-?\d+", s):
        digits = re.search(r"\d+", s).group()
        return f"mp-{digits}"
    raise ValueError(f"无效的 Materials Project ID: {raw!r}（示例: mp-149, mp10198）")


def is_mp_id(text: str) -> bool:
    try:
        normalize_mp_id(text)
        return True
    except ValueError:
        return False


def normalize_formula(raw: str) -> str:
    """校验并规范化学式（如 Fe2O3、LiFePO4）。"""
    from pymatgen.core import Composition

    s = raw.strip()
    if not s:
        raise ValueError("化学式不能为空")
    try:
        return Composition(s).reduced_formula
    except Exception as e:
        raise ValueError(f"无法解析化学式: {raw!r}") from e


def get_api_key(explicit: str = "") -> str:
    return (explicit or os.environ.get("MP_API_KEY", "")).strip()


def require_api_key(explicit: str = "") -> str:
    key = get_api_key(explicit)
    if not key:
        raise RuntimeError(
            "未设置 MP API Key。请在 https://materialsproject.org/ 注册，"
            "并设置环境变量 MP_API_KEY，或在命令中传入 --api-key。"
        )
    return key


def default_output_path(mp_id: str, out_dir: str) -> str:
    """默认文件名与 data_sample 中 mp10198.cif 风格一致（无连字符）。"""
    digits = mp_id.split("-", 1)[1]
    return os.path.join(out_dir, f"mp{digits}.cif")


def save_structure_cif(structure, out_path: str) -> None:
    from pymatgen.io.cif import CifWriter

    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    cif_text = str(CifWriter(structure, symprec=0.01))
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(cif_text)


def fetch_summary_by_id(mp_id: str, api_key: str):
    """返回 (mp_id, structure, formation_energy_per_atom | None)。"""
    try:
        from mp_api.client import MPRester
    except ImportError as e:
        raise RuntimeError("未安装 mp-api。请运行: pip install mp-api") from e

    mp_id = normalize_mp_id(mp_id)
    with MPRester(api_key) as mpr:
        structure = mpr.get_structure_by_material_id(mp_id)
        fe = None
        try:
            docs = mpr.materials.summary.search(
                material_ids=[mp_id],
                fields=["formation_energy_per_atom"],
            )
            if docs and docs[0].formation_energy_per_atom is not None:
                fe = float(docs[0].formation_energy_per_atom)
        except Exception:  # noqa: BLE001
            pass
        return mp_id, structure, fe


def fetch_structure_by_id(mp_id: str, api_key: str):
    mp_id, structure, _ = fetch_summary_by_id(mp_id, api_key)
    return mp_id, structure


def _doc_to_hit(doc) -> MPMaterialHit:
    symmetry = getattr(doc, "symmetry", None)
    space_group = getattr(symmetry, "symbol", "?") if symmetry else "?"
    return MPMaterialHit(
        material_id=doc.material_id,
        formula_pretty=getattr(doc, "formula_pretty", "?"),
        space_group=space_group,
        energy_above_hull=getattr(doc, "energy_above_hull", None),
        is_stable=getattr(doc, "is_stable", None),
        formation_energy_per_atom=getattr(doc, "formation_energy_per_atom", None),
    )


def search_by_formula(formula: str, api_key: str, limit: int = 10) -> list[MPMaterialHit]:
    try:
        from mp_api.client import MPRester
    except ImportError as e:
        raise RuntimeError("未安装 mp-api。请运行: pip install mp-api") from e

    formula = normalize_formula(formula)
    with MPRester(api_key) as mpr:
        docs = mpr.materials.summary.search(
            formula=formula,
            fields=[
                "material_id",
                "formula_pretty",
                "symmetry",
                "energy_above_hull",
                "is_stable",
                "formation_energy_per_atom",
            ],
        )

    hits = [_doc_to_hit(doc) for doc in docs]

    def sort_key(hit: MPMaterialHit) -> tuple:
        stable_rank = 0 if hit.is_stable else 1
        hull = hit.energy_above_hull if hit.energy_above_hull is not None else 999.0
        return (stable_rank, hull, hit.material_id)

    hits.sort(key=sort_key)
    return hits[:limit]


def fetch_and_save_by_id(
    mp_id: str,
    api_key: str,
    out_dir: str = "./data_sample",
    output: str | None = None,
) -> tuple[str, str, Any, float | None]:
    mp_id, structure, formation_energy = fetch_summary_by_id(mp_id, api_key)
    out_path = output or default_output_path(mp_id, out_dir)
    save_structure_cif(structure, out_path)
    return mp_id, os.path.abspath(out_path), structure, formation_energy


def fetch_and_save_by_formula(
    formula: str,
    api_key: str,
    out_dir: str = "./data_sample",
    pick: int = 1,
) -> tuple[str, str, Any, list[MPMaterialHit], float | None]:
    hits = search_by_formula(formula, api_key)
    if not hits:
        raise RuntimeError(f"Materials Project 未找到化学式 {normalize_formula(formula)!r} 的结构")

    if pick < 1 or pick > len(hits):
        raise IndexError(f"序号 {pick} 无效，当前共 {len(hits)} 条候选")

    chosen = hits[pick - 1]
    mp_id, structure, formation_energy = fetch_summary_by_id(chosen.material_id, api_key)
    if formation_energy is None and chosen.formation_energy_per_atom is not None:
        formation_energy = float(chosen.formation_energy_per_atom)
    out_path = default_output_path(mp_id, out_dir)
    save_structure_cif(structure, out_path)
    return mp_id, os.path.abspath(out_path), structure, hits, formation_energy


def format_hits(hits: list[MPMaterialHit]) -> str:
    lines = ["Materials Project 候选（按稳定性 / energy above hull 排序）:"]
    for i, hit in enumerate(hits, start=1):
        stable = "stable" if hit.is_stable else "unstable"
        hull = "?" if hit.energy_above_hull is None else f"{hit.energy_above_hull:.4f}"
        lines.append(
            f"  [{i}] {hit.material_id}  {hit.formula_pretty}  "
            f"SG={hit.space_group}  hull={hull}  {stable}"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="从 Materials Project 下载结构并保存为 CIF")
    parser.add_argument("query", help="MP 材料 ID（mp-149）或化学式（Fe2O3）")
    parser.add_argument(
        "--formula",
        action="store_true",
        help="将 query 按化学式搜索（否则按 mp-id 处理）",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="仅列出化学式候选，不下载",
    )
    parser.add_argument(
        "--pick",
        type=int,
        default=1,
        help="化学式有多条时选择第几条（默认 1）",
    )
    parser.add_argument(
        "-o", "--output",
        help="输出 CIF 路径（仅 mp-id 模式）",
    )
    parser.add_argument(
        "--out-dir",
        default="./data_sample",
        help="未指定 -o 时的输出目录（默认: ./data_sample）",
    )
    parser.add_argument(
        "--api-key",
        default=os.environ.get("MP_API_KEY", ""),
        help="MP API Key（默认读环境变量 MP_API_KEY）",
    )
    args = parser.parse_args()

    api_key = require_api_key(args.api_key)
    by_formula = args.formula or not is_mp_id(args.query)

    if by_formula:
        hits = search_by_formula(args.query, api_key)
        if not hits:
            print(f"未找到化学式 {args.query!r}", file=sys.stderr)
            sys.exit(1)
        print(format_hits(hits))
        if args.list:
            return
        mp_id, out_path, structure, _, _ = fetch_and_save_by_formula(
            args.query, api_key, out_dir=args.out_dir, pick=args.pick
        )
    else:
        mp_id, out_path, structure, _ = fetch_and_save_by_id(
            args.query, api_key, out_dir=args.out_dir, output=args.output
        )

    print(f"\nFetched: {mp_id}")
    print(f"Saved: {out_path}")
    print(f"Formula: {structure.composition.reduced_formula}")
    print(f"Space group: {structure.get_space_group_info()[0]}")


if __name__ == "__main__":
    main()
