"""给定熔点，反推氧化物组分（Chu et al., Adv. Funct. Mater. 2026 Eq.8）。

优先返回论文 Table 1/2 的立方氧化物；不足时用 Shannon 半径生成
岩盐 MO、萤石 MO2、方铁锰矿 M2O3 候选，再按 |Tm−目标| 排序。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict

from oxide_melting import phillips_ionicity, solve_melting_temperature_k

# 论文 Table 1：简单立方氧化物（d, Nb, fi 用原文，Tm 为文献首值）
TABLE1 = [
    ("Pr2O3", "bixbyite", 2.428, 0.134, 0.923, 2456),
    ("Nd2O3", "bixbyite", 2.405, 0.138, 0.961, 2506),
    ("Ce2O3", "bixbyite", 2.398, 0.140, 0.841, 2523),
    ("La2O3", "bixbyite", 2.455, 0.130, 0.923, 2588),
    ("Gd2O3", "bixbyite", 2.332, 0.152, 0.870, 2603),
    ("Sm2O3", "bixbyite", 2.365, 0.145, 0.901, 2608),
    ("Tm2O3", "bixbyite", 2.260, 0.167, 0.851, 2614),
    ("Er2O3", "bixbyite", 2.270, 0.164, 0.858, 2617),
    ("Yb2O3", "bixbyite", 2.291, 0.158, 0.900, 2628),
    ("Dy2O3", "bixbyite", 2.297, 0.158, 0.901, 2681),
    ("Tb2O3", "bixbyite", 2.316, 0.155, 0.901, 2683),
    ("Ho2O3", "bixbyite", 2.283, 0.161, 0.858, 2688),
    ("Y2O3", "bixbyite", 2.294, 0.159, 0.843, 2698),
    ("SrO", "rocksalt", 2.602, 0.170, 0.928, 2703),
    ("Lu2O3", "bixbyite", 2.230, 0.173, 0.901, 2723),
    ("Sc2O3", "bixbyite", 2.136, 0.197, 0.901, 2758),
    ("CaO", "rocksalt", 2.419, 0.212, 0.916, 2845),
    ("CeO2", "fluorite", 2.365, 0.196, 0.846, 2873),
    ("ZrO2", "fluorite", 2.216, 0.239, 0.842, 2988),
    ("HfO2", "fluorite", 2.197, 0.245, 0.850, 3085),
    ("MgO", "rocksalt", 2.124, 0.313, 0.839, 3125),
]

# 论文 Table 2：复杂立方氧化物（用原文 T_cal）
TABLE2 = [
    ("La2Zr2O7", "pyrochlore", 2746, 2723),
    ("La2Hf2O7", "pyrochlore", 2759, 2648),
    ("BaZrO3", "perovskite", 2849, 2779),
    ("Gd2Zr2O7", "pyrochlore", 2794, 2836),
    ("Gd2Hf2O7", "pyrochlore", 2809, 2892),
    ("BaHfO3", "perovskite", 2874, 2893),
    ("SrZrO3", "perovskite", 2897, 2919),
    ("SrHfO3", "perovskite", 2911, 3003),
]

# Shannon 生成：非放射性金属，避开 Table 1 已有化学式
# 只生成熔化前常取该立方原型的氧化物；TiO2/Al2O3 等非立方熔化相不外推
ROCKSALT_M2 = ["Mg", "Ca", "Sr", "Ba", "Mn", "Fe", "Co", "Ni", "Cd", "Eu"]
FLUORITE_M4 = ["Zr", "Hf", "Ce"]
BIXBYITE_M3 = [
    "Sc", "Y", "In", "La", "Ce", "Pr", "Nd", "Sm", "Eu",
    "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu",
]
R_O = 1.40  # Å, O2- CN6


@dataclass(frozen=True)
class InverseHit:
    formula: str
    tm_pred_k: float
    tm_exp_k: float | None
    delta_k: float
    prototype: str
    source: str
    bond_length_a: float | None
    bond_density_a3: float | None
    phillips_ionicity: float | None
    note: str = ""
    constraint_species: tuple[str, ...] = ()


_ANION_SKIP = {"H", "N", "O", "F", "Cl", "Br", "He", "Ne", "Ar", "Kr", "Xe"}


def formula_constraint_species(formula: str) -> list[str]:
    """从化学式取出可钉在 SCIGEN 晶格上的金属/准金属（不含氧）。"""
    from pymatgen.core import Composition

    try:
        comp = Composition(formula)
    except Exception as e:
        raise ValueError(f"无法解析化学式「{formula}」") from e
    metals: list[str] = []
    for el in comp.elements:
        if el.symbol in _ANION_SKIP:
            continue
        if el.is_metal or el.is_metalloid:
            if el.symbol not in metals:
                metals.append(el.symbol)
    if not metals:
        raise ValueError(f"「{formula}」中没有可用于 SCIGEN 约束的金属/准金属")
    return metals


def melting_loop_plan(
    formula: str,
    target_k: float | None = None,
    num_materials: int = 2,
) -> dict:
    from pymatgen.core import Composition

    metals = formula_constraint_species(formula)
    n = max(1, min(int(num_materials or 2), 4))
    comp = Composition(formula)
    n_atoms = int(round(sum(comp.as_dict().values())))
    if n_atoms < 2:
        raise ValueError(f"「{formula}」原子数过少，无法做含氧闭环生成")
    if n_atoms > 20:
        raise ValueError(f"「{formula}」有 {n_atoms} 个原子，超过 mp_20 上限 20")
    has_o = "O" in comp.as_dict()
    from oxide_prototype import infer_prototype

    try:
        proto = infer_prototype(formula)
    except Exception:
        proto = None
    return {
        "formula": formula,
        "metals": metals,
        "known_species": metals,
        "sc": "prototype",
        "prototype": proto,
        "num_materials": n,
        "target_k": float(target_k) if target_k is not None else None,
        "composition": formula,
        "pin_atom_types": True,
        "bond_species": "O" if has_o else None,
        "natm_range": [n_atoms, n_atoms],
        "n_atoms": n_atoms,
        "hint": (
            "按 SQS 氧化物原型装饰（岩盐/萤石/方铁锰矿/钙钛矿/焦绿石）出 CIF，"
            "再按真实结构用 Chu 正演 Tm。不走 SCIGEN 方形扩散。"
        ),
    }


def _en(symbol: str) -> float | None:
    from pymatgen.core import Element

    chi = Element(symbol).X
    return float(chi) if chi is not None else None


def _shannon_d(symbol: str, oxi: int, cn: str) -> float | None:
    from pymatgen.core.periodic_table import Species

    try:
        spec = Species(symbol, oxi)
        r = spec.get_shannon_radius(cn)
        if r is None:
            r = spec.ionic_radius
        if r is None:
            return None
        return float(r) + R_O
    except Exception:
        return None


def _paper_hits() -> list[InverseHit]:
    hits: list[InverseHit] = []
    for formula, proto, d, nb, fi, t_exp in TABLE1:
        try:
            t_pred = solve_melting_temperature_k(d, nb, fi)
        except Exception:
            continue
        hits.append(
            InverseHit(
                formula=formula,
                tm_pred_k=t_pred,
                tm_exp_k=float(t_exp),
                delta_k=0.0,
                prototype=proto,
                source="chu2026_table1",
                bond_length_a=d,
                bond_density_a3=nb,
                phillips_ionicity=fi,
                note="论文 Table 1，d/Nb/fi 为原文参数",
            )
        )
    for formula, proto, t_cal, t_exp in TABLE2:
        hits.append(
            InverseHit(
                formula=formula,
                tm_pred_k=float(t_cal),
                tm_exp_k=float(t_exp),
                delta_k=0.0,
                prototype=proto,
                source="chu2026_table2",
                bond_length_a=None,
                bond_density_a3=None,
                phillips_ionicity=None,
                note="论文 Table 2 复杂立方氧化物（几何平均 Tm）",
            )
        )
    return hits


def _generated_binaries(existing: set[str]) -> list[InverseHit]:
    hits: list[InverseHit] = []
    chi_o = _en("O")
    if chi_o is None:
        return hits

    specs = [
        (ROCKSALT_M2, 2, "VI", "MO", "rocksalt", lambda d: 3.0 / (d ** 3)),
        (FLUORITE_M4, 4, "VIII", "MO2", "fluorite", lambda d: 32.0 / ((4.0 * d / math.sqrt(3.0)) ** 3)),
        (BIXBYITE_M3, 3, "VI", "M2O3", "bixbyite", lambda d: 1.92 / (d ** 3)),
    ]
    for symbols, oxi, cn, stoich, proto, nb_fn in specs:
        for sym in symbols:
            chi_m = _en(sym)
            if chi_m is None:
                continue
            d = _shannon_d(sym, oxi, cn)
            if d is None or d < 1.6 or d > 3.2:
                continue
            try:
                nb = float(nb_fn(d))
                fi = phillips_ionicity(chi_m, chi_o)
                t_pred = solve_melting_temperature_k(d, nb, fi)
            except Exception:
                continue
            formula = {"MO": f"{sym}O", "MO2": f"{sym}O2", "M2O3": f"{sym}2O3"}[stoich]
            if formula in existing:
                continue
            hits.append(
                InverseHit(
                    formula=formula,
                    tm_pred_k=t_pred,
                    tm_exp_k=None,
                    delta_k=0.0,
                    prototype=proto,
                    source="shannon_eq8",
                    bond_length_a=d,
                    bond_density_a3=nb,
                    phillips_ionicity=fi,
                    note="Shannon 半径 + 立方原型 Nb + Eq.8，未经论文标定",
                )
            )
            existing.add(formula)
    return hits


def recommend_oxides(
    tm_k: float,
    topn: int = 12,
    window_k: float | None = None,
) -> dict:
    if tm_k < 800 or tm_k > 6000:
        raise ValueError("目标熔点须在 800–6000 K")

    paper = _paper_hits()
    existing = {h.formula for h in paper}
    generated = _generated_binaries(existing)
    pool = paper + generated

    ranked: list[InverseHit] = []
    for h in pool:
        delta = abs(h.tm_pred_k - tm_k)
        if window_k is not None and delta > window_k:
            continue
        try:
            species = tuple(formula_constraint_species(h.formula))
        except Exception:
            species = ()
        ranked.append(
            InverseHit(
                formula=h.formula,
                tm_pred_k=h.tm_pred_k,
                tm_exp_k=h.tm_exp_k,
                delta_k=delta,
                prototype=h.prototype,
                source=h.source,
                bond_length_a=h.bond_length_a,
                bond_density_a3=h.bond_density_a3,
                phillips_ionicity=h.phillips_ionicity,
                note=h.note,
                constraint_species=species,
            )
        )
    ranked.sort(key=lambda x: (x.delta_k, -x.tm_pred_k))
    hits = ranked[: max(1, min(topn, 40))]

    max_paper = max((h.tm_pred_k for h in paper), default=None)
    hint = (
        "Chu et al. 2026 Eq.8：更高 Nb、更短 d、更低离子性 → 更高 Tm。"
        "点选化学式可加载；点「原型生成」按 SQS 氧化物原型出 CIF 并用 Chu 回算。"
    )
    if max_paper is not None and tm_k > max_paper + 20:
        hint += (
            f" 目标高于论文标定最高值（MgO 计算约 {max_paper:.0f} K）；"
            "结果偏外推，只作组分线索。"
        )

    return {
        "target_k": float(tm_k),
        "target_c": float(tm_k - 273.15),
        "hint": hint,
        "hits": [
            {**asdict(h), "constraint_species": list(h.constraint_species)}
            for h in hits
        ],
    }


def parse_melting_target(raw: str, unit: str = "K") -> float:
    """解析 '3125' / '3125K' / '2852C' / '2852°C'。"""
    import re

    s = (raw or "").strip().replace(" ", "").replace("℃", "C").replace("°", "")
    if not s:
        raise ValueError("请输入目标熔点")
    m = re.fullmatch(r"([+-]?\d+(?:\.\d+)?)([KkCc])?", s)
    if not m:
        raise ValueError("熔点格式如 3125、3125K、2852C")
    val = float(m.group(1))
    suffix = (m.group(2) or unit or "K").upper()
    if suffix == "C":
        val = val + 273.15
    return val
