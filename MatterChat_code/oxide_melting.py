"""金属氧化物熔点：Chu et al. Adv. Funct. Mater. 2026 半经验集体键断裂模型。"""
from __future__ import annotations

import logging
import math
import os
from dataclasses import dataclass

from pymatgen.core import Element

log = logging.getLogger("matterchat-melting")

K_B_EV = 8.617333262e-5  # Boltzmann constant, eV/K
# Eq. (8): ln(k_B T_m) = 5.25·N_b·d^(-2.5)·exp(-1.191·f_i) / (k_B T_m) - 1.63
_EQ_A = 5.25
_EQ_B = -1.191
_MAX_ME_O_A = 2.6  # Å, typical upper bound for M–O nearest-neighbor bonds


@dataclass(frozen=True)
class OxideMeltingResult:
    melting_point_k: float
    melting_point_c: float
    bond_length_a: float
    bond_density_a3: float
    phillips_ionicity: float
    n_bonds: int
    volume_a3: float
    is_cubic: bool
    is_oxide: bool
    formula: str
    disclaimer_zh: str
    disclaimer_en: str
    method: str = "chu2026"


def melting_enabled() -> bool:
    return os.environ.get("MATTERCHAT_MELTING_ENABLED", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def phillips_ionicity(chi_a: float, chi_b: float) -> float:
    """Phillips 键离子性（Pauling 电负性差）。"""
    return 1.0 - math.exp(-0.291 * (chi_a - chi_b) ** 2)


def _pauling_en(symbol: str) -> float:
    el = Element(symbol)
    chi = el.X
    if chi is None:
        raise ValueError(f"元素 {symbol} 缺少 Pauling 电负性，无法计算 Phillips 离子性")
    return float(chi)


def is_cubic_lattice(structure, tol: float = 0.05) -> bool:
    lat = structure.lattice
    a, b, c = lat.abc
    alpha, beta, gamma = lat.angles
    if a <= 0 or b <= 0 or c <= 0:
        return False
    lengths_ok = abs(a - b) / a <= tol and abs(b - c) / b <= tol
    angles_ok = abs(alpha - 90) <= 1.0 and abs(beta - 90) <= 1.0 and abs(gamma - 90) <= 1.0
    return lengths_ok and angles_ok


def _is_oxygen(site) -> bool:
    return site.specie.symbol == "O"


def _is_metal_cation(site) -> bool:
    sym = site.specie.symbol
    if sym in ("O", "H", "He", "Ne", "Ar", "Kr", "Xe"):
        return False
    el = Element(sym)
    return bool(el.is_metal or el.is_metalloid)


def extract_me_o_bonds(structure) -> list[tuple[float, str, str]]:
    """返回 [(距离 Å, 金属符号, O)]；用 get_neighbors 处理周期性镜像。"""
    bonds: list[tuple[float, str, str]] = []
    cutoff = _MAX_ME_O_A + 0.5

    for i, site in enumerate(structure):
        if not _is_metal_cation(site):
            continue
        for nn in structure.get_neighbors(site, cutoff):
            if nn.specie.symbol != "O":
                continue
            dist = float(site.distance(nn))
            if dist <= _MAX_ME_O_A:
                bonds.append((dist, site.specie.symbol, "O"))
    return bonds


def compute_bond_parameters(structure) -> tuple[float, float, float, int, float]:
    bonds = extract_me_o_bonds(structure)
    if not bonds:
        raise ValueError(
            f"结构中未找到金属–氧键（距离 ≤ {_MAX_ME_O_A:.1f} Å），无法估算氧化物熔点"
        )

    volume = float(structure.volume)
    if volume <= 0:
        raise ValueError("晶胞体积无效")

    lengths = [b[0] for b in bonds]
    ionicities = [phillips_ionicity(_pauling_en(b[1]), _pauling_en("O")) for b in bonds]

    d_avg = sum(lengths) / len(lengths)
    fi_avg = sum(ionicities) / len(ionicities)
    n_b = len(bonds) / volume
    return d_avg, n_b, fi_avg, len(bonds), volume


def _melting_constant(d: float, n_b: float, fi: float) -> float:
    if d <= 0 or n_b <= 0:
        raise ValueError("键长或键密度非正")
    return _EQ_A * n_b * (d ** -2.5) * math.exp(_EQ_B * fi)


def solve_melting_temperature_k(
    d: float,
    n_b: float,
    fi: float,
    *,
    t_min: float = 300.0,
    t_max: float = 12000.0,
) -> float:
    """数值求解 Chu et al. Eq. (8) 得到 T_m (K)。"""
    c = _melting_constant(d, n_b, fi)

    def residual(temp_k: float) -> float:
        x = K_B_EV * temp_k
        if x <= 0:
            return float("inf")
        return math.log(x) + 1.63 - c / x

    lo, hi = t_min, t_max
    f_lo, f_hi = residual(lo), residual(hi)
    if f_lo * f_hi > 0:
        for _ in range(24):
            hi *= 1.4
            f_hi = residual(hi)
            if f_lo * f_hi <= 0:
                break
        else:
            raise ValueError("无法在合理温区 bracket 熔点方程根")

    for _ in range(100):
        mid = (lo + hi) / 2.0
        if residual(mid) <= 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def predict_oxide_melting(structure) -> OxideMeltingResult:
    comp = structure.composition
    formula = comp.reduced_formula
    has_o = any(el.symbol == "O" for el in comp.elements)
    has_metal = any(el.is_metal or el.is_metalloid for el in comp.elements)

    d_avg, n_b, fi_avg, n_bonds, volume = compute_bond_parameters(structure)
    tm_k = solve_melting_temperature_k(d_avg, n_b, fi_avg)
    tm_c = tm_k - 273.15
    cubic = is_cubic_lattice(structure)

    caveats_zh: list[str] = []
    caveats_en: list[str] = []
    if not has_o or not has_metal:
        caveats_zh.append("组成可能不是典型金属氧化物")
        caveats_en.append("composition may not be a typical metal oxide")
    if not cubic:
        caveats_zh.append("非立方晶系，模型在 23 种立方简单氧化物上标定，结果仅供参考")
        caveats_en.append("non-cubic lattice; model calibrated on cubic oxides only")

    base_zh = (
        "半经验模型（Chu et al., Adv. Funct. Mater. 2026）；"
        "基于 M–O 键长 d、键密度 N_b 与 Phillips 离子性 f_i 求解 Eq.(8)。"
        "典型平均误差约 2.4%（立方简单氧化物）。"
    )
    base_en = (
        "Semi-empirical model (Chu et al., Adv. Funct. Mater. 2026); "
        "Eq.(8) from M–O bond length d, bond density N_b, Phillips ionicity f_i. "
        "Mean error ~2.4% on cubic simple oxides."
    )
    if caveats_zh:
        base_zh += " 注意：" + "；".join(caveats_zh) + "。"
        base_en += " Note: " + "; ".join(caveats_en) + "."

    return OxideMeltingResult(
        melting_point_k=tm_k,
        melting_point_c=tm_c,
        bond_length_a=d_avg,
        bond_density_a3=n_b,
        phillips_ionicity=fi_avg,
        n_bonds=n_bonds,
        volume_a3=volume,
        is_cubic=cubic,
        is_oxide=has_o and has_metal,
        formula=formula,
        disclaimer_zh=base_zh,
        disclaimer_en=base_en,
    )


_SKIP_ELEMENT_TM = {"H", "N", "O", "F", "Cl", "Br", "He", "Ne", "Ar", "Kr", "Xe"}


def predict_composition_melting(structure) -> OxideMeltingResult:
    """摩尔分数加权的元素熔点，非氧化物或找不到 M–O 键时的数量级兜底。"""
    formula = structure.composition.reduced_formula
    items = list(structure.composition.items())
    has_heavy = any(el.symbol not in _SKIP_ELEMENT_TM for el, _amt in items)
    total = 0.0
    weight = 0.0
    missing: list[str] = []
    used: list[str] = []
    skipped: list[str] = []
    for el, amt in items:
        if has_heavy and el.symbol in _SKIP_ELEMENT_TM:
            skipped.append(el.symbol)
            continue
        tm = getattr(el, "melting_point", None)
        if tm is None or float(tm) <= 0:
            missing.append(el.symbol)
            continue
        total += float(amt) * float(tm)
        weight += float(amt)
        used.append(f"{el.symbol}:{float(tm):.0f} K")
    if weight <= 0:
        raise ValueError("组成元素缺少熔点数据，无法估算")
    tm_k = total / weight
    miss_zh = f"；缺数据元素：{', '.join(missing)}" if missing else ""
    miss_en = f"; missing elemental Tm: {', '.join(missing)}" if missing else ""
    skip_zh = f"；未计入气体/低熔点非金属 {', '.join(skipped)}" if skipped else ""
    skip_en = f"; skipped volatile nonmetals {', '.join(skipped)}" if skipped else ""
    return OxideMeltingResult(
        melting_point_k=tm_k,
        melting_point_c=tm_k - 273.15,
        bond_length_a=0.0,
        bond_density_a3=0.0,
        phillips_ionicity=0.0,
        n_bonds=0,
        volume_a3=float(structure.volume),
        is_cubic=is_cubic_lattice(structure),
        is_oxide=False,
        formula=formula,
        method="composition",
        disclaimer_zh=(
            "组成加权元素熔点（混合物规则），不是化合物实测熔点，只给数量级。"
            f"用到：{', '.join(used)}{miss_zh}{skip_zh}。"
        ),
        disclaimer_en=(
            "Mole-fraction weighted elemental melting points (rule of mixtures), "
            f"not a measured compound Tm. Used: {', '.join(used)}{miss_en}{skip_en}."
        ),
    )


def predict_melting(structure) -> OxideMeltingResult:
    """优先 Chu 氧化物模型；失败则回退组成加权元素熔点。"""
    try:
        return predict_oxide_melting(structure)
    except Exception as e:
        log.info("氧化物熔点模型不可用，改用组成加权: %s", e)
        result = predict_composition_melting(structure)
        extra_zh = f"氧化物模型未用（{e}）。"
        extra_en = f"Oxide model unused ({e})."
        return OxideMeltingResult(
            **{**result.__dict__, "disclaimer_zh": extra_zh + result.disclaimer_zh,
               "disclaimer_en": extra_en + " " + result.disclaimer_en},
        )


def evaluate_structure_melting(
    structure,
    target_k: float | None = None,
    window_k: float = 250.0,
    oxide_only: bool = True,
) -> dict:
    """按真实 CIF 正演 Chu Tm，并与目标熔点比较（闭环回算）。"""
    formula = structure.composition.reduced_formula
    elements = [el.symbol for el in structure.composition.elements]
    has_oxygen = "O" in elements
    try:
        space_group = structure.get_space_group_info()[0]
    except Exception:
        space_group = None

    out: dict = {
        "ok": True,
        "formula": formula,
        "space_group": space_group,
        "elements": elements,
        "has_oxygen": has_oxygen,
        "has_mo_bonds": False,
        "is_cubic": is_cubic_lattice(structure),
        "is_oxide": False,
        "method": None,
        "tm_pred_k": None,
        "tm_pred_c": None,
        "target_k": float(target_k) if target_k is not None else None,
        "delta_k": None,
        "keep": False,
        "window_k": float(window_k) if window_k is not None else None,
        "bond_length_a": None,
        "bond_density_a3": None,
        "phillips_ionicity": None,
        "n_bonds": None,
        "disclaimer_zh": "",
        "error": None,
    }

    try:
        result = predict_oxide_melting(structure)
    except Exception as e:
        if oxide_only:
            out["error"] = str(e)
            out["disclaimer_zh"] = f"Chu 正演未用：{e}"
            return out
        try:
            result = predict_composition_melting(structure)
        except Exception as e2:
            out["error"] = str(e2)
            out["disclaimer_zh"] = f"熔点估算失败：{e2}"
            return out

    delta = None
    if target_k is not None:
        delta = abs(float(result.melting_point_k) - float(target_k))
    keep = False
    if (
        result.method == "chu2026"
        and delta is not None
        and window_k is not None
        and delta <= float(window_k)
    ):
        keep = True

    out.update(
        {
            "has_mo_bonds": result.method == "chu2026" and result.n_bonds > 0,
            "is_cubic": result.is_cubic,
            "is_oxide": result.is_oxide,
            "method": result.method,
            "tm_pred_k": float(result.melting_point_k),
            "tm_pred_c": float(result.melting_point_c),
            "delta_k": delta,
            "keep": keep,
            "bond_length_a": float(result.bond_length_a) if result.n_bonds else None,
            "bond_density_a3": float(result.bond_density_a3) if result.n_bonds else None,
            "phillips_ionicity": float(result.phillips_ionicity) if result.n_bonds else None,
            "n_bonds": int(result.n_bonds) if result.n_bonds else None,
            "disclaimer_zh": result.disclaimer_zh,
        }
    )
    return out


def format_melting_answer(result: OxideMeltingResult, zh: bool = False) -> str:
    tm_k = f"{result.melting_point_k:.0f} K"
    tm_c = f"{result.melting_point_c:.0f} °C"
    d = f"{result.bond_length_a:.3f} Å"
    nb = f"{result.bond_density_a3:.3f} Å⁻³"
    fi = f"{result.phillips_ionicity:.3f}"

    if result.method == "composition":
        if zh:
            lines = [f"该材料（{result.formula}）估算熔点 T_m ≈ {tm_k}（{tm_c}）。"]
            note = result.disclaimer_zh
        else:
            lines = [f"Estimated melting point for {result.formula}: T_m ≈ {tm_k} ({tm_c})."]
            note = result.disclaimer_en
        return "\n".join(lines) + f"\n[{note}]"

    if zh:
        lines = [
            f"该材料（{result.formula}）估算熔点 T_m ≈ {tm_k}（{tm_c}）。",
            f"【参数】M–O 平均键长 d = {d}；键密度 N_b = {nb}；Phillips 离子性 f_i = {fi}（{result.n_bonds} 条 M–O 键 / {result.volume_a3:.2f} Å³）。",
        ]
        note = result.disclaimer_zh
    else:
        lines = [
            f"Estimated melting point for {result.formula}: T_m ≈ {tm_k} ({tm_c}).",
            f"[Params] avg M–O bond d = {d}; N_b = {nb}; Phillips ionicity f_i = {fi} ({result.n_bonds} M–O bonds / {result.volume_a3:.2f} Å³).",
        ]
        note = result.disclaimer_en
    return "\n".join(lines) + f"\n[{note}]"
