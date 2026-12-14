"""按 SQS_MACE 的氧化物原型装饰出 CIF，供熔点闭环使用。

几何来自 SQS_MACE：
- 萤石常规胞 ``fluorite_conventional``（he_ceramic_fluorite_sqs.py）
- C 型 / 方铁锰矿 Ia-3（he_ceramic_mp_endmembers.c_type_re2o3）
- 焦绿石 Fd-3m（a2b2o7_hafnate.pyrochlore_conventional）
岩盐、钙钛矿按同一思路用立方常规胞，不经 SCIGEN 扩散。
"""
from __future__ import annotations

import math
from io import StringIO

from pymatgen.core import Composition, Lattice, Structure
from pymatgen.io.cif import CifWriter

from oxide_inverse import TABLE1, TABLE2, _shannon_d, formula_constraint_species
from oxide_melting import evaluate_structure_melting

# SQS_MACE he_ceramic_mp_endmembers.py
_A_Y2O3 = 10.607
_D_Y2O3 = 2.294  # Chu Table 1
# SQS_MACE a2b2o7_hafnate.py：Fd-3m origin 1，48f x≈0.33
# Origin-1 48f x = origin-2 x - 1/8. Literature origin-2 x is 0.33.
_X_48F = 0.330 - 0.125
_R_O_CN4 = 1.38
_R_O_CN6 = 1.40

_FLUORITE_B = {"Zr", "Hf", "Ce", "Th", "U"}
_PEROVSKITE_B = {"Zr", "Hf", "Ti", "Sn", "Ce"}
_PYRO_B = {"Zr", "Hf", "Sn", "Ti"}


def _reduced(formula: str) -> str:
    return Composition(formula).reduced_formula


def _table_hit(formula: str) -> tuple[str | None, float | None]:
    rf = _reduced(formula)
    for f, proto, d, _nb, _fi, _t in TABLE1:
        if _reduced(f) == rf:
            return proto, float(d)
    for f, proto, _t_cal, _t_exp in TABLE2:
        if _reduced(f) == rf:
            return proto, None
    return None, None


def infer_prototype(formula: str) -> str:
    proto, _d = _table_hit(formula)
    if proto:
        return proto
    comp = Composition(formula)
    metals = [el for el in comp.elements if el.symbol != "O"]
    if "O" not in comp:
        raise ValueError(f"「{formula}」不是氧化物，无法做原型装饰")
    o = float(comp["O"])
    if len(metals) == 1:
        m = float(comp[metals[0]])
        ratio = o / m
        if abs(ratio - 1.0) < 0.08:
            return "rocksalt"
        if abs(ratio - 2.0) < 0.08:
            return "fluorite"
        if abs(ratio - 1.5) < 0.08:
            return "bixbyite"
    if len(metals) == 2:
        n_cat = sum(float(comp[el]) for el in metals)
        ratio = o / n_cat
        if abs(ratio - 1.75) < 0.08:
            return "pyrochlore"
        if abs(ratio - 1.5) < 0.08:
            return "perovskite"
    raise ValueError(f"无法从「{formula}」判断氧化物原型（岩盐/萤石/方铁锰矿/钙钛矿/焦绿石）")


def _metals(formula: str) -> list[str]:
    return formula_constraint_species(formula)


def _mean_d(formula: str, prototype: str, bond_length_a: float | None) -> float:
    if bond_length_a is not None and 1.5 <= float(bond_length_a) <= 3.5:
        return float(bond_length_a)
    _p, d_tab = _table_hit(formula)
    if d_tab is not None:
        return d_tab
    metals = _metals(formula)
    proto = prototype
    specs = []
    if proto == "rocksalt" and len(metals) == 1:
        specs = [(metals[0], 2, "VI")]
    elif proto == "fluorite" and len(metals) == 1:
        specs = [(metals[0], 4, "VIII")]
    elif proto == "bixbyite" and len(metals) == 1:
        specs = [(metals[0], 3, "VI")]
    elif proto in ("perovskite", "pyrochlore") and len(metals) >= 2:
        b = _pick_b(metals, proto)
        oxi, cn = (4, "VI") if proto == "perovskite" else (4, "VIII")
        specs = [(b, oxi, cn)]
    else:
        specs = [(metals[0], 3, "VI")]
    vals = []
    for sym, oxi, cn in specs:
        d = _shannon_d(sym, oxi, cn)
        if d is not None:
            vals.append(d)
    if not vals:
        raise ValueError(f"「{formula}」缺少 Shannon/Chu 键长，无法定格子")
    return float(sum(vals) / len(vals))


def _pick_b(metals: list[str], prototype: str) -> str:
    pool = _PYRO_B if prototype == "pyrochlore" else _PEROVSKITE_B
    for m in metals:
        if m in pool:
            return m
    return metals[-1]


def _pick_a(metals: list[str], b: str) -> str:
    rest = [m for m in metals if m != b]
    if not rest:
        raise ValueError("钙钛矿/焦绿石需要两种金属")
    return rest[0]


def rocksalt_conventional(metal: str, d: float) -> Structure:
    """Fm-3m 岩盐，a = 2d（M–O 沿 <100>）。"""
    a = 2.0 * d
    lattice = Lattice.cubic(a)
    species = [metal, metal, metal, metal, "O", "O", "O", "O"]
    frac = [
        [0.0, 0.0, 0.0],
        [0.5, 0.5, 0.0],
        [0.5, 0.0, 0.5],
        [0.0, 0.5, 0.5],
        [0.5, 0.0, 0.0],
        [0.0, 0.5, 0.0],
        [0.0, 0.0, 0.5],
        [0.5, 0.5, 0.5],
    ]
    return Structure(lattice, species, frac)


def fluorite_conventional(cation: str, d: float) -> Structure:
    """Fm-3m 萤石常规胞：4 阳离子 FCC + 8 氧。a = 4d/√3（与 SQS vegard_a 一致）。"""
    a = (4.0 / math.sqrt(3.0)) * d
    lattice = Lattice.cubic(a)
    species = [cation] * 4 + ["O"] * 8
    frac = [
        [0.0, 0.0, 0.0],
        [0.5, 0.5, 0.0],
        [0.5, 0.0, 0.5],
        [0.0, 0.5, 0.5],
        [0.25, 0.25, 0.25],
        [0.75, 0.75, 0.25],
        [0.75, 0.25, 0.75],
        [0.25, 0.75, 0.75],
        [0.75, 0.75, 0.75],
        [0.25, 0.25, 0.75],
        [0.25, 0.75, 0.25],
        [0.75, 0.25, 0.25],
    ]
    return Structure(lattice, species, frac)


def bixbyite_conventional(metal: str, d: float) -> Structure:
    """Ia-3 方铁锰矿，Wyckoff 与 SQS C-Y2O3 相同，边长按 d 相对 Y2O3 缩放。"""
    a = _A_Y2O3 * (d / _D_Y2O3)
    return Structure.from_spacegroup(
        206,
        Lattice.cubic(a),
        [metal, metal, "O"],
        [
            [0.25, 0.25, 0.25],
            [0.9679, 0.0, 0.25],
            [0.3907, 0.1524, 0.3796],
        ],
    )


def perovskite_conventional(a_ion: str, b_ion: str, d: float) -> Structure:
    """Pm-3m，B–O 八面体，a = 2d。"""
    a = 2.0 * d
    lattice = Lattice.cubic(a)
    species = [a_ion, b_ion, "O", "O", "O"]
    frac = [
        [0.0, 0.0, 0.0],
        [0.5, 0.5, 0.5],
        [0.5, 0.5, 0.0],
        [0.5, 0.0, 0.5],
        [0.0, 0.5, 0.5],
    ]
    return Structure(lattice, species, frac)


def pyrochlore_conventional(a_ion: str, b_ion: str, d: float) -> Structure:
    """Fd-3m A2B2O7 常规胞（SQS_MACE a2b2o7_hafnate.py）。a ≈ 8d/√3。"""
    a = (8.0 / math.sqrt(3.0)) * d
    st = Structure.from_spacegroup(
        227,
        Lattice.cubic(a),
        [b_ion, a_ion, "O", "O"],
        [
            [0.125, 0.125, 0.125],
            [0.625, 0.625, 0.625],
            [_X_48F, 0.0, 0.0],
            [0.5, 0.5, 0.5],
        ],
    )
    n_a = sum(1 for s in st if s.specie.symbol == a_ion)
    n_b = sum(1 for s in st if s.specie.symbol == b_ion)
    n_o = sum(1 for s in st if s.specie.symbol == "O")
    if (n_a, n_b, n_o) != (16, 16, 56):
        raise RuntimeError(f"Fd-3m A2B2O7 应为 16+16+56，得到 {n_a}+{n_b}+{n_o}")
    return st


def build_prototype_structure(
    formula: str,
    prototype: str | None = None,
    bond_length_a: float | None = None,
) -> tuple[Structure, dict]:
    proto = (prototype or infer_prototype(formula)).strip().lower()
    aliases = {
        "c-type": "bixbyite",
        "ctype": "bixbyite",
        "ia-3": "bixbyite",
        "fm-3m": "fluorite",
        "rock-salt": "rocksalt",
        "naCl": "rocksalt",
        "nacl": "rocksalt",
    }
    proto = aliases.get(proto, proto)
    d = _mean_d(formula, proto, bond_length_a)
    metals = _metals(formula)
    if proto == "rocksalt":
        if len(metals) != 1:
            raise ValueError("岩盐原型需要单一金属，如 MgO")
        structure = rocksalt_conventional(metals[0], d)
        decoration = "rocksalt_Fm-3m"
    elif proto == "fluorite":
        if len(metals) != 1:
            raise ValueError("萤石端元原型需要单一金属，如 HfO2；高熵请走 SQS_MACE 原仓库")
        structure = fluorite_conventional(metals[0], d)
        decoration = "fluorite_Fm-3m"
    elif proto == "bixbyite":
        if len(metals) != 1:
            raise ValueError("方铁锰矿端元需要单一金属，如 Y2O3")
        structure = bixbyite_conventional(metals[0], d)
        decoration = "bixbyite_Ia-3"
    elif proto == "perovskite":
        b = _pick_b(metals, "perovskite")
        a_ion = _pick_a(metals, b)
        structure = perovskite_conventional(a_ion, b, d)
        decoration = "perovskite_Pm-3m"
    elif proto == "pyrochlore":
        b = _pick_b(metals, "pyrochlore")
        a_ion = _pick_a(metals, b)
        structure = pyrochlore_conventional(a_ion, b, d)
        decoration = "pyrochlore_Fd-3m"
    else:
        raise ValueError(f"不支持的原型「{prototype}」")

    # 不要 refine/symprec，否则岩盐常规胞会被收成菱方原胞，Chu 立方判据失败
    cif = str(CifWriter(structure, refine_struct=False))
    try:
        sg = structure.get_space_group_info()[0]
    except Exception:
        sg = None
    info = {
        "formula": structure.composition.reduced_formula,
        "prototype": proto,
        "decoration": decoration,
        "bond_length_a": d,
        "a_init_A": float(structure.lattice.a),
        "n_atoms": len(structure),
        "space_group": sg,
        "cif_content": cif,
        "hint": (
            f"SQS 风格{decoration}常规胞，d={d:.3f} Å，未做 MACE 弛豫。"
            "Chu 正演按此 CIF 的 M–O 键。"
        ),
    }
    return structure, info


def melting_prototype_loop(
    formula: str,
    prototype: str | None = None,
    bond_length_a: float | None = None,
    target_k: float | None = None,
    window_k: float = 250.0,
) -> dict:
    structure, info = build_prototype_structure(
        formula, prototype=prototype, bond_length_a=bond_length_a
    )
    ev = evaluate_structure_melting(
        structure,
        target_k=target_k,
        window_k=window_k,
        oxide_only=True,
    )
    row = {
        "index": 1,
        "filename": f"{info['decoration']}.cif",
        "jobId": f"proto-{info['formula']}",
        "prototype": info["prototype"],
        "decoration": info["decoration"],
        "a_init_A": info["a_init_A"],
        "cif_content": info["cif_content"],
        "n_atoms": info["n_atoms"],
        **ev,
    }
    n_keep = 1 if row.get("keep") else 0
    return {
        "ok": True,
        "mode": "prototype",
        "formula": info["formula"],
        "prototype": info["prototype"],
        "hint": info["hint"],
        "target_k": target_k,
        "window_k": window_k,
        "n_keep": n_keep,
        "n_total": 1,
        "structures": [row],
    }
