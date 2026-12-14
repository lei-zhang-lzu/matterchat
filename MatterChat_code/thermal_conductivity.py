"""晶格热导率半经验估算：Lindemann θ_D + Slack / Cahill–Pohl。

给出指定温度（默认 300 K）的数量级估计，不替代 DFT 或实验。
Slack 公式见 Morelli & Slack, High Thermal Conductivity Materials (2006)。
"""
from __future__ import annotations

import logging
import math
import os
from dataclasses import dataclass

from oxide_melting import predict_melting

log = logging.getLogger("matterchat-kappa")

K_B = 1.380649e-23  # J/K
HBAR = 1.054571817e-34  # J s
AMU_KG = 1.66053906660e-27
A_SLACK = 3.1e-6  # Morelli–Slack 预因子（M amu, δ Å, θ K → W/mK）
LINDEMANN_C = 137.0  # θ_D = C * sqrt(Tm/M) / V_a^{1/3}


@dataclass(frozen=True)
class ThermalConductivityResult:
    kappa_wm_k: float
    kappa_min_wm_k: float
    temp_k: float
    melting_point_k: float
    debye_k: float
    gruneisen: float
    n_primitive: int
    volume_per_atom_a3: float
    mean_mass_amu: float
    tm_method: str
    formula: str
    disclaimer_zh: str
    disclaimer_en: str


def kappa_enabled() -> bool:
    return os.environ.get("MATTERCHAT_KAPPA_ENABLED", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def _primitive_n_atoms(structure) -> int:
    try:
        from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

        prim = SpacegroupAnalyzer(structure, symprec=0.1).get_primitive_standard_structure()
        n = int(prim.num_sites)
        if n >= 1:
            return n
    except Exception:
        pass
    return max(1, int(structure.num_sites))


def _mean_mass_and_volume(structure) -> tuple[float, float]:
    n = max(1, int(structure.num_sites))
    mass = float(sum(site.specie.atomic_mass for site in structure)) / n
    vol = float(structure.volume) / n
    if mass <= 0 or vol <= 0:
        raise ValueError("平均原子质量或体积无效")
    return mass, vol


def _gruneisen(structure, tm_method: str) -> float:
    if tm_method == "chu2026":
        try:
            from oxide_melting import compute_bond_parameters

            _d, _nb, fi, _n, _v = compute_bond_parameters(structure)
            return max(1.2, min(2.3, 1.20 + 0.80 * float(fi)))
        except Exception:
            return 1.7
    metals = sum(1 for el in structure.composition.elements if el.is_metal)
    if metals == len(structure.composition.elements):
        return 2.0
    return 1.7


def estimate_thermal_conductivity(structure, temp_k: float = 300.0) -> ThermalConductivityResult:
    if temp_k <= 0:
        raise ValueError("温度必须为正")
    melting = predict_melting(structure)
    tm_k = float(melting.melting_point_k)
    if tm_k <= 1:
        raise ValueError("熔点过低，无法估算热导率")

    mass, vol_a = _mean_mass_and_volume(structure)
    n_prim = _primitive_n_atoms(structure)
    gamma = _gruneisen(structure, melting.method)
    theta_d = LINDEMANN_C * math.sqrt(tm_k / mass) / (vol_a ** (1.0 / 3.0))
    if theta_d <= 1:
        raise ValueError("Debye 温度异常")

    theta_a = theta_d / (n_prim ** (1.0 / 3.0))
    delta = vol_a ** (1.0 / 3.0)
    kappa = A_SLACK * mass * delta * (theta_a ** 3) / ((gamma ** 2) * (n_prim ** (2.0 / 3.0)) * temp_k)

    n_si = 1.0e30 / vol_a  # atoms / m^3
    v_m = theta_d * K_B / HBAR / ((6.0 * math.pi ** 2 * n_si) ** (1.0 / 3.0))
    kappa_min = ((math.pi / 6.0) ** (1.0 / 3.0)) * K_B * (n_si ** (2.0 / 3.0)) * v_m

    if kappa < kappa_min:
        kappa = kappa_min

    formula = structure.composition.reduced_formula
    return ThermalConductivityResult(
        kappa_wm_k=float(kappa),
        kappa_min_wm_k=float(kappa_min),
        temp_k=float(temp_k),
        melting_point_k=tm_k,
        debye_k=float(theta_d),
        gruneisen=float(gamma),
        n_primitive=n_prim,
        volume_per_atom_a3=vol_a,
        mean_mass_amu=mass,
        tm_method=melting.method,
        formula=formula,
        disclaimer_zh=(
            "半经验晶格热导：Lindemann θ_D + Slack（Morelli & Slack 2006），"
            "并给出 Cahill–Pohl 无定形下限 κ_min。"
            "未含电子热导，金属会明显偏低；复杂晶胞的 n 会压低 κ。"
            "只作数量级，不能代替实验或声子玻尔兹曼计算。"
        ),
        disclaimer_en=(
            "Semi-empirical lattice κ: Lindemann θ_D + Slack (Morelli & Slack 2006), "
            "plus Cahill–Pohl amorphous floor κ_min. "
            "Electronic κ omitted (metals underestimated). Order-of-magnitude only."
        ),
    )


def format_kappa_answer(result: ThermalConductivityResult, zh: bool = False) -> str:
    k = f"{result.kappa_wm_k:.2f} W/m·K"
    kmin = f"{result.kappa_min_wm_k:.2f} W/m·K"
    tm = f"{result.melting_point_k:.0f} K"
    th = f"{result.debye_k:.0f} K"
    t = f"{result.temp_k:.0f} K"
    if zh:
        lines = [
            f"该材料（{result.formula}）在 {t} 的估算晶格热导率 κ_L ≈ {k}。",
            f"无定形下限 κ_min ≈ {kmin}（Cahill–Pohl）。",
            f"【中间量】T_m ≈ {tm}；θ_D ≈ {th}；γ ≈ {result.gruneisen:.2f}；"
            f"原胞原子数 n = {result.n_primitive}；"
            f"V/atom = {result.volume_per_atom_a3:.2f} Å³；"
            f"平均原子质量 = {result.mean_mass_amu:.2f} u。",
        ]
        note = result.disclaimer_zh
    else:
        lines = [
            f"Estimated lattice thermal conductivity of {result.formula} at {t}: κ_L ≈ {k}.",
            f"Amorphous floor κ_min ≈ {kmin} (Cahill–Pohl).",
            f"[Intermediates] T_m ≈ {tm}; θ_D ≈ {th}; γ ≈ {result.gruneisen:.2f}; "
            f"n = {result.n_primitive}; V/atom = {result.volume_per_atom_a3:.2f} Å³; "
            f"mean mass = {result.mean_mass_amu:.2f} u.",
        ]
        note = result.disclaimer_en
    return "\n".join(lines) + f"\n[{note}]"
