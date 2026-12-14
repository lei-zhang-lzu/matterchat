"""化合物 ΔGf(T)：先求形成能 ΔHf，再经 SISSO 估算吉布斯生成自由能。"""
from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass
from itertools import combinations
from typing import Any

import numpy as np

log = logging.getLogger("matterchat-gibbs")
DEFAULT_TEMP_K = 300.0
TEMP_MIN_K = 300.0
TEMP_MAX_K = 2000.0


@dataclass(frozen=True)
class FormationEnergyResult:
    value: float
    source: str
    model_answer: str | None = None


@dataclass(frozen=True)
class GibbsSissoResult:
    gibbs_per_atom: float
    temp_k: float
    formation_enthalpy_per_atom: float
    formation_source: str
    method: str
    disclaimer_en: str
    disclaimer_zh: str
    formation_model_answer: str | None = None


def parse_temperature_k(text: str, default: float = DEFAULT_TEMP_K) -> float:
    """从问题中解析温度，如「500K」「500 K」「温度 800」。"""
    t = text or ""
    for pat in (
        r"(?:温度|temp(?:erature)?)\s*[:：]?\s*(\d{3,4})\s*K?",
        r"(\d{3,4})\s*K",
        r"(\d{3,4})\s*开尔文",
    ):
        m = re.search(pat, t, flags=re.I)
        if m:
            return clamp_temp(float(m.group(1)))
    return clamp_temp(default)


def clamp_temp(temp_k: float) -> float:
    if temp_k < TEMP_MIN_K or temp_k > TEMP_MAX_K:
        raise ValueError(f"温度须在 [{TEMP_MIN_K:.0f}, {TEMP_MAX_K:.0f}] K 范围内，收到 {temp_k}")
    return float(temp_k)


def default_temp_k() -> float:
    import os

    raw = os.environ.get("MATTERCHAT_GIBBS_TEMP", str(int(DEFAULT_TEMP_K)))
    try:
        return clamp_temp(float(raw))
    except ValueError:
        return DEFAULT_TEMP_K


def is_element_structure(structure) -> bool:
    return bool(structure.composition.is_element)


_G_ELEMS_CACHE: dict | None = None


def _load_g_elems() -> dict:
    """加载 pymatgen 内置元素 Gibbs 化学势表 g_els.json。"""
    global _G_ELEMS_CACHE
    if _G_ELEMS_CACHE is not None:
        return _G_ELEMS_CACHE

    json_paths: list[str] = []
    for mod_name in ("pymatgen.entries.computed_entries", "pymatgen.analysis.compatibility.computed_entries"):
        try:
            mod = __import__(mod_name, fromlist=["G_ELEMS"])
            if hasattr(mod, "G_ELEMS"):
                _G_ELEMS_CACHE = mod.G_ELEMS
                return _G_ELEMS_CACHE
            mod_file = getattr(mod, "__file__", None)
            if mod_file:
                json_paths.append(os.path.join(os.path.dirname(mod_file), "data", "g_els.json"))
        except ModuleNotFoundError:
            continue

    for path in json_paths:
        if os.path.isfile(path):
            with open(path, "rb") as f:
                _G_ELEMS_CACHE = json.loads(f.read())
            return _G_ELEMS_CACHE

    try:
        from importlib.resources import files

        for pkg in ("pymatgen.entries", "pymatgen.analysis.compatibility"):
            try:
                ref = files(pkg) / "data" / "g_els.json"
                if ref.is_file():
                    _G_ELEMS_CACHE = json.loads(ref.read_bytes())
                    return _G_ELEMS_CACHE
            except (ModuleNotFoundError, TypeError, FileNotFoundError):
                continue
    except ImportError:
        pass

    raise RuntimeError("无法加载 SISSO 元素 Gibbs 数据 g_els.json，请确认 pymatgen 已正确安装。")


def _g_delta_sisso(vol_per_atom: float, reduced_mass: float, temp_k: float) -> float:
    return (
        (-2.48e-4 * np.log(vol_per_atom) - 8.94e-5 * reduced_mass / vol_per_atom) * temp_k
        + 0.181 * np.log(temp_k)
        - 0.882
    )


def _reduced_mass(structure) -> float:
    from pymatgen.core.composition import Composition

    reduced_comp = structure.composition.reduced_composition
    n_elems = len(reduced_comp.elements)
    if n_elems < 2:
        return 0.0
    elem_dict = reduced_comp.get_el_amt_dict()
    denominator = (n_elems - 1) * reduced_comp.num_atoms
    mass_sum = 0.0
    for pair in combinations(elem_dict.items(), 2):
        m_i = Composition(pair[0][0]).weight
        m_j = Composition(pair[1][0]).weight
        alpha_i = pair[0][1]
        alpha_j = pair[1][1]
        mass_sum += (alpha_i + alpha_j) * (m_i * m_j) / (m_i + m_j)
    return (1 / denominator) * mass_sum


def _sum_g_i(composition, temp_k: float) -> float:
    from scipy.interpolate import interp1d

    g_elems = _load_g_elems()
    elems = composition.get_el_amt_dict()
    interpolated = bool(temp_k % 100)
    if interpolated:
        total = 0.0
        temps = [float(t) for t in g_elems]
        for elem, amt in elems.items():
            g_interp = interp1d(temps, [g_dict[elem] for g_dict in g_elems.values()])
            total += amt * float(g_interp(temp_k))
        return total
    key = str(int(temp_k))
    if key not in g_elems:
        raise ValueError(f"SISSO 不支持温度 {temp_k} K")
    return sum(amt * g_elems[key][elem] for elem, amt in elems.items())


def compute_sisso_gibbs_total_eV(structure, formation_enthalpy_per_atom: float, temp_k: float) -> tuple[float, bool]:
    """原生 SISSO 实现（不依赖 pymatgen.analysis.compatibility）。"""
    comp = structure.composition
    if comp.is_element:
        return 0.0, False

    n_atoms = len(structure)
    vol_per_atom = structure.volume / n_atoms
    reduced_mass = _reduced_mass(structure)
    g_delta = _g_delta_sisso(vol_per_atom, reduced_mass, temp_k)
    total = comp.num_atoms * (float(formation_enthalpy_per_atom) + g_delta) - _sum_g_i(comp, temp_k)
    interpolated = bool(temp_k % 100)
    return float(total), interpolated


def _gibbs_via_pymatgen_entry(structure, formation_enthalpy_per_atom: float, temp_k: float):
    """优先 pymatgen GibbsComputedStructureEntry（兼容不同版本路径）。"""
    last_err: Exception | None = None
    for mod_name in (
        "pymatgen.entries.computed_entries",
        "pymatgen.analysis.compatibility.computed_entries",
    ):
        try:
            mod = __import__(mod_name, fromlist=["GibbsComputedStructureEntry"])
            cls = mod.GibbsComputedStructureEntry
            entry = cls(
                structure,
                formation_enthalpy_per_atom=float(formation_enthalpy_per_atom),
                temp=temp_k,
                gibbs_model="SISSO",
            )
            return entry
        except ModuleNotFoundError as e:
            last_err = e
            continue
    if last_err is not None:
        raise last_err
    raise ImportError("GibbsComputedStructureEntry not found in pymatgen")


def _first_float(text: str) -> float | None:
    match = re.search(r"-?\d+\.\d+", text or "")
    if match:
        return float(match.group(0))
    match = re.search(r"-?\d+", text or "")
    if match:
        return float(match.group(0))
    return None


def fetch_formation_energy_per_atom(
    structure,
    api_key: str,
    material_id: str | None = None,
) -> float | None:
    """从 MP summary 获取 formation_energy_per_atom（0 K 形成焓 per atom）。"""
    key = (api_key or "").strip()
    if not key:
        return None

    try:
        from mp_api.client import MPRester
    except ImportError:
        log.warning("未安装 mp-api，无法从 MP 拉取形成焓")
        return None

    try:
        with MPRester(key) as mpr:
            if material_id:
                docs = mpr.materials.summary.search(
                    material_ids=[material_id],
                    fields=["formation_energy_per_atom"],
                )
                if docs and docs[0].formation_energy_per_atom is not None:
                    return float(docs[0].formation_energy_per_atom)

            formula = structure.composition.reduced_formula
            docs = mpr.materials.summary.search(
                formula=formula,
                fields=[
                    "material_id",
                    "formation_energy_per_atom",
                    "energy_above_hull",
                    "is_stable",
                ],
            )
            if not docs:
                return None

            def sort_key(doc):
                stable_rank = 0 if getattr(doc, "is_stable", False) else 1
                hull = getattr(doc, "energy_above_hull", None)
                hull_val = float(hull) if hull is not None else 999.0
                return (stable_rank, hull_val, doc.material_id)

            docs.sort(key=sort_key)
            fe = docs[0].formation_energy_per_atom
            return float(fe) if fe is not None else None
    except Exception as e:  # noqa: BLE001
        log.warning("MP 形成焓查询失败: %s", e)
        return None


def predict_formation_energy_matterchat(
    structure,
    model,
    *,
    rag_store=None,
    use_rag: bool = False,
    material_embed: Any = None,
    num_beams: int = 5,
    max_length: int = 256,
) -> tuple[FormationEnergyResult, Any]:
    """用 MatterChat 推理形成能（可选 RAG 融合）。"""
    from chat_agent import ask
    from property_specs import get_property_spec

    fe_spec = get_property_spec("formation_energy")
    if fe_spec is None:
        raise RuntimeError("未注册 formation_energy 性质")

    model_answer, embed = ask(
        model,
        structure,
        fe_spec.prompt_en,
        num_beams=num_beams,
        max_length=max_length,
        material_embed=material_embed,
    )

    answer_text = model_answer
    source = "matterchat"

    if use_rag and rag_store is not None and rag_store.enabled and rag_store.ready:
        neighbors = rag_store.search(model, structure)
        fusion = rag_store.fuse_answer(fe_spec.prompt_en, model_answer, neighbors)
        if fusion.rag_used:
            answer_text = fusion.answer
            source = "matterchat+rag"

    value = _first_float(answer_text)
    if value is None:
        raise RuntimeError(f"无法从 MatterChat 形成能回答中解析数值: {answer_text!r}")

    return FormationEnergyResult(value=value, source=source, model_answer=answer_text), embed


def resolve_formation_energy_for_gibbs(
    structure,
    *,
    session_fe: float | None = None,
    api_key: str = "",
    material_id: str | None = None,
    model=None,
    rag_store=None,
    use_rag: bool = False,
    material_embed: Any = None,
    num_beams: int = 5,
    max_length: int = 256,
) -> tuple[FormationEnergyResult, Any | None]:
    """化合物形成能：优先 MatterChat 计算，失败则回退 session / MP。"""
    embed_out: Any | None = None

    if model is not None:
        try:
            fe_result, embed_out = predict_formation_energy_matterchat(
                structure,
                model,
                rag_store=rag_store,
                use_rag=use_rag,
                material_embed=material_embed,
                num_beams=num_beams,
                max_length=max_length,
            )
            return fe_result, embed_out
        except Exception as e:  # noqa: BLE001
            log.warning("MatterChat 形成能推理失败，尝试 MP/session: %s", e)

    if session_fe is not None:
        return FormationEnergyResult(value=float(session_fe), source="session"), embed_out

    mp_fe = fetch_formation_energy_per_atom(structure, api_key, material_id=material_id)
    if mp_fe is not None:
        return FormationEnergyResult(value=mp_fe, source="mp_api"), embed_out

    raise RuntimeError(
        "无法获得化合物形成能 ΔHf：模型推理失败，且 session/MP 均无数据。"
        "请配置 MP_API_KEY 或从 Materials Project 加载材料。"
    )


def estimate_gibbs_sisso(
    structure,
    formation_enthalpy_per_atom: float,
    temp_k: float = DEFAULT_TEMP_K,
    *,
    formation_source: str = "unknown",
    formation_model_answer: str | None = None,
) -> GibbsSissoResult:
    """用结构 + 形成焓 per atom 做 SISSO ΔGf(T)。"""
    temp_k = clamp_temp(temp_k)
    if is_element_structure(structure):
        formula = structure.composition.reduced_formula
        temp_note = f"{int(temp_k)} K" if temp_k % 1 == 0 else f"{temp_k:.1f} K"
        return GibbsSissoResult(
            gibbs_per_atom=0.0,
            temp_k=temp_k,
            formation_enthalpy_per_atom=0.0,
            formation_source="element_reference",
            method="SISSO (Bartel et al. 2018)",
            disclaimer_en=(
                f"Element {formula}: ΔGf({temp_note}) is 0 eV/atom by definition. "
                "Use formation energy / Ehull for polymorph stability."
            ),
            disclaimer_zh=(
                f"单质 {formula} 的 ΔGf({temp_note}) 按定义恒为 0 eV/atom；"
                "晶型稳定性请查形成能或凸包能。"
            ),
        )

    interpolated = bool(temp_k % 100)
    n_atoms = structure.composition.num_atoms
    try:
        entry = _gibbs_via_pymatgen_entry(structure, formation_enthalpy_per_atom, temp_k)
        gibbs_total = float(entry.energy)
        interpolated = bool(getattr(entry, "interpolated", interpolated))
    except ModuleNotFoundError as e:
        log.warning("pymatgen GibbsComputedStructureEntry 不可用，使用原生 SISSO: %s", e)
        gibbs_total, interpolated = compute_sisso_gibbs_total_eV(
            structure, formation_enthalpy_per_atom, temp_k
        )
    except Exception as e:  # noqa: BLE001
        log.warning("pymatgen SISSO 失败，回退原生实现: %s", e)
        gibbs_total, interpolated = compute_sisso_gibbs_total_eV(
            structure, formation_enthalpy_per_atom, temp_k
        )

    gibbs_per_atom = gibbs_total / n_atoms if n_atoms else gibbs_total

    temp_note = f"{int(temp_k)} K" if temp_k % 1 == 0 else f"{temp_k:.1f} K"
    if interpolated:
        temp_note += " (interpolated)"

    return GibbsSissoResult(
        gibbs_per_atom=gibbs_per_atom,
        temp_k=temp_k,
        formation_enthalpy_per_atom=float(formation_enthalpy_per_atom),
        formation_source=formation_source,
        formation_model_answer=formation_model_answer,
        method="SISSO (Bartel et al. 2018)",
        disclaimer_en=(
            f"ΔHf from {formation_source}, then SISSO at {temp_note}; "
            "approx. ±50 meV/atom (Nat. Commun. 9, 4168)."
        ),
        disclaimer_zh=(
            f"形成能来源 { _source_label_zh(formation_source) }，再经 SISSO 估算（{temp_note}）；"
            "典型误差约 ±50 meV/atom。"
        ),
    )


def _source_label_zh(source: str) -> str:
    return {
        "matterchat": "助手推理",
        "matterchat+rag": "助手+RAG 融合",
        "session": "会话缓存（MP）",
        "mp_api": "Materials Project",
        "element_reference": "元素参考态",
    }.get(source, source)


def _source_label_en(source: str) -> str:
    return {
        "matterchat": "assistant inference",
        "matterchat+rag": "assistant+RAG fusion",
        "session": "session cache (MP)",
        "mp_api": "Materials Project",
        "element_reference": "element reference",
    }.get(source, source)


def resolve_gibbs_pipeline(
    structure,
    *,
    temp_k: float | None = None,
    session_fe: float | None = None,
    api_key: str = "",
    material_id: str | None = None,
    model=None,
    rag_store=None,
    use_rag: bool = False,
    material_embed: Any = None,
    num_beams: int = 5,
    max_length: int = 256,
) -> tuple[GibbsSissoResult, Any | None]:
    """化合物：先形成能，再 SISSO ΔGf(T)。"""
    temp = clamp_temp(temp_k if temp_k is not None else default_temp_k())

    if is_element_structure(structure):
        return estimate_gibbs_sisso(structure, 0.0, temp_k=temp), material_embed

    fe_result, embed = resolve_formation_energy_for_gibbs(
        structure,
        session_fe=session_fe,
        api_key=api_key,
        material_id=material_id,
        model=model,
        rag_store=rag_store,
        use_rag=use_rag,
        material_embed=material_embed,
        num_beams=num_beams,
        max_length=max_length,
    )

    gibbs = estimate_gibbs_sisso(
        structure,
        fe_result.value,
        temp_k=temp,
        formation_source=fe_result.source,
        formation_model_answer=fe_result.model_answer,
    )
    return gibbs, embed


def resolve_gibbs_sisso(
    structure,
    *,
    formation_enthalpy_per_atom: float | None = None,
    api_key: str = "",
    material_id: str | None = None,
    temp_k: float | None = None,
    model=None,
    rag_store=None,
    use_rag: bool = False,
    material_embed: Any = None,
    num_beams: int = 5,
    max_length: int = 256,
) -> GibbsSissoResult:
    """兼容旧接口：有 model 时走完整 pipeline。"""
    result, _ = resolve_gibbs_pipeline(
        structure,
        temp_k=temp_k,
        session_fe=formation_enthalpy_per_atom,
        api_key=api_key,
        material_id=material_id,
        model=model,
        rag_store=rag_store,
        use_rag=use_rag,
        material_embed=material_embed,
        num_beams=num_beams,
        max_length=max_length,
    )
    return result


def format_gibbs_answer(result: GibbsSissoResult, zh: bool = False) -> str:
    dh = f"{result.formation_enthalpy_per_atom:.5f} eV/atom"
    dg = f"{result.gibbs_per_atom:.5f} eV/atom"
    temp_note = f"{int(result.temp_k)} K" if result.temp_k % 1 == 0 else f"{result.temp_k:.1f} K"

    if is_element_structure_from_result(result):
        if zh:
            body = f"该材料为单质，吉布斯生成自由能 ΔGf({temp_note}) = {dg}（按定义）。"
        else:
            body = f"This is an element; ΔGf({temp_note}) = {dg} (by definition)."
        note = result.disclaimer_zh if zh else result.disclaimer_en
        return f"{body}\n[{note}]"

    src = _source_label_zh(result.formation_source) if zh else _source_label_en(result.formation_source)
    if zh:
        lines = [
            f"【步骤1】形成能 ΔHf = {dh}（{src}）",
            f"【步骤2】SISSO @ {temp_note} → 吉布斯生成自由能 ΔGf = {dg}",
        ]
    else:
        lines = [
            f"[Step 1] Formation enthalpy ΔHf = {dh} ({src})",
            f"[Step 2] SISSO @ {temp_note} → ΔGf = {dg}",
        ]
    note = result.disclaimer_zh if zh else result.disclaimer_en
    return "\n".join(lines) + f"\n[{note}]"


def is_element_structure_from_result(result: GibbsSissoResult) -> bool:
    return result.formation_source == "element_reference"


def parse_mp_id_from_source(source: str | None) -> str | None:
    if not source:
        return None
    m = re.search(r"mp:?(mp-?\d+)", source, flags=re.I)
    if not m:
        return None
    raw = m.group(1)
    if raw.lower().startswith("mp:"):
        return raw[3:]
    if raw.lower().startswith("mp") and "-" not in raw:
        return f"mp-{raw[2:]}"
    return raw
