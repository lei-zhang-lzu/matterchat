"""材料性质问答配置：新增性质时在此注册 prompt / 单位 / RAG 字段 / 训练模板。"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Literal


PropertyKind = Literal["numeric", "boolean", "text"]


@dataclass(frozen=True)
class PropertySpec:
    key: str
    prompt_en: str
    zh_keywords: tuple[str, ...]
    pkl_field: str
    kind: PropertyKind = "numeric"
    unit: str | None = None
    prompt_match: tuple[str, ...] = ()
    answer_en: str = "The {name} of this material is {v}."
    answer_zh: str = "该材料的{name}为 {v}。"
    display_name_en: str = ""
    display_name_zh: str = ""
    bool_true_en: str = ""
    bool_true_zh: str = ""
    bool_false_en: str = ""
    bool_false_zh: str = ""

    def __post_init__(self) -> None:
        if not self.prompt_match:
            object.__setattr__(self, "prompt_match", _default_prompt_match(self.prompt_en))

    def format_numeric_answer(self, value: float, zh: bool = False) -> str:
        v = f"{value:.5f} {self.unit}".strip() if self.unit else f"{value:.5f}"
        name = self.display_name_zh if zh else self.display_name_en
        tpl = self.answer_zh if zh else self.answer_en
        return tpl.format(v=v, name=name)

    def format_boolean_answer(self, value: bool, zh: bool = False) -> str:
        if value:
            return self.bool_true_zh if zh else self.bool_true_en
        return self.bool_false_zh if zh else self.bool_false_en

    def training_answer(self, sample: dict) -> str | None:
        raw = sample.get(self.pkl_field)
        if raw is None:
            return None
        if self.kind == "numeric":
            try:
                val = float(raw)
            except (TypeError, ValueError):
                return None
            return self.format_numeric_answer(val, zh=False)
        if self.kind == "boolean":
            return self.format_boolean_answer(bool(raw), zh=False)
        return str(raw)


def _default_prompt_match(prompt_en: str) -> tuple[str, ...]:
    p = prompt_en.lower()
    parts = [x.strip() for x in p.replace("?", "").split() if len(x.strip()) > 3]
    if "formation energy" in p:
        return ("formation energy",)
    if "energy above" in p and "hull" in p:
        return ("energy above", "hull")
    if "bandgap" in p and "direct" not in p:
        return ("bandgap",)
    if "direct" in p and "bandgap" in p:
        return ("direct", "bandgap")
    if "magnetic order" in p:
        return ("magnetic order",)
    if "experimentally observed" in p:
        return ("experimentally observed",)
    if "metallic" in p or (" metal" in f" {p}"):
        return ("metallic",)
    if "magnetic" in p:
        return ("magnetic",)
    if "stable" in p:
        return ("stable",)
    if "gibbs" in p or "free energy" in p:
        return ("gibbs", "free energy")
    if "melting" in p:
        return ("melting", "point")
    return tuple(parts[:2]) if parts else (p[:32],)


PROPERTY_SPECS: tuple[PropertySpec, ...] = (
    PropertySpec(
        key="bandgap",
        prompt_en="What is the bandgap of this material?",
        zh_keywords=("带隙", "band gap", "bandgap"),
        pkl_field="bandgap",
        kind="numeric",
        unit="eV",
        display_name_en="bandgap",
        display_name_zh="带隙",
        answer_en="The bandgap of this material is {v}.",
        answer_zh="该材料的带隙为 {v}。",
    ),
    PropertySpec(
        key="formation_energy",
        prompt_en="What is the formation energy value for this material?",
        zh_keywords=("形成能", "生成焓", "生成热", "标准形成能"),
        pkl_field="formation_energy",
        kind="numeric",
        unit="eV/atom",
        display_name_en="formation energy",
        display_name_zh="形成能",
        answer_en="The formation energy of this material is {v}.",
        answer_zh="该材料的形成能为 {v}。",
    ),
    PropertySpec(
        key="energy_above_hull",
        prompt_en="What is the energy above the hull for this material?",
        zh_keywords=("凸包", "凸包能", "凸包上方能", "离凸包", "energy above hull", "hull", "Ehull", "e_hull"),
        pkl_field="energy_above_hull",
        kind="numeric",
        unit="eV/atom",
        display_name_en="energy above the hull",
        display_name_zh="离凸包的距离（energy above hull）",
        answer_en="The energy above the hull for this material is {v}.",
        answer_zh="该材料离凸包的距离（energy above hull）为 {v}。",
    ),
    PropertySpec(
        key="gibbs_free_energy",
        prompt_en="What is the Gibbs free energy of formation for this material?",
        zh_keywords=("自由能", "吉布斯自由能", "Gibbs自由能", "Gibbs free energy", "亥姆霍兹"),
        pkl_field="gibbs_free_energy",
        kind="numeric",
        unit="eV/atom",
        display_name_en="Gibbs free energy of formation",
        display_name_zh="吉布斯自由能",
        answer_en="The Gibbs free energy of formation for this material is {v}.",
        answer_zh="该材料的吉布斯自由能为 {v}（先计算形成能，再经 SISSO 估算）。",
        prompt_match=("gibbs", "free energy"),
    ),
    PropertySpec(
        key="melting_point",
        prompt_en="What is the melting point of this material?",
        zh_keywords=("熔点", "熔化温度", "melting point", "melting temperature"),
        pkl_field="melting_point",
        kind="numeric",
        unit="K",
        display_name_en="melting point",
        display_name_zh="熔点",
        answer_en="The melting point of this material is {v}.",
        answer_zh="该材料的熔点为 {v}。",
        prompt_match=("melting", "point"),
    ),
    PropertySpec(
        key="thermal_conductivity",
        prompt_en="What is the lattice thermal conductivity of this material?",
        zh_keywords=("热导率", "导热系数", "导热率", "晶格热导", "thermal conductivity"),
        pkl_field="thermal_conductivity",
        kind="numeric",
        unit="W/mK",
        display_name_en="lattice thermal conductivity",
        display_name_zh="晶格热导率",
        answer_en="The lattice thermal conductivity of this material is {v}.",
        answer_zh="该材料的晶格热导率为 {v}。",
        prompt_match=("thermal", "conductivity"),
    ),
    PropertySpec(
        key="stable",
        prompt_en="Is this material stable?",
        zh_keywords=("热力学稳定", "热力学稳定性", "相稳定", "相稳定性", "稳定", "稳定性", "热稳定性", "热稳定"),
        pkl_field="stable",
        kind="boolean",
        bool_true_en="This material is stable.",
        bool_true_zh="该材料是稳定的。",
        bool_false_en="This material is not stable.",
        bool_false_zh="该材料不稳定。",
    ),
    PropertySpec(
        key="is_metal",
        prompt_en="Is this material metallic or not metallic?",
        zh_keywords=("金属", "金属性"),
        pkl_field="is_metal",
        kind="boolean",
        bool_true_en="The material is metallic.",
        bool_true_zh="该材料具有金属性。",
        bool_false_en="The material is not metallic.",
        bool_false_zh="该材料不具有金属性。",
    ),
    PropertySpec(
        key="is_magnetic",
        prompt_en="Is this material magnetic or nonmagnetic?",
        zh_keywords=("磁性", "有没有磁"),
        pkl_field="is_magnetic",
        kind="boolean",
        bool_true_en="The material is magnetic.",
        bool_true_zh="该材料具有磁性。",
        bool_false_en="The material is not magnetic.",
        bool_false_zh="该材料不具有磁性。",
    ),
    PropertySpec(
        key="direct_bandgap",
        prompt_en="Does the material have direct or indirect bandgap?",
        zh_keywords=("直接带隙", "间接带隙", "direct bandgap", "indirect bandgap",
                     "direct band gap", "indirect band gap"),
        pkl_field="direct_bandgap",
        kind="boolean",
        bool_true_en="The material has a direct bandgap.",
        bool_true_zh="该材料具有直接带隙。",
        bool_false_en="The material has an indirect bandgap.",
        bool_false_zh="该材料具有间接带隙。",
    ),
    PropertySpec(
        key="exp_observe",
        prompt_en="Is the material experimentally observed or not?",
        zh_keywords=("实验观测", "实验发现", "是否实验", "有没有实验", "实验验证"),
        pkl_field="exp_observe",
        kind="boolean",
        bool_true_en="The material is experimentally observed.",
        bool_true_zh="该材料已被实验观测到。",
        bool_false_en="The material is not experimentally observed.",
        bool_false_zh="该材料尚未被实验观测到。",
    ),
)

_SPECS_BY_KEY = {s.key: s for s in PROPERTY_SPECS}


def get_property_spec(key: str) -> PropertySpec | None:
    return _SPECS_BY_KEY.get(key)


def zh_to_en_prompt(text: str) -> tuple[str, bool]:
    t = text.strip()
    folded = t.casefold()
    # Prefer a specific phrase over its substring (直接带隙 vs 带隙),
    # keeping registration priority for unrelated properties.
    best_keyword = ""
    best = None
    for spec in PROPERTY_SPECS:
        for keyword in spec.zh_keywords:
            key = keyword.casefold()
            if best_keyword != key and best_keyword in key and key in folded:
                best_keyword, best = key, spec
    if best is not None:
        return best.prompt_en, True
    if __import__("re").search(r"[\u4e00-\u9fff]", t):
        return t, False
    return t, True


def match_property_spec(en_prompt: str) -> PropertySpec | None:
    prompt = (en_prompt or "").lower()
    best: PropertySpec | None = None
    best_score = 0
    for spec in PROPERTY_SPECS:
        score = sum(1 for token in spec.prompt_match if token in prompt)
        if score > best_score:
            best_score = score
            best = spec
    return best if best_score > 0 else None


def format_property_answer(en_prompt: str, answer: str, zh: bool = False) -> str:
    if not answer or not en_prompt:
        return answer

    import re

    if re.search(r"eV\s*(/atom)?", answer or "", re.IGNORECASE):
        return answer

    spec = match_property_spec(en_prompt)
    if spec is None or spec.kind != "numeric":
        return answer

    rag_suffix = ""
    if "\n[RAG" in answer:
        idx = answer.index("\n[RAG")
        rag_suffix = answer[idx:]
        answer = answer[:idx].strip()

    match = re.search(r"-?\d+\.\d+", answer or "")
    if not match:
        match = re.search(r"-?\d+", answer or "")
    if not match:
        return answer + rag_suffix

    val = float(match.group(0))
    return spec.format_numeric_answer(val, zh=zh) + rag_suffix


def rag_fuse_numeric(
    spec: PropertySpec,
    model_answer: str,
    r1: dict,
    r2: dict,
    get_float,
) -> str | None:
    pred = get_float(model_answer)
    vals = [v for v in [pred, r1.get(spec.pkl_field), r2.get(spec.pkl_field)] if v is not None]
    if len(vals) >= 2:
        final = sum(vals) / len(vals)
        return spec.format_numeric_answer(final, zh=False)
    return None


def rag_fuse_boolean(
    spec: PropertySpec,
    model_answer: str,
    r1: dict,
    r2: dict,
    vote_boolean,
    contains,
) -> str | None:
    if spec.key == "direct_bandgap":
        pred = not contains("ind", model_answer)
    elif spec.key in ("stable", "is_magnetic", "exp_observe"):
        pred = not contains("not", model_answer)
    elif spec.key == "is_metal":
        pred = not contains("not metal", model_answer) and not contains("not metallic", model_answer)
    else:
        pred = not contains("not", model_answer)
    final = vote_boolean(pred, r1.get(spec.pkl_field), r2.get(spec.pkl_field))
    if final is not None:
        return spec.format_boolean_answer(bool(final), zh=False)
    return None
