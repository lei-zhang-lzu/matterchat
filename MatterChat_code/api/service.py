from __future__ import annotations

import logging
import os
import sys
import threading
import uuid
from dataclasses import dataclass, field
from io import StringIO
from typing import Any

from pymatgen.io.cif import CifParser

# 确保 MatterChat_code 在 import 路径中
_CODE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _CODE_ROOT not in sys.path:
    sys.path.insert(0, _CODE_ROOT)

_SCRIPTS_DIR = os.path.join(_CODE_ROOT, "scripts")
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

import fetch_mp_structure as mp_fetch  # noqa: E402
from api.property_cache import PropertyCache  # noqa: E402
from api.rag_store import RagStore, build_rag_store  # noqa: E402
from chat_agent import (  # noqa: E402
    ask,
    format_property_answer,
    load_material_model,
    load_structure,
    zh_to_en_prompt,
)
from gibbs_sisso import (  # noqa: E402
    format_gibbs_answer,
    is_element_structure,
    parse_mp_id_from_source,
    parse_temperature_k,
    resolve_gibbs_pipeline,
)
from oxide_melting import format_melting_answer, melting_enabled, predict_melting  # noqa: E402
from property_specs import match_property_spec  # noqa: E402
from thermal_conductivity import (  # noqa: E402
    estimate_thermal_conductivity,
    format_kappa_answer,
    kappa_enabled,
)

log = logging.getLogger("matterchat-api")


@dataclass
class MaterialSession:
    session_id: str
    structure: Any
    formula: str
    source: str
    space_group: str | None = None
    cif_path: str | None = None
    pending_hits: list[mp_fetch.MPMaterialHit] = field(default_factory=list)
    cached_material_embed: Any = None
    material_id: str | None = None
    formation_energy_per_atom: float | None = None


def load_structure_from_cif_text(cif_content: str, primitive: bool = True):
    parser = CifParser(StringIO(cif_content))
    if hasattr(parser, "parse_structures"):
        structures = parser.parse_structures(primitive=primitive)
    else:
        try:
            structures = parser.get_structures(primitive=primitive)
        except TypeError:
            structures = parser.get_structures()
    if not structures:
        raise ValueError("无法从 CIF 文本解析结构")
    return structures[0]


class MatterChatService:
    """模型单例 + 会话管理。GPU 推理串行化，避免并发冲突。"""

    def __init__(
        self,
        config_path: str = "./config/inference_MatterChat.yaml",
        mp_out_dir: str = "./data_sample",
        mp_api_key: str = "",
    ) -> None:
        self.config_path = config_path
        self.mp_out_dir = mp_out_dir
        self.mp_api_key = mp_fetch.get_api_key(mp_api_key)
        self.num_beams = int(os.environ.get("MATTERCHAT_NUM_BEAMS", "5"))
        self.max_length = int(os.environ.get("MATTERCHAT_MAX_LENGTH", "256"))
        self._model = None
        self._config: dict | None = None
        self._sessions: dict[str, MaterialSession] = {}
        self._infer_lock = threading.Lock()
        self.rag_store: RagStore = build_rag_store()
        self.property_cache: PropertyCache = PropertyCache.from_env()
        self._rag_index_started = False

    @property
    def model_loaded(self) -> bool:
        return self._model is not None

    @property
    def device(self) -> str | None:
        if not self._config:
            return None
        return self._config.get("device")

    def ensure_model(self) -> None:
        if self._model is not None:
            return
        os.chdir(_CODE_ROOT)
        self._model, self._config = load_material_model(self.config_path)
        self._maybe_build_rag_index()

    def _maybe_build_rag_index(self) -> None:
        if self._rag_index_started or not self.rag_store.enabled:
            return
        self._rag_index_started = True

        def _build() -> None:
            self.rag_store.ensure_ready(self._model)

        threading.Thread(target=_build, daemon=True, name="matterchat-rag-index").start()

    def create_session_from_cif_text(self, cif_content: str, source: str = "upload") -> MaterialSession:
        structure = load_structure_from_cif_text(cif_content)
        return self._register_session(structure, source=source)

    def create_session_from_cif_path(self, cif_path: str, source: str = "path") -> MaterialSession:
        structure = load_structure(cif_path)
        sg = structure.get_space_group_info()[0]
        return self._register_session(
            structure,
            source=source,
            cif_path=os.path.abspath(cif_path),
            space_group=sg,
        )

    def _register_session(
        self,
        structure,
        source: str,
        cif_path: str | None = None,
        space_group: str | None = None,
        material_id: str | None = None,
        formation_energy_per_atom: float | None = None,
    ) -> MaterialSession:
        session_id = uuid.uuid4().hex
        if space_group is None:
            space_group = structure.get_space_group_info()[0]
        if material_id is None:
            material_id = parse_mp_id_from_source(source)
        session = MaterialSession(
            session_id=session_id,
            structure=structure,
            formula=structure.composition.reduced_formula,
            source=source,
            space_group=space_group,
            cif_path=cif_path,
            material_id=material_id,
            formation_energy_per_atom=formation_energy_per_atom,
        )
        self._sessions[session_id] = session
        return session

    def _run_gibbs_pipeline(
        self,
        session: MaterialSession,
        en_prompt: str,
        question: str,
        zh: bool,
        mapped: bool,
        use_rag: bool,
    ) -> dict:
        spec = match_property_spec(en_prompt)
        if spec is None or spec.key != "gibbs_free_energy":
            raise ValueError("not a gibbs question")

        temp_k = parse_temperature_k(f"{question} {en_prompt}")
        try:
            result, embed = resolve_gibbs_pipeline(
                session.structure,
                temp_k=temp_k,
                session_fe=session.formation_energy_per_atom,
                api_key=self.mp_api_key,
                material_id=session.material_id,
                model=self._model,
                rag_store=self.rag_store,
                use_rag=use_rag,
                material_embed=session.cached_material_embed,
                num_beams=self.num_beams,
                max_length=self.max_length,
            )
            if embed is not None:
                session.cached_material_embed = embed
            if (
                not is_element_structure(session.structure)
                and result.formation_source in ("matterchat", "matterchat+rag")
            ):
                session.formation_energy_per_atom = result.formation_enthalpy_per_atom
        except Exception as e:
            log.warning("Gibbs pipeline 失败: %s", e)
            if zh:
                answer = (
                    f"化合物吉布斯自由能估算失败：{e}\n"
                    "流程：先估算形成能 → 再经 SISSO 计算 ΔGf。"
                )
            else:
                answer = (
                    f"Gibbs pipeline failed: {e}\n"
                    "Expected: formation energy estimation → SISSO ΔGf."
                )
            return {
                "question": question,
                "en_prompt": en_prompt,
                "mapped": mapped,
                "answer": answer,
                "model_answer": None,
                "rag_used": False,
                "rag_property": spec.key,
                "rag_neighbors": [],
                "cache_hit": False,
                "sisso_used": False,
                "sisso_error": str(e),
            }

        answer = format_gibbs_answer(result, zh=zh)
        return {
            "question": question,
            "en_prompt": en_prompt,
            "mapped": mapped,
            "answer": answer,
            "model_answer": result.formation_model_answer or answer,
            "rag_used": result.formation_source == "matterchat+rag",
            "rag_property": spec.key,
            "rag_neighbors": [],
            "cache_hit": False,
            "sisso_used": True,
            "gibbs_per_atom": result.gibbs_per_atom,
            "gibbs_temp_k": result.temp_k,
            "formation_enthalpy_per_atom": result.formation_enthalpy_per_atom,
            "formation_energy_source": result.formation_source,
        }

    def _is_gibbs_question(self, en_prompt: str) -> bool:
        spec = match_property_spec(en_prompt)
        return spec is not None and spec.key == "gibbs_free_energy"

    def _is_melting_question(self, en_prompt: str) -> bool:
        if not melting_enabled():
            return False
        spec = match_property_spec(en_prompt)
        return spec is not None and spec.key == "melting_point"

    def _run_melting_pipeline(
        self,
        session: MaterialSession,
        en_prompt: str,
        question: str,
        zh: bool,
        mapped: bool,
    ) -> dict:
        spec = match_property_spec(en_prompt)
        if spec is None or spec.key != "melting_point":
            raise ValueError("not a melting question")

        try:
            result = predict_melting(session.structure)
        except Exception as e:
            log.warning("Melting pipeline 失败: %s", e)
            if zh:
                answer = (
                    f"熔点估算失败：{e}\n"
                    "氧化物优先用 Chu et al. (2026) 键断裂模型；否则用组成加权元素熔点。"
                )
            else:
                answer = (
                    f"Melting point estimation failed: {e}\n"
                    "Oxides use Chu et al. (2026); otherwise mole-fraction elemental Tm."
                )
            return {
                "question": question,
                "en_prompt": en_prompt,
                "mapped": mapped,
                "answer": answer,
                "model_answer": None,
                "rag_used": False,
                "rag_property": spec.key,
                "rag_neighbors": [],
                "cache_hit": False,
                "melting_used": False,
                "melting_error": str(e),
            }

        answer = format_melting_answer(result, zh=zh)
        return {
            "question": question,
            "en_prompt": en_prompt,
            "mapped": mapped,
            "answer": answer,
            "model_answer": answer,
            "rag_used": False,
            "rag_property": spec.key,
            "rag_neighbors": [],
            "cache_hit": False,
            "melting_used": True,
            "melting_point_k": result.melting_point_k,
            "melting_point_c": result.melting_point_c,
        }

    def _is_kappa_question(self, en_prompt: str) -> bool:
        if not kappa_enabled():
            return False
        spec = match_property_spec(en_prompt)
        return spec is not None and spec.key == "thermal_conductivity"

    def _run_kappa_pipeline(
        self,
        session: MaterialSession,
        en_prompt: str,
        question: str,
        zh: bool,
        mapped: bool,
        temp_k: float,
    ) -> dict:
        spec = match_property_spec(en_prompt)
        if spec is None or spec.key != "thermal_conductivity":
            raise ValueError("not a thermal conductivity question")
        try:
            result = estimate_thermal_conductivity(session.structure, temp_k=temp_k)
        except Exception as e:
            log.warning("Kappa pipeline 失败: %s", e)
            answer = f"热导率估算失败：{e}" if zh else f"Thermal conductivity estimation failed: {e}"
            return {
                "question": question,
                "en_prompt": en_prompt,
                "mapped": mapped,
                "answer": answer,
                "model_answer": None,
                "rag_used": False,
                "rag_property": spec.key,
                "rag_neighbors": [],
                "cache_hit": False,
                "kappa_used": False,
            }
        answer = format_kappa_answer(result, zh=zh)
        return {
            "question": question,
            "en_prompt": en_prompt,
            "mapped": mapped,
            "answer": answer,
            "model_answer": answer,
            "rag_used": False,
            "rag_property": spec.key,
            "rag_neighbors": [],
            "cache_hit": False,
            "kappa_used": True,
            "kappa_wm_k": result.kappa_wm_k,
            "kappa_temp_k": result.temp_k,
            "melting_point_k": result.melting_point_k,
        }

    def get_session(self, session_id: str) -> MaterialSession:
        session = self._sessions.get(session_id)
        if not session:
            raise KeyError(f"会话不存在: {session_id}")
        return session

    def chat(
        self,
        session_id: str,
        question: str,
        zh: bool = True,
        use_rag: bool = False,
    ) -> dict:
        session = self.get_session(session_id)

        en_prompt = question.strip()
        mapped = False
        if zh:
            en_prompt, mapped = zh_to_en_prompt(question)

        is_gibbs = self._is_gibbs_question(en_prompt)
        is_melting = self._is_melting_question(en_prompt)
        is_kappa = self._is_kappa_question(en_prompt)
        kappa_temp_k = None
        if is_kappa:
            kappa_temp_k = parse_temperature_k(f"{question} {en_prompt}")
            en_prompt = (
                "What is the lattice thermal conductivity of this material "
                f"at {int(kappa_temp_k)} K?"
            )
        if is_gibbs:
            gibbs_temp = parse_temperature_k(f"{question} {en_prompt}")
            en_prompt = (
                "What is the Gibbs free energy of formation for this material "
                f"at {int(gibbs_temp)} K?"
            )

        def _from_cache(entry: dict) -> dict:
            answer = PropertyCache.decorate_hit(entry["answer"], zh)
            return {
                "question": question,
                "en_prompt": entry.get("en_prompt", en_prompt),
                "mapped": entry.get("mapped", mapped),
                "answer": answer,
                "model_answer": entry.get("model_answer"),
                "rag_used": bool(entry.get("rag_used")),
                "rag_property": entry.get("rag_property"),
                "rag_neighbors": entry.get("rag_neighbors") or [],
                "cache_hit": True,
            }

        cached = self.property_cache.get(session.structure, en_prompt, use_rag)
        if cached:
            return _from_cache(cached)

        if is_melting:
            melting_result = self._run_melting_pipeline(
                session, en_prompt, question, zh, mapped
            )
            self.property_cache.set(session.structure, en_prompt, use_rag, melting_result)
            return melting_result

        if is_kappa:
            kappa_result = self._run_kappa_pipeline(
                session, en_prompt, question, zh, mapped, temp_k=kappa_temp_k or 300.0
            )
            self.property_cache.set(session.structure, en_prompt, use_rag, kappa_result)
            return kappa_result

        self.ensure_model()

        with self._infer_lock:
            cached = self.property_cache.get(session.structure, en_prompt, use_rag)
            if cached:
                return _from_cache(cached)

            if is_gibbs:
                gibbs_result = self._run_gibbs_pipeline(
                    session, en_prompt, question, zh, mapped, use_rag
                )
                self.property_cache.set(session.structure, en_prompt, use_rag, gibbs_result)
                return gibbs_result

            model_answer, embed = ask(
                self._model,
                session.structure,
                en_prompt,
                num_beams=self.num_beams,
                max_length=self.max_length,
                material_embed=session.cached_material_embed,
            )
            session.cached_material_embed = embed

            answer = model_answer
            rag_used = False
            rag_property = None
            neighbors_out: list[dict] = []

            if use_rag and self.rag_store.enabled and self.rag_store.ready:
                neighbors = self.rag_store.search(self._model, session.structure)
                fusion = self.rag_store.fuse_answer(en_prompt, model_answer, neighbors)
                answer = self.rag_store.format_reply(fusion)
                rag_used = fusion.rag_used
                rag_property = fusion.property_key
                neighbors_out = [
                    {"index": n.index, "formula": n.formula, "score": n.score}
                    for n in fusion.neighbors
                ]

            answer = format_property_answer(en_prompt, answer, zh=zh)

            result = {
                "question": question,
                "en_prompt": en_prompt,
                "mapped": mapped,
                "answer": answer,
                "model_answer": model_answer,
                "rag_used": rag_used,
                "rag_property": rag_property,
                "rag_neighbors": neighbors_out,
                "cache_hit": False,
            }
            self.property_cache.set(session.structure, en_prompt, use_rag, result)
            return result

    def fetch_mp(
        self,
        query: str,
        pick: int = 1,
        list_only: bool = False,
    ) -> tuple[MaterialSession | None, list[mp_fetch.MPMaterialHit]]:
        if not self.mp_api_key:
            raise RuntimeError(
                "服务器未配置 MP_API_KEY。请在 MatterChat_code/.env 中设置 "
                "Materials Project API Key（https://next-gen.materialsproject.org/api），"
                "并重启 uvicorn。"
            )

        if mp_fetch.is_mp_id(query):
            mp_id, out_path, structure, formation_energy = mp_fetch.fetch_and_save_by_id(
                query, self.mp_api_key, out_dir=self.mp_out_dir
            )
            session = self._register_session(
                structure,
                source=f"mp:{mp_id}",
                cif_path=out_path,
                material_id=mp_id,
                formation_energy_per_atom=formation_energy,
            )
            hit = mp_fetch.MPMaterialHit(
                material_id=mp_id,
                formula_pretty=structure.composition.reduced_formula,
                space_group=structure.get_space_group_info()[0],
                energy_above_hull=None,
                is_stable=None,
            )
            return session, [hit]

        hits = mp_fetch.search_by_formula(query, self.mp_api_key)
        if not hits:
            raise RuntimeError(f"Materials Project 未找到: {query!r}")

        if list_only:
            return None, hits

        if pick < 1 or pick > len(hits):
            raise IndexError(f"序号 {pick} 无效，共 {len(hits)} 条")

        chosen = hits[pick - 1]
        mp_id, out_path, structure, formation_energy = mp_fetch.fetch_and_save_by_id(
            chosen.material_id, self.mp_api_key, out_dir=self.mp_out_dir
        )
        if formation_energy is None and chosen.formation_energy_per_atom is not None:
            formation_energy = float(chosen.formation_energy_per_atom)
        session = self._register_session(
            structure,
            source=f"mp:{mp_id}",
            cif_path=out_path,
            material_id=mp_id,
            formation_energy_per_atom=formation_energy,
        )
        session.pending_hits = hits
        return session, hits

    @staticmethod
    def session_to_info(session: MaterialSession) -> dict:
        return {
            "session_id": session.session_id,
            "formula": session.formula,
            "space_group": session.space_group,
            "source": session.source,
            "cif_path": session.cif_path,
            "material_id": session.material_id,
            "formation_energy_per_atom": session.formation_energy_per_atom,
        }
