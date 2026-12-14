"""Tshitoyan et al., Nature 571, 95–98 (2019) 的查询层。

加载官方 pretrained Word2vec（即论文原模型），提供：
- 近邻（材料 / 短语）
- 类比
- 按功能词推荐尚未被点名的化学式（论文热电实验的查询形式）
"""
from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import Any

log = logging.getLogger("mat2vec")

_CODE_ROOT = Path(__file__).resolve().parent.parent

APP_ALIASES = {
    "热电": "thermoelectric",
    "热电材料": "thermoelectric",
    "光伏": "photovoltaics",
    "太阳能电池": "photovoltaics",
    "拓扑绝缘体": "topological_insulator",
    "拓扑": "topological_insulator",
    "铁电": "ferroelectric",
    "正极": "cathode",
    "负极": "anode",
    "催化": "catalyst",
    "催化剂": "catalyst",
    "超导": "superconductor",
    "超导体": "superconductor",
    # 热力学（官方 mat2vec 词表为英文；中文点选映射过去）
    "热力学": "thermodynamics",
    "热力": "thermodynamics",
    "热化学": "thermochemistry",
    "熔点": "melting_point",
    "熔化": "melting_point",
    "熔化温度": "melting_point",
    "吉布斯": "gibbs_free_energy",
    "吉布斯能": "gibbs_free_energy",
    "吉布斯自由能": "gibbs_free_energy",
    "焓": "enthalpy",
    "熵": "entropy",
    "热容": "heat_capacity",
    "比热": "specific_heat",
    "热导": "thermal_conductivity",
    "热导率": "thermal_conductivity",
    "热膨胀": "thermal_expansion",
    "相图": "phase_diagram",
    "量热": "calorimetry",
    "耐火": "refractory",
    "热障": "thermal_barrier",
}

_FORMULA_RE = re.compile(r"^[A-Z][A-Za-z0-9().]+$")
_NOT_FORMULA = {
    "TE", "ZT", "PGEC", "TCO", "ITO", "FTO", "CIGS", "CZTS", "MAX", "MOF",
    "COF", "HOF", "LED", "OLED", "OFET", "FET", "MOSFET",
}


def default_model_dir() -> Path:
    raw = os.environ.get("MATTERCHAT_MAT2VEC_DIR", "./data_sample/mat2vec")
    p = Path(raw)
    if not p.is_absolute():
        p = _CODE_ROOT / p
    return p


def default_model_name() -> str:
    return os.environ.get("MATTERCHAT_MAT2VEC_NAME", "pretrained_embeddings")


def normalize_formula(text: str) -> str:
    """对齐 mat2vec：元素按字母序拼接（LiCoO2 → CoLiO2）。"""
    raw = (text or "").strip()
    if not raw:
        return raw
    try:
        from pymatgen.core import Composition

        comp = Composition(raw)
        parts: list[str] = []
        for el in sorted(comp.elements, key=lambda e: e.symbol):
            n = comp[el]
            if abs(n - round(n)) < 1e-6:
                ni = int(round(n))
                parts.append(el.symbol if ni == 1 else f"{el.symbol}{ni}")
            else:
                parts.append(f"{el.symbol}{n}")
        return "".join(parts)
    except Exception:
        return raw


def _looks_like_formula(token: str) -> bool:
    if not token or "_" in token or " " in token:
        return False
    if token.upper() in _NOT_FORMULA:
        return False
    if not _FORMULA_RE.match(token):
        return False
    n_caps = sum(1 for ch in token if ch.isupper())
    if not any(ch.isdigit() for ch in token) and (len(token) < 4 or n_caps < 2):
        return False
    try:
        from pymatgen.core import Composition

        comp = Composition(token)
        return len(comp.elements) >= 2
    except Exception:
        return False


class Mat2VecStore:
    def __init__(self, model_dir: Path | None = None, model_name: str | None = None):
        self.model_dir = Path(model_dir) if model_dir else default_model_dir()
        self.model_name = model_name or default_model_name()
        self.model = None
        self.error = ""
        self.vocab_size = 0
        self.has_output = False

    @property
    def model_path(self) -> Path:
        return self.model_dir / self.model_name

    def status(self) -> dict[str, Any]:
        exists = self.model_path.is_file()
        return {
            "enabled": True,
            "ready": self.model is not None,
            "weights_present": exists,
            "vocab_size": self.vocab_size,
            "has_output_embeddings": self.has_output,
            "model_path": str(self.model_path),
            "error": self.error or ("" if exists else f"未找到官方权重: {self.model_path}"),
        }

    def ensure_loaded(self) -> None:
        if self.model is not None:
            return
        path = self.model_path
        if not path.is_file():
            self.error = (
                f"未找到官方 mat2vec 权重：{path}。"
                "请运行 python scripts/download_mat2vec.py"
            )
            raise FileNotFoundError(self.error)
        try:
            from gensim.models import Word2Vec
        except ImportError as e:
            self.error = "未安装 gensim，请在 matterchat 环境执行: pip install gensim"
            raise ImportError(self.error) from e

        log.info("加载 mat2vec: %s", path)
        self.model = Word2Vec.load(str(path))
        wv = self.model.wv
        self.vocab_size = len(wv)
        self.has_output = self._output_matrix() is not None
        self.error = ""
        log.info("mat2vec 就绪 vocab=%d output=%s", self.vocab_size, self.has_output)

    def _output_matrix(self):
        if self.model is None:
            return None
        syn = getattr(self.model, "syn1neg", None)
        if syn is not None:
            return syn
        trainables = getattr(self.model, "trainables", None)
        if trainables is not None:
            return getattr(trainables, "syn1neg", None)
        return None

    def resolve(self, word: str) -> str:
        raw = (word or "").strip()
        if not raw:
            raise KeyError("空查询")
        alias = APP_ALIASES.get(raw) or APP_ALIASES.get(raw.lower())
        if alias:
            raw = alias
        candidates = [
            raw,
            raw.lower(),
            raw.replace(" ", "_"),
            raw.lower().replace(" ", "_"),
            raw.replace("-", "_"),
            normalize_formula(raw),
        ]
        seen: set[str] = set()
        wv = self.model.wv
        has = wv.__contains__
        for c in candidates:
            if not c or c in seen:
                continue
            seen.add(c)
            if has(c):
                return c
        raise KeyError(f"词表中没有: {word}（已尝试 {', '.join(seen)}）")

    def similar(self, word: str, topn: int = 10) -> dict[str, Any]:
        self.ensure_loaded()
        token = self.resolve(word)
        pairs = self.model.wv.most_similar(token, topn=topn)
        return {
            "query": word,
            "resolved": token,
            "hits": [{"word": w, "score": float(s)} for w, s in pairs],
        }

    def analogy(self, a: str, b: str, c: str, topn: int = 5) -> dict[str, Any]:
        """a 之于 b，如同 c 之于 ?   即 b − a + c。"""
        self.ensure_loaded()
        ta, tb, tc = self.resolve(a), self.resolve(b), self.resolve(c)
        pairs = self.model.wv.most_similar(positive=[tb, tc], negative=[ta], topn=topn)
        return {
            "a": a,
            "b": b,
            "c": c,
            "resolved": {"a": ta, "b": tb, "c": tc},
            "hits": [{"word": w, "score": float(s)} for w, s in pairs],
        }

    def recommend(
        self,
        application: str,
        topn: int = 15,
        pool: int = 2000,
        formulas_only: bool = True,
    ) -> dict[str, Any]:
        """论文 Fig.2：材料向量 · 功能词向量，按点积排序。"""
        self.ensure_loaded()
        token = self.resolve(application)
        app_vec = self.model.wv.get_vector(token, norm=True)
        out = self._output_matrix()
        if out is not None:
            import numpy as np

            out = np.asarray(out, dtype="float32")
            norms = np.linalg.norm(out, axis=1, keepdims=True)
            norms = np.clip(norms, 1e-12, None)
            scores = (out / norms) @ app_vec
            index = list(range(len(scores)))
            if hasattr(self.model.wv, "index_to_key"):
                keys = self.model.wv.index_to_key
            else:
                keys = [self.model.wv.index2word[i] for i in index]
            ranked = sorted(zip(keys, scores.tolist()), key=lambda x: -x[1])
            pairs = ranked[: max(pool, topn * 20)]
        else:
            pairs = self.model.wv.similar_by_vector(app_vec, topn=max(pool, topn))

        hits = []
        for w, s in pairs:
            if w == token:
                continue
            if formulas_only and not _looks_like_formula(w):
                continue
            hits.append({"word": w, "score": float(s)})
            if len(hits) >= topn:
                break
        return {
            "query": application,
            "resolved": token,
            "formulas_only": formulas_only,
            "used_output_embeddings": self.has_output,
            "hits": hits,
        }


_STORE: Mat2VecStore | None = None


def get_store() -> Mat2VecStore:
    global _STORE
    if _STORE is None:
        _STORE = Mat2VecStore()
    return _STORE
