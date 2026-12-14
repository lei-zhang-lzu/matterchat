"""heplain 概念向量的近邻和化学式推荐。

向量是 58,186 篇摘要上的 MatSciBERT 概念平均，键是概念图节点。
余弦相近描述这些概念在摘要上下文里谁靠近谁。
它不是合成配方，也不是把一篇文献推荐给另一篇。
链路预测 MLP 不参与这里的排序。
"""
from __future__ import annotations

import gzip
import logging
import os
import pickle
import re
from pathlib import Path
from typing import Any

import numpy as np

log = logging.getLogger("heplain-concepts")

_CODE_ROOT = Path(__file__).resolve().parent.parent
_REPO = Path(r"F:\cursor_project\cursor_project\materials_concepts")

NOTE = "58,186 篇概念上下文的余弦相近，不是合成配方，也不是文献互荐。"

# 只映射到图里确实存在的多词概念。单词功能词没有节点。
ALIASES = {
    "热障": "thermal barrier coating",
    "热障涂层": "thermal barrier coating",
    "热导": "thermal conductivity",
    "热导率": "thermal conductivity",
    "高熵氧化物": "high entropy oxide",
    "高熵陶瓷": "high entropy ceramic",
    "陶瓷气凝胶": "ceramic aerogel",
    "热电": "thermoelectric material",
    "热电材料": "thermoelectric material",
    "铁电": "ferroelectric material",
    "铁电材料": "ferroelectric material",
    "thermal barrier": "thermal barrier coating",
    "thermal_barrier": "thermal barrier coating",
    "thermal conductivity": "thermal conductivity",
    "thermal_conductivity": "thermal conductivity",
}

_SPACE = re.compile(r"\s+")


def _default_emb() -> Path:
    raw = os.environ.get(
        "HEPLAIN_EMB_PATH",
        str(_REPO / "data" / "model" / "heplain" / "word-embs.2026.pkl.gz"),
    )
    return Path(raw)


def _default_lookup() -> Path:
    raw = os.environ.get(
        "HEPLAIN_LOOKUP_PATH",
        str(_REPO / "data" / "table" / "lookup" / "lookup.heplain.csv"),
    )
    return Path(raw)


def _norm(text: str) -> str:
    return _SPACE.sub(" ", (text or "").strip().lower().replace("-", " ").replace("_", " "))


def _as_np(value) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=np.float32).reshape(-1)


_NONMETAL = {"H", "C", "N", "O", "F", "Cl", "Br", "I", "S", "Se", "P"}
_MO3 = {"W", "Mo", "Re", "Cr", "U"}
_SINGLE_OXIDE = (1.0, 4.0 / 3.0, 1.5, 1.75, 2.0, 2.5, 3.0)
MIN_FORMULA_COUNT = 30


def _is_formula(token: str) -> bool:
    """Keep a graph token only when it parses as a material formula.

    Fragments such as Zr2O7 and Al2O9 still parse, but their oxygen-to-cation
    ratio is outside the range of the oxides in this library. Small molecules
    with no metal or metalloid are left out of the formula list.
    """
    if not token or " " in token or "_" in token:
        return False
    if not any(ch.isdigit() for ch in token):
        return False
    try:
        from pymatgen.core import Composition

        comp = Composition(token)
    except Exception:
        return False
    if len(comp.elements) < 2:
        return False
    symbols = {el.symbol for el in comp.elements}
    if symbols <= _NONMETAL:
        return False
    if "O" in symbols:
        cations = [el for el in comp.elements if el.symbol != "O"]
        n_cat = float(sum(comp[el] for el in cations))
        if n_cat <= 0:
            return False
        ratio = float(comp["O"]) / n_cat
        if len(cations) == 1:
            if not any(abs(ratio - allowed) < 0.02 for allowed in _SINGLE_OXIDE):
                return False
            if abs(ratio - 3.0) < 0.02 and cations[0].symbol not in _MO3:
                return False
        elif ratio < 0.5 or ratio > 3.0:
            return False
    return True


class HeplainConceptStore:
    def __init__(self, emb_path: Path | None = None, lookup_path: Path | None = None):
        self.emb_path = Path(emb_path) if emb_path else _default_emb()
        self.lookup_path = Path(lookup_path) if lookup_path else _default_lookup()
        self.error = ""
        self.ready = False
        self.concepts: list[str] = []
        self.counts: list[int] = []
        self.formula_mask: np.ndarray | None = None
        self.vectors: np.ndarray | None = None
        self.by_norm: dict[str, int] = {}
        self.n_formulas = 0

    def status(self) -> dict[str, Any]:
        present = self.emb_path.is_file() and self.lookup_path.is_file()
        return {
            "enabled": True,
            "ready": self.ready,
            "vectors_present": present,
            "n_concepts": len(self.concepts),
            "n_formulas": self.n_formulas,
            "embedding_path": str(self.emb_path),
            "error": self.error or ("" if present else f"未找到概念向量或词表: {self.emb_path}"),
            "note": NOTE,
        }

    def ensure_loaded(self) -> None:
        if self.ready:
            return
        if not self.emb_path.is_file() or not self.lookup_path.is_file():
            self.error = f"未找到概念向量或词表: {self.emb_path}"
            raise FileNotFoundError(self.error)
        import pandas as pd

        lookup = pd.read_csv(self.lookup_path)
        lookup = lookup[lookup["in_graph"] == True]  # noqa: E712
        with gzip.open(self.emb_path, "rb") as handle:
            raw = pickle.load(handle)
        concepts: list[str] = []
        counts: list[int] = []
        rows: list[np.ndarray] = []
        for rec in lookup.itertuples(index=False):
            key = int(rec.id)
            if key not in raw and str(key) not in raw:
                continue
            vec = _as_np(raw[key] if key in raw else raw[str(key)])
            if vec.shape != (768,):
                continue
            concepts.append(str(rec.concept))
            counts.append(int(rec.count))
            rows.append(vec)
        if not rows:
            self.error = "概念向量是空的"
            raise RuntimeError(self.error)
        matrix = np.stack(rows).astype(np.float32)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms = np.clip(norms, 1e-12, None)
        self.vectors = matrix / norms
        self.concepts = concepts
        self.counts = counts
        self.formula_mask = np.array([_is_formula(c) for c in concepts], dtype=bool)
        self.n_formulas = int(self.formula_mask.sum())
        self.by_norm = {}
        for i, name in enumerate(concepts):
            key = _norm(name)
            prev = self.by_norm.get(key)
            if prev is None or counts[i] > counts[prev]:
                self.by_norm[key] = i
        self.ready = True
        self.error = ""
        log.info("heplain concepts %d formulas %d", len(concepts), self.n_formulas)

    def resolve(self, text: str) -> int:
        self.ensure_loaded()
        raw = (text or "").strip()
        if not raw:
            raise KeyError("空查询")
        aliased = ALIASES.get(raw) or ALIASES.get(raw.lower()) or raw
        key = _norm(aliased)
        idx = self.by_norm.get(key)
        if idx is None:
            raise KeyError(
                f"概念图里没有: {raw}。"
                "查询需要是图中的多词概念，例如 thermal barrier coating、"
                "thermal conductivity、high entropy oxide、ceramic aerogel。"
            )
        return idx

    def _hits(self, order: np.ndarray, scores: np.ndarray, topn: int, skip: int) -> list[dict[str, Any]]:
        hits = []
        for idx in order:
            idx = int(idx)
            if idx == skip:
                continue
            hits.append(
                {
                    "word": self.concepts[idx],
                    "score": float(scores[idx]),
                    "count": int(self.counts[idx]),
                }
            )
            if len(hits) >= topn:
                break
        return hits

    def similar(self, query: str, topn: int = 10) -> dict[str, Any]:
        idx = self.resolve(query)
        scores = self.vectors @ self.vectors[idx]
        order = np.argsort(-scores)
        return {
            "query": query,
            "resolved": self.concepts[idx],
            "kind": "similar",
            "note": NOTE,
            "hits": self._hits(order, scores, topn, idx),
        }

    def recommend(self, application: str, topn: int = 15, formulas_only: bool = True) -> dict[str, Any]:
        idx = self.resolve(application)
        scores = self.vectors @ self.vectors[idx]
        if formulas_only:
            scores = scores.copy()
            frequent = np.array(self.counts) >= MIN_FORMULA_COUNT
            scores[~(self.formula_mask & frequent)] = -np.inf
        order = np.argsort(-scores)
        return {
            "query": application,
            "resolved": self.concepts[idx],
            "kind": "recommend",
            "formulas_only": formulas_only,
            "n_formulas": self.n_formulas,
            "note": NOTE + f" 化学式至少出现 {MIN_FORMULA_COUNT} 次。",
            "hits": self._hits(order, scores, topn, idx),
        }


_STORE: HeplainConceptStore | None = None


def get_store() -> HeplainConceptStore:
    global _STORE
    if _STORE is None:
        _STORE = HeplainConceptStore()
    return _STORE
