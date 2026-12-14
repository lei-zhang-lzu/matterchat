"""MatterChat 相似材料 RAG（对齐 inference_MatterChat_RAG_fig5.py 的投票/平均融合）。"""
from __future__ import annotations

import logging
import os
import pickle
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from property_specs import PROPERTY_SPECS, rag_fuse_boolean, rag_fuse_numeric

log = logging.getLogger("matterchat-api")

_CODE_ROOT = Path(__file__).resolve().parent.parent
# CHGNet atom embedding dim; RAG 索引用原子维 mean-pool 成固定长度向量
EMBED_DIM = 64


def _contains(substring: str, text: str) -> bool:
    return substring.lower() in (text or "").lower()


def _vote_boolean(model_pred: bool | None, r1, r2) -> bool | None:
    votes = [model_pred, r1, r2]
    votes = [v for v in votes if v is not None]
    if len(votes) == 3:
        return sum(bool(v) for v in votes) >= 2
    if model_pred is not None:
        return bool(model_pred)
    return None


def _get_first_float(text: str) -> float | None:
    match = re.search(r"-?\d+\.\d+", text or "")
    if match:
        return float(match.group(0))
    return None


def _mag_label_mapping_text(text: str) -> int | None:
    label_mapping = {"FM": 0, "NM": 1, "AFM": 2, "FiM": 3, None: 4}
    for label in label_mapping:
        if label and label in (text or ""):
            return label_mapping[label]
    return label_mapping[None]


def _mag_label_to_number(label) -> int | None:
    label_mapping = {"FM": 0, "NM": 1, "AFM": 2, "FiM": 3, None: 4}
    return label_mapping.get(label, label_mapping[None])


def _structure_vector(model, structure) -> np.ndarray:
    """CHGNet 输出 [num_atoms, dim]；对原子维 mean-pool 得到固定 dim 结构向量。"""
    if structure is None:
        return np.zeros(EMBED_DIM, dtype=np.float32)

    emb = model.model.material_encoder.predict_structure_embedding(structure)
    if isinstance(emb, dict):
        if "atom_feas" in emb and emb["atom_feas"] is not None:
            t = emb["atom_feas"]
        elif "crystal_feas" in emb and emb["crystal_feas"] is not None:
            t = emb["crystal_feas"]
        else:
            t = next(iter(emb.values()))
    else:
        t = emb

    arr = t.detach().float().cpu().numpy()
    if arr.ndim >= 2:
        vec = arr.reshape(-1, arr.shape[-1]).mean(axis=0)
    else:
        vec = arr.reshape(-1)

    vec = np.asarray(vec, dtype=np.float32).reshape(-1)
    if vec.size != EMBED_DIM:
        fixed = np.zeros(EMBED_DIM, dtype=np.float32)
        n = min(EMBED_DIM, vec.size)
        fixed[:n] = vec[:n]
        vec = fixed

    norm = np.linalg.norm(vec)
    if norm > 0:
        vec = vec / norm
    return vec


@dataclass
class RagNeighbor:
    index: int
    formula: str
    score: float


@dataclass
class RagFusionResult:
    rag_used: bool
    answer: str
    property_key: str | None = None
    model_answer: str = ""
    neighbors: list[RagNeighbor] = field(default_factory=list)


class RagStore:
    def __init__(
        self,
        train_db_path: str | None = None,
        top_k: int = 2,
    ) -> None:
        self.train_db_path = self._resolve_path(train_db_path)
        self.top_k = max(1, top_k)
        self._samples: list[dict] = []
        self._vectors: np.ndarray | None = None
        self._ready = False
        self._error: str | None = None
        self._index_done = 0
        self._index_total = 0
        self._index_building = False

    @staticmethod
    def _resolve_path(path: str | None) -> Path | None:
        if not path:
            return None
        p = Path(path)
        if not p.is_absolute():
            p = (_CODE_ROOT / p).resolve()
        return p

    @property
    def enabled(self) -> bool:
        return self.train_db_path is not None

    @property
    def ready(self) -> bool:
        return self._ready

    @property
    def error(self) -> str | None:
        return self._error

    @property
    def train_size(self) -> int:
        return len(self._samples)

    def status(self) -> dict:
        total = self._index_total or len(self._samples)
        done = self._index_done
        return {
            "enabled": self.enabled,
            "ready": self.ready,
            "train_db": str(self.train_db_path) if self.train_db_path else "",
            "train_size": len(self._samples) or total,
            "top_k": self.top_k,
            "error": self.error or "",
            "index_building": self._index_building,
            "index_done": done,
            "index_total": total,
            "index_remaining": max(0, total - done) if total else 0,
        }

    def ensure_ready(self, model) -> None:
        if self._ready or not self.enabled:
            return
        if self._index_building:
            return
        if self.train_db_path is None or not self.train_db_path.is_file():
            self._error = f"RAG 训练库不存在: {self.train_db_path}"
            log.warning(self._error)
            return

        self._error = None
        cache_path = Path(str(self.train_db_path) + ".rag_emb.npz")
        partial_path = Path(str(self.train_db_path) + ".rag_emb.partial.npz")
        try:
            with open(self.train_db_path, "rb") as f:
                raw = pickle.load(f)
            if isinstance(raw, dict):
                self._samples = list(raw.values())
            else:
                self._samples = list(raw)
            if not self._samples:
                raise RuntimeError("训练库为空")

            n_total = len(self._samples)
            self._index_total = n_total

            if cache_path.is_file():
                cached = np.load(cache_path, allow_pickle=False)
                if int(cached["size"]) == n_total:
                    self._vectors = cached["vectors"]
                    self._ready = True
                    self._index_done = n_total
                    self._index_building = False
                    log.info("RAG 索引已从缓存加载: %s (%d)", cache_path.name, n_total)
                    return

            start_i = 0
            vectors = np.zeros((n_total, EMBED_DIM), dtype=np.float32)
            if partial_path.is_file():
                partial = np.load(partial_path, allow_pickle=False)
                if int(partial["size"]) == n_total:
                    done = int(partial["done"])
                    if 0 < done < n_total:
                        vectors[:done] = partial["vectors"][:done]
                        start_i = done
                        log.info("RAG 从断点续建: %d/%d", start_i, n_total)

            self._index_building = True
            self._index_done = start_i
            log.info("RAG 正在构建结构 embedding 索引（%d 条，从 %d 开始）…", n_total, start_i)

            for i in range(start_i, n_total):
                sample = self._samples[i]
                structure = sample.get("structure")
                if structure is None:
                    vectors[i] = 0.0
                else:
                    vectors[i] = _structure_vector(model, structure)
                self._index_done = i + 1
                if (i + 1) % 500 == 0:
                    log.info("RAG 索引进度 %d/%d", i + 1, n_total)
                if (i + 1) % 2000 == 0:
                    np.savez_compressed(
                        partial_path,
                        vectors=vectors,
                        done=np.array(i + 1),
                        size=np.array(n_total),
                    )

            self._vectors = vectors
            np.savez_compressed(
                cache_path,
                vectors=self._vectors,
                size=np.array(n_total),
            )
            if partial_path.is_file():
                partial_path.unlink()
            self._ready = True
            self._index_building = False
            self._error = None
            log.info("RAG 索引就绪: %d 条，缓存 %s", n_total, cache_path.name)
        except Exception as e:  # noqa: BLE001
            self._index_building = False
            self._error = str(e)
            log.exception("RAG 索引构建失败")

    def search(self, model, structure, k: int | None = None) -> list[RagNeighbor]:
        if not self._ready or self._vectors is None:
            return []
        k = k or self.top_k
        query = _structure_vector(model, structure)
        scores = self._vectors @ query
        k = min(k, len(scores))
        if k <= 0:
            return []
        top_idx = np.argpartition(-scores, k - 1)[:k]
        top_idx = top_idx[np.argsort(-scores[top_idx])]
        out: list[RagNeighbor] = []
        for idx in top_idx:
            sample = self._samples[int(idx)]
            struct = sample.get("structure")
            formula = struct.composition.reduced_formula if struct is not None else "?"
            out.append(
                RagNeighbor(
                    index=int(idx),
                    formula=formula,
                    score=float(scores[int(idx)]),
                )
            )
        return out

    def _neighbors_data(self, neighbors: list[RagNeighbor]) -> list[dict]:
        rows = []
        for n in neighbors:
            if n.index < 0 or n.index >= len(self._samples):
                continue
            rows.append(self._samples[n.index])
        return rows

    def fuse_answer(self, en_prompt: str, model_answer: str, neighbors: list[RagNeighbor]) -> RagFusionResult:
        if not neighbors:
            return RagFusionResult(rag_used=False, answer=model_answer, model_answer=model_answer)

        prompt = (en_prompt or "").lower()
        refs = self._neighbors_data(neighbors)
        if len(refs) < 1:
            return RagFusionResult(rag_used=False, answer=model_answer, model_answer=model_answer)

        r1 = refs[0]
        r2 = refs[1] if len(refs) > 1 else refs[0]

        if "magnetic order" in prompt:
            pred_label = _mag_label_mapping_text(model_answer)
            r1_label = _mag_label_to_number(r1.get("magnetic_order"))
            r2_label = _mag_label_to_number(r2.get("magnetic_order"))
            votes = Counter([l for l in [pred_label, r1_label, r2_label] if l is not None])
            if votes:
                top = votes.most_common(1)[0][0]
                inv = {0: "FM", 1: "NM", 2: "AFM", 3: "FiM", 4: "unknown"}
                ans = f"The magnetic order of the material is {inv.get(top, 'unknown')}."
                return self._result("magnetic_order", ans, model_answer, neighbors)

        for spec in PROPERTY_SPECS:
            if spec.key == "magnetic_order":
                continue
            if not all(token in prompt for token in spec.prompt_match):
                continue
            if spec.kind == "numeric":
                ans = rag_fuse_numeric(spec, model_answer, r1, r2, _get_first_float)
            elif spec.kind == "boolean":
                ans = rag_fuse_boolean(spec, model_answer, r1, r2, _vote_boolean, _contains)
            else:
                continue
            if ans:
                return self._result(spec.key, ans, model_answer, neighbors)

        return RagFusionResult(rag_used=False, answer=model_answer, model_answer=model_answer, neighbors=neighbors)

    def _result(
        self,
        key: str,
        answer: str,
        model_answer: str,
        neighbors: list[RagNeighbor],
    ) -> RagFusionResult:
        return RagFusionResult(
            rag_used=True,
            property_key=key,
            answer=answer,
            model_answer=model_answer,
            neighbors=neighbors,
        )

    def format_reply(self, fusion: RagFusionResult) -> str:
        if not fusion.rag_used or not fusion.neighbors:
            return fusion.answer
        refs = "，".join(
            f"{n.formula}(sim={n.score:.2f})" for n in fusion.neighbors[: self.top_k]
        )
        return f"{fusion.answer}\n[RAG 参考相似材料: {refs}]"


def build_rag_store() -> RagStore:
    enabled = os.environ.get("MATTERCHAT_RAG_ENABLED", "false").lower() in ("1", "true", "yes", "on")
    if not enabled:
        return RagStore(train_db_path=None)
    train_path = os.environ.get(
        "MATTERCHAT_RAG_TRAIN_DB",
        "./data_sample/Material_data_postprocess1_out_correct_train.pkl",
    )
    top_k = int(os.environ.get("MATTERCHAT_RAG_TOP_K", "2"))
    return RagStore(train_db_path=train_path, top_k=top_k)
