"""按晶体结构指纹缓存已问答性质，相同 CIF/结构重复提问时跳过 GPU 推理。"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any

log = logging.getLogger("matterchat-api")

_CODE_ROOT = Path(__file__).resolve().parent.parent


def structure_fingerprint(structure) -> str:
    """同一晶体结构（不同 session / 上传路径）得到相同指纹。"""
    try:
        s = structure.copy()
        s.merge_sites(tol=1e-4, mode="delete")
    except Exception:  # noqa: BLE001
        s = structure

    sites = sorted(
        (
            str(site.specie),
            tuple(round(float(x), 5) for x in site.frac_coords),
        )
        for site in s
    )
    lat = tuple(round(float(x), 5) for row in s.lattice.matrix.tolist() for x in row)
    payload = json.dumps({"sites": sites, "lat": lat}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def _prompt_key(en_prompt: str, use_rag: bool) -> str:
    return f"{(en_prompt or '').strip().lower()}|rag={1 if use_rag else 0}"


class PropertyCache:
    def __init__(self, cache_dir: Path | None = None) -> None:
        self._lock = threading.Lock()
        self._mem: dict[str, dict[str, dict]] = {}
        self.cache_dir = cache_dir
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def from_env() -> PropertyCache:
        enabled = os.environ.get("MATTERCHAT_PROPERTY_CACHE", "1").lower() in (
            "1",
            "true",
            "yes",
            "on",
        )
        if not enabled:
            return PropertyCache(cache_dir=None)
        raw = os.environ.get(
            "MATTERCHAT_PROPERTY_CACHE_DIR",
            "./output_dir/property_cache",
        )
        p = Path(raw)
        if not p.is_absolute():
            p = (_CODE_ROOT / p).resolve()
        return PropertyCache(cache_dir=p)

    def status(self) -> dict:
        with self._lock:
            n_struct = len(self._mem)
            n_entries = sum(len(v) for v in self._mem.values())
        return {
            "enabled": self.cache_dir is not None,
            "dir": str(self.cache_dir) if self.cache_dir else "",
            "structures": n_struct,
            "entries": n_entries,
        }

    def _load_disk(self, fp: str) -> dict[str, dict]:
        if not self.cache_dir:
            return {}
        path = self.cache_dir / f"{fp}.json"
        if not path.is_file():
            return {}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception as e:  # noqa: BLE001
            log.warning("读取性质缓存失败 %s: %s", path.name, e)
            return {}

    def _save_disk(self, fp: str, bucket: dict[str, dict]) -> None:
        if not self.cache_dir:
            return
        path = self.cache_dir / f"{fp}.json"
        try:
            path.write_text(json.dumps(bucket, ensure_ascii=False, indent=0), encoding="utf-8")
        except Exception as e:  # noqa: BLE001
            log.warning("写入性质缓存失败 %s: %s", path.name, e)

    def get(self, structure, en_prompt: str, use_rag: bool) -> dict | None:
        if self.cache_dir is None:
            return None
        fp = structure_fingerprint(structure)
        key = _prompt_key(en_prompt, use_rag)
        with self._lock:
            bucket = self._mem.get(fp)
            if bucket is None:
                bucket = self._load_disk(fp)
                self._mem[fp] = bucket
            entry = bucket.get(key)
            if entry:
                return dict(entry)
        return None

    def set(self, structure, en_prompt: str, use_rag: bool, result: dict) -> None:
        if self.cache_dir is None:
            return
        fp = structure_fingerprint(structure)
        key = _prompt_key(en_prompt, use_rag)
        entry = {
            "en_prompt": result.get("en_prompt", en_prompt),
            "mapped": bool(result.get("mapped")),
            "answer": result.get("answer", ""),
            "model_answer": result.get("model_answer", ""),
            "rag_used": bool(result.get("rag_used")),
            "rag_property": result.get("rag_property"),
            "rag_neighbors": result.get("rag_neighbors") or [],
            "cached_at": time.time(),
        }
        with self._lock:
            bucket = self._mem.setdefault(fp, self._load_disk(fp))
            bucket[key] = entry
            self._save_disk(fp, bucket)

    @staticmethod
    def decorate_hit(answer: str, zh: bool) -> str:
        hint = "[已缓存，相同结构无需重复推理]" if zh else "[Cached — same structure]"
        if hint in (answer or ""):
            return answer
        return f"{answer}\n{hint}"
