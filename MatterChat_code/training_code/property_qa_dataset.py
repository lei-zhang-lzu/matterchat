"""从 MatterChat pkl 构建单性质或多性质问答训练集。"""
from __future__ import annotations

import pickle
import random
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

from property_specs import PROPERTY_SPECS, PropertySpec, get_property_spec


def load_material_pkl(path: str | Path) -> dict[str, dict[str, Any]]:
    with open(path, "rb") as f:
        data = pickle.load(f)
    if isinstance(data, dict):
        return data
    if isinstance(data, list):
        return {str(i): item for i, item in enumerate(data)}
    raise TypeError(f"不支持的 pkl 类型: {type(data)}")


class PropertyQADataset(Dataset):
    """每条样本 = 一个 (structure, 英文问题, 英文答案) 三元组。"""

    def __init__(
        self,
        pkl_path: str | Path,
        property_keys: list[str] | None = None,
        skip_missing: bool = True,
        seed: int = 23,
    ) -> None:
        self.samples_dict = load_material_pkl(pkl_path)
        keys = property_keys or [s.key for s in PROPERTY_SPECS]
        self.specs: list[PropertySpec] = []
        for key in keys:
            spec = get_property_spec(key)
            if spec is None:
                raise KeyError(f"未知性质 key: {key}，请在 property_specs.py 注册")
            self.specs.append(spec)

        self.rows: list[dict[str, Any]] = []
        for sample_id, sample in self.samples_dict.items():
            structure = sample.get("structure")
            if structure is None:
                continue
            for spec in self.specs:
                if spec.pkl_field not in sample and skip_missing:
                    continue
                answer = spec.training_answer(sample)
                if not answer:
                    continue
                self.rows.append(
                    {
                        "sample_id": sample_id,
                        "structure": structure,
                        "text_input": spec.prompt_en,
                        "text": answer,
                        "property_key": spec.key,
                    }
                )

        random.Random(seed).shuffle(self.rows)
        if not self.rows:
            raise RuntimeError(
                "训练集为空：请确认 pkl 含 structure，且已有所需性质标签字段。"
                "例如 gibbs_free_energy 需先用 scripts/extend_material_pkl.py 合并。"
            )

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.rows[idx]


def collate_property_qa(batch: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "structure": [item["structure"] for item in batch],
        "text_input": [item["text_input"] for item in batch],
        "text": [item["text"] for item in batch],
        "property_key": [item["property_key"] for item in batch],
        "sample_id": [item["sample_id"] for item in batch],
    }
