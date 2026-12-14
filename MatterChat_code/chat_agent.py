#!/usr/bin/env python
"""
MatterChat 交互式对话 Agent

加载一次模型，对指定 CIF 结构循环问答。

用法（在 MatterChat_code 目录下）:
  conda activate test_env
  python chat_agent.py
  python chat_agent.py --cif data_sample/Si.cif
  python chat_agent.py --cif data_sample/mp10198.cif --zh

命令:
  /load <cif路径>   切换材料
  /fetch <化学式|mp-id> [序号]  从 Materials Project 查询并下载 CIF（需 MP_API_KEY）
  /cif              显示当前 CIF
  /help             帮助
  /quit             退出

直接输入问题即可（英文最稳；加 --zh 时尝试中文关键词→英文模板）。
中文也可: 「下载 Fe2O3 的 cif」「获取 mp-149 结构」。
"""
from __future__ import annotations

import argparse
import logging
import os
import re
import sys
import warnings
from datetime import datetime
from typing import Any

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
for _logger_name in ("lightning_fabric", "pytorch_lightning"):
    logging.getLogger(_logger_name).setLevel(logging.ERROR)

from transformers.utils import logging as hf_logging

hf_logging.set_verbosity_error()

import torch
import yaml
import pytorch_lightning as pl
from pymatgen.io.cif import CifParser

from Model.material_Q_Former_LLM_complete import Blip2MistralInstruct
from property_specs import format_property_answer, match_property_spec, zh_to_en_prompt as _prop_zh_to_en
from gibbs_sisso import (
    format_gibbs_answer,
    is_element_structure,
    parse_temperature_k,
    resolve_gibbs_pipeline,
)
from oxide_melting import format_melting_answer, melting_enabled, predict_melting
from thermal_conductivity import estimate_thermal_conductivity, format_kappa_answer, kappa_enabled

_SCRIPTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "scripts")
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)
import fetch_mp_structure as mp_fetch  # noqa: E402


# 中文关键词 → 英文 prompt（性质类见 property_specs.py）
EXTRA_ZH_TO_EN_PROMPTS: list[tuple[list[str], str]] = [
    (["化学式", "分子式", "formula"], "what is the chemical formula of this material?"),
    (["空间群"], "what is the space group of this material?"),
    (["晶系", "晶体系统"], "Can you describe this material in term of its chemical formula, space group and crystal system?"),
    (["为什么不稳定", "为何不稳定", "不稳定原因"], "Q: Why is this material not stable?"),
    (["描述", "介绍"], "Can you describe this material in term of its chemical formula and space group?"),
]


class MaterialLightningModule(pl.LightningModule):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, batch, embedding_list, embedding_mask):
        return self.model(batch, embedding_list, embedding_mask, self.device)


def load_structure(cif_path: str):
    parser = CifParser(cif_path)
    if hasattr(parser, "parse_structures"):
        structures = parser.parse_structures(primitive=True)
    else:
        structures = parser.get_structures()
    if not structures:
        raise ValueError(f"无法从 CIF 解析结构: {cif_path}")
    return structures[0]


def load_material_model(config_path: str = "./config/inference_MatterChat.yaml"):
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    device = torch.device(config["device"] if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    base_model = Blip2MistralInstruct(
        llm_model=config["llm_model_path"],
        num_query_token=config["num_query_token"],
        max_txt_len=config["max_txt_len"],
        max_output_txt_len=config["max_output_txt_len"],
    )

    module = MaterialLightningModule.load_from_checkpoint(
        config["ckpt_path"],
        model=base_model,
    )
    module.eval()
    if torch.cuda.is_available() and str(device).startswith("cuda"):
        module.cuda()
    return module, config


def zh_to_en_prompt(text: str) -> tuple[str, bool]:
    """若匹配中文模板则返回英文 prompt，否则原样返回（假定已是英文）。"""
    en, mapped = _prop_zh_to_en(text)
    if mapped:
        return en, True
    t = text.strip()
    for keywords, en_prompt in EXTRA_ZH_TO_EN_PROMPTS:
        if any(kw in t for kw in keywords):
            return en_prompt, True
    if re.search(r"[\u4e00-\u9fff]", t):
        return t, False
    return t, True


def _first_float(text: str) -> float | None:
    match = re.search(r"-?\d+\.\d+", text or "")
    if match:
        return float(match.group(0))
    match = re.search(r"-?\d+", text or "")
    if match:
        return float(match.group(0))
    return None


def _has_energy_unit(text: str) -> bool:
    return bool(re.search(r"eV\s*(/atom)?", text or "", re.IGNORECASE))


def ask(
    model: MaterialLightningModule,
    structure,
    prompt: str,
    *,
    num_beams: int = 5,
    max_length: int = 256,
    material_embed=None,
) -> tuple[str, Any]:
    """推理问答。返回 (答案, material_embed) 供会话缓存复用。"""
    blip = model.model
    if material_embed is None:
        material_embed = blip.material_encoder.predict_structure_embedding(structure).unsqueeze(0)
    elif material_embed.dim() == 2:
        material_embed = material_embed.unsqueeze(0)

    samples = {
        "material_sample": structure,
        "prompt": prompt,
        "material_embed": material_embed,
    }
    outputs = blip.generate(
        samples,
        num_beams=num_beams,
        max_length=max_length,
    )
    return outputs[0].strip(), material_embed


def parse_fetch_natural_language(text: str) -> tuple[str, int, bool] | None:
    """识别「下载 Fe2O3」「获取 mp-149 结构」等自然语言。"""
    t = text.strip()
    pick = 1
    list_only = False

    m = re.search(
        r"(?:下载|获取|查询并下载|拉取|fetch|download)\s+("
        r"mp-?\d+|[A-Za-z0-9\.]+)\s*(?:的)?\s*(?:cif|结构|材料)?",
        t,
        flags=re.I,
    )
    if not m:
        return None

    query = m.group(1)
    if re.search(r"(?:列出|列表|有哪些|list)", t, flags=re.I):
        list_only = True

    pick_m = re.search(r"第\s*(\d+)\s*条?", t)
    if not pick_m:
        pick_m = re.search(r"(?:选|选择)\s*(\d+)", t)
    if pick_m:
        pick = int(pick_m.group(1))
    return query, pick, list_only


def parse_fetch_command(text: str) -> tuple[str, int, bool] | None:
    """解析 /fetch Fe2O3 [序号] [--list]。"""
    body = text[len("/fetch"):].strip()
    if not body:
        return None

    list_only = False
    if "--list" in body:
        list_only = True
        body = body.replace("--list", "").strip()

    parts = body.split()
    if not parts:
        return None

    query = parts[0]
    pick = 1
    if len(parts) >= 2 and parts[1].isdigit():
        pick = int(parts[1])
    return query, pick, list_only


def handle_mp_fetch(
    query: str,
    api_key: str,
    out_dir: str,
    pick: int = 1,
    list_only: bool = False,
) -> tuple[str | None, Any | None, list[mp_fetch.MPMaterialHit], str | None, float | None]:
    """从 MP 按化学式或 mp-id 下载 CIF。返回 (cif_path, structure, hits, mp_id, formation_energy)。"""
    if mp_fetch.is_mp_id(query):
        mp_id, out_path, structure, formation_energy = mp_fetch.fetch_and_save_by_id(
            query, api_key, out_dir=out_dir
        )
        hit = mp_fetch.MPMaterialHit(
            material_id=mp_id,
            formula_pretty=structure.composition.reduced_formula,
            space_group=structure.get_space_group_info()[0],
            energy_above_hull=None,
            is_stable=None,
            formation_energy_per_atom=formation_energy,
        )
        print(f"已下载 {mp_id} -> {out_path}")
        print(f"Formula: {structure.composition.reduced_formula}  SG: {hit.space_group}")
        if formation_energy is not None:
            print(f"Formation energy: {formation_energy:.5f} eV/atom")
        return out_path, structure, [hit], mp_id, formation_energy

    hits = mp_fetch.search_by_formula(query, api_key)
    if not hits:
        raise RuntimeError(f"Materials Project 未找到化学式 {query!r}")

    print(mp_fetch.format_hits(hits))
    if list_only:
        return None, None, hits, None, None

    mp_id, out_path, structure, _, formation_energy = mp_fetch.fetch_and_save_by_formula(
        query, api_key, out_dir=out_dir, pick=pick
    )
    print(f"已选择 [{pick}] {mp_id} -> {out_path}")
    print(f"Formula: {structure.composition.reduced_formula}  SG: {structure.get_space_group_info()[0]}")
    if formation_energy is not None:
        print(f"Formation energy: {formation_energy:.5f} eV/atom")
    return out_path, structure, hits, mp_id, formation_energy


def print_help(zh_mode: bool) -> None:
    print("\n--- MatterChat 对话 ---")
    print("  直接输入问题")
    print("  /load <cif>   切换材料")
    print("  /fetch <化学式|mp-id> [序号] [--list]  从 MP 下载 CIF（需 MP_API_KEY）")
    print("  /cif          当前 CIF 路径")
    print("  /help         本帮助")
    print("  /quit         退出")
    if zh_mode:
        print("  中文模式: 含「带隙」「形成能」「凸包」「稳定」「自由能」等关键词会自动映射为英文模板")
        print("  也可说: 下载 Fe2O3 的 cif / 获取 mp-149 结构")
    else:
        print("  建议使用英文，例如: What is the bandgap of this material?")
    print("---\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="MatterChat 交互式对话")
    parser.add_argument("--cif", default="./data_sample/mp10198.cif", help="初始 CIF 路径")
    parser.add_argument("--config", default="./config/inference_MatterChat.yaml")
    parser.add_argument("--zh", action="store_true", help="启用中文关键词→英文模板")
    parser.add_argument(
        "--log",
        default="./output_dir/conversation_log_chat.out",
        help="对话记录保存路径",
    )
    parser.add_argument(
        "--mp-out-dir",
        default="./data_sample",
        help="/fetch 下载 CIF 的默认目录",
    )
    parser.add_argument(
        "--mp-api-key",
        default="",
        help="Materials Project API Key（默认读环境变量 MP_API_KEY）",
    )
    args = parser.parse_args()

    mp_api_key = mp_fetch.get_api_key(args.mp_api_key)
    if not mp_api_key:
        print("提示: 未设置 MP_API_KEY，/fetch 与「下载 xx 的 cif」不可用。")

    if not os.path.isfile(args.cif):
        print(f"错误: CIF 不存在: {args.cif}", file=sys.stderr)
        print("可先运行: python scripts/fetch_mp_structure.py mp-149 -o data_sample/Si.cif")
        sys.exit(1)

    print("Loading MatterChat model (first run may take several minutes)...")
    model, _ = load_material_model(args.config)
    print("Model loaded!\n")

    cif_path = os.path.abspath(args.cif)
    structure = load_structure(cif_path)
    print(f"Material loaded: {cif_path}")
    print(f"Formula: {structure.composition.reduced_formula}\n")
    print_help(args.zh)

    os.makedirs(os.path.dirname(os.path.abspath(args.log)) or ".", exist_ok=True)
    log_lines: list[str] = [
        f"# MatterChat chat session {datetime.now().isoformat(timespec='seconds')}",
        f"# CIF: {cif_path}",
        "",
    ]

    pending_mp_hits: list[mp_fetch.MPMaterialHit] = []
    material_embed = None
    material_id: str | None = None
    formation_energy_per_atom: float | None = None

    while True:
        try:
            user_input = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            break

        if not user_input:
            continue

        cmd = user_input.lower()
        if cmd in ("/quit", "/exit", "/q", "quit", "exit"):
            print("Bye.")
            break
        if cmd == "/help":
            print_help(args.zh)
            continue
        if cmd == "/cif":
            print(f"Current CIF: {cif_path}")
            continue
        if user_input.startswith("/load"):
            parts = user_input.split(maxsplit=1)
            if len(parts) < 2:
                print("用法: /load data_sample/Si.cif")
                continue
            new_path = parts[1].strip().strip('"').strip("'")
            if not os.path.isfile(new_path):
                print(f"文件不存在: {new_path}")
                continue
            try:
                structure = load_structure(new_path)
                material_embed = None
                material_id = None
                formation_energy_per_atom = None
                cif_path = os.path.abspath(new_path)
                print(f"Loaded: {cif_path}  ({structure.composition.reduced_formula})")
                log_lines.append(f"\n# switched CIF: {cif_path}\n")
            except Exception as e:
                print(f"加载失败: {e}")
            continue

        if user_input.startswith("/fetch"):
            if not mp_api_key:
                print("错误: 请先设置环境变量 MP_API_KEY 或 --mp-api-key")
                continue
            parsed = parse_fetch_command(user_input)
            if not parsed:
                print("用法: /fetch Fe2O3 [序号] [--list]  或  /fetch mp-149")
                continue
            query, pick, list_only = parsed
            try:
                out_path, new_structure, hits, new_mp_id, new_fe = handle_mp_fetch(
                    query, mp_api_key, args.mp_out_dir, pick=pick, list_only=list_only
                )
                pending_mp_hits = hits
                if out_path and new_structure is not None:
                    structure = new_structure
                    material_embed = None
                    material_id = new_mp_id
                    formation_energy_per_atom = new_fe
                    cif_path = out_path
                    log_lines.append(f"\n# fetched from MP: {cif_path}\n")
            except Exception as e:
                print(f"MP 下载失败: {e}")
            continue

        if pending_mp_hits and user_input.isdigit():
            if not mp_api_key:
                print("错误: 请先设置 MP_API_KEY")
                continue
            pick = int(user_input)
            if pick < 1 or pick > len(pending_mp_hits):
                print(f"请输入 1-{len(pending_mp_hits)} 之间的序号")
                continue
            chosen = pending_mp_hits[pick - 1]
            try:
                mp_id, out_path, new_structure, formation_energy = mp_fetch.fetch_and_save_by_id(
                    chosen.material_id, mp_api_key, out_dir=args.mp_out_dir
                )
                if formation_energy is None and chosen.formation_energy_per_atom is not None:
                    formation_energy = float(chosen.formation_energy_per_atom)
                structure = new_structure
                material_embed = None
                material_id = mp_id
                formation_energy_per_atom = formation_energy
                cif_path = out_path
                print(f"已选择 [{pick}] {mp_id} -> {out_path}")
                log_lines.append(f"\n# fetched from MP: {cif_path}\n")
            except Exception as e:
                print(f"MP 下载失败: {e}")
            continue

        fetch_nl = parse_fetch_natural_language(user_input)
        if fetch_nl and mp_api_key:
            query, pick, list_only = fetch_nl
            try:
                out_path, new_structure, hits, new_mp_id, new_fe = handle_mp_fetch(
                    query, mp_api_key, args.mp_out_dir, pick=pick, list_only=list_only
                )
                pending_mp_hits = hits
                if out_path and new_structure is not None:
                    structure = new_structure
                    material_embed = None
                    material_id = new_mp_id
                    formation_energy_per_atom = new_fe
                    cif_path = out_path
                    log_lines.append(f"\n# fetched from MP ({user_input}): {cif_path}\n")
            except Exception as e:
                print(f"MP 下载失败: {e}")
            continue
        if fetch_nl and not mp_api_key:
            print("错误: 请先设置环境变量 MP_API_KEY 或 --mp-api-key")
            continue

        question = user_input
        mapped = False
        if args.zh:
            question, mapped = zh_to_en_prompt(user_input)
            if not mapped and re.search(r"[\u4e00-\u9fff]", user_input):
                print("提示: 未匹配中文模板，将原样发送（可能效果不佳）。可换英文或含「带隙」「化学式」等关键词。")

        if mapped and question != user_input:
            print(f"[EN prompt] {question}")

        spec = match_property_spec(question)
        if spec is not None and spec.key == "melting_point" and melting_enabled():
            try:
                melting = predict_melting(structure)
                answer = format_melting_answer(melting, zh=args.zh)
                print(f"MatterChat> {answer}")
                log_lines.append(f"Q ({user_input}):\n{question}\nA: {answer}\n")
                continue
            except Exception as e:
                print(f"熔点估算失败: {e}")
                continue

        if spec is not None and spec.key == "thermal_conductivity" and kappa_enabled():
            try:
                temp_k = parse_temperature_k(f"{user_input} {question}")
                kappa = estimate_thermal_conductivity(structure, temp_k=temp_k)
                answer = format_kappa_answer(kappa, zh=args.zh)
                print(f"MatterChat> {answer}")
                log_lines.append(f"Q ({user_input}):\n{question}\nA: {answer}\n")
                continue
            except Exception as e:
                print(f"热导率估算失败: {e}")
                continue

        if spec is not None and spec.key == "gibbs_free_energy":
            temp_k = parse_temperature_k(f"{user_input} {question}")
            try:
                gibbs, embed = resolve_gibbs_pipeline(
                    structure,
                    temp_k=temp_k,
                    session_fe=formation_energy_per_atom,
                    api_key=mp_api_key,
                    material_id=material_id,
                    model=model,
                    material_embed=material_embed,
                )
                if embed is not None:
                    material_embed = embed
                if (
                    not is_element_structure(structure)
                    and gibbs.formation_source in ("matterchat", "matterchat+rag")
                ):
                    formation_energy_per_atom = gibbs.formation_enthalpy_per_atom
                answer = format_gibbs_answer(gibbs, zh=args.zh)
                print(f"MatterChat> {answer}")
                log_lines.append(f"Q ({user_input}):\n{question}\nA: {answer}\n")
                continue
            except Exception as e:
                print(f"Gibbs 估算失败（形成能 → SISSO）: {e}")
                if not mp_api_key:
                    print("提示: 配置 MP_API_KEY 或确保 MatterChat 能正确回答形成能。")
                continue

        print("MatterChat> ", end="", flush=True)
        try:
            answer, material_embed = ask(model, structure, question, material_embed=material_embed)
        except Exception as e:
            print(f"推理出错: {e}")
            continue
        print(answer)

        log_lines.append(f"Q ({user_input}):\n{question}\nA: {answer}\n")

    if log_lines:
        with open(args.log, "a", encoding="utf-8") as f:
            f.write("\n".join(log_lines) + "\n")
        print(f"Log appended: {os.path.abspath(args.log)}")


if __name__ == "__main__":
    main()
