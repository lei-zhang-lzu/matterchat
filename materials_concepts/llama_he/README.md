# 高熵文献 → 真正的 Llama 概念（落地包）

当前 `high-entropy.works.csv` 的 `llama_concepts` 列是 **RAKE**。本目录把 Marwitz 官方抽取流程接到本机高熵表上。

上游参考仓库（关键文件已镜像到 `../materials_concept_extraction/`，因 git clone 不稳定）：  
https://github.com/aimat-lab/materials_concept_extraction

## 目录

| 路径 | 作用 |
|--|--|
| `GUIDELINES.md` | 中文标注规范 |
| `sample_for_annotation.py` | 从 works 分层抽 N 篇 → 标注 TXT |
| `parse_annotations.py` | 标注 TXT → `train.csv`（id,tags,abstract） |
| `draft_concepts_api.py` | 可选：OpenAI 兼容 API 打草稿，必须人工改 |
| `train_qlora.py` | 7B/8B QLoRA 微调（面向 16 GB 卡） |
| `infer_qlora.py` | 用 adapter 对 works 推理 → tags CSV |
| `apply_to_works.py` | 把 tags 写回 `llama_concepts`（先备份） |
| `../data/llama_he/` | 样本、标注、训练表落盘处 |
| `prompts/` | 官方 system / inference / training prompt |

## 推荐路径（本机 16 GB）

```text
1) 抽样标注
2) 解析成 train.csv
3) QLoRA 微调 7B/8B（不要强上 13B 全量）
4) 推理全表 → apply_to_works
5) 再走原来的构图 / MatSciBERT / MLP（新 run 名如 he8995-llama）
```

### 1. 抽样（已可直接跑）

```bash
cd materials_concepts
python llama_he/sample_for_annotation.py --n 50 --seed 42
```

产物：

- `data/llama_he/sample_50.csv`
- `data/llama_he/annotate_50.txt`（`#hint` 行为当前 RAKE，可删改）

### 2. 人工标注

打开 `annotate_50.txt`，按 `GUIDELINES.md` 在 `§...§` 之间写入概念。  
也可先 API 草稿再改：

```bash
set OPENAI_API_KEY=...
set OPENAI_BASE_URL=https://api.openai.com/v1
python llama_he/draft_concepts_api.py data/llama_he/sample_50.csv --model gpt-4o-mini
# 改正 *.draft.annotate.txt 后另存/覆盖为 annotate_50.txt
```

### 3. 解析

```bash
python llama_he/parse_annotations.py data/llama_he/annotate_50.txt
# → data/llama_he/annotate_50.train.csv
```

### 4. 微调（需 GPU + peft/bitsandbytes）

```bash
python llama_he/train_qlora.py ^
  --train-csv data/llama_he/annotate_50.train.csv ^
  --model Qwen/Qwen2.5-7B-Instruct ^
  --out-dir data/llama_he/qlora_out ^
  --epochs 4 --lr 5e-4
```

50 条只够协议验证；正式建议 ≥100（可并入官方 `materials_concept_extraction/data/train_xxl.csv` 做混合，再加高熵校正集）。

### 5. 推理与写回

```bash
python llama_he/infer_qlora.py ^
  --works data/table/high-entropy.works.csv ^
  --adapter data/llama_he/qlora_out ^
  --out-csv data/llama_he/he8995.llama_tags.csv ^
  --limit 20

# 人工抽检后全量，再：
python llama_he/apply_to_works.py data/llama_he/he8995.llama_tags.csv --mode merge
```

然后用新概念列重建图并训练，例如 `he8995-llama`（不要覆盖 `he8995c`）。

## 与官方 13B 路线的关系

| | 官方论文 | 本落地包 |
|--|--|--|
| 模型 | Llama-2-13B + 8bit LoRA | 默认 Qwen2.5-7B QLoRA（可换 Llama-3.1-8B） |
| 显存 | HPC / ≥约 24 GB | 面向 RTX 16 GB |
| 标注格式 | 完全相同 | 完全相同 |
| 下游构图 | materials_concepts | 同一套 |

若以后有 A100/云主机，仍可直接用镜像仓里的 `training/base/train.py` + Meta Llama-2-13B 权重。

## 当前状态

- [x] 官方仓关键脚本/prompt/`train.csv` 镜像  
- [x] 高熵抽样 + 标注/解析/API 草稿/QLoRA/写回脚本  
- [ ] 人工完成 ≥50 标（你来标，或 API 草稿 + 你改）  
- [ ] 微调与全表推理  
- [ ] 新概念图 + 链接模型对照 AUC  
