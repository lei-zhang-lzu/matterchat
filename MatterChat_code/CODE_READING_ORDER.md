# MatterChat 代码阅读顺序与备注

> 目标：按「先跑通 → 再懂数据流 → 再懂桥接 → 最后训练」的顺序读代码。  
> 建议边读边对照：`CIF + 英文 prompt → generate() → 文本答案`。

---

## 总览：数据怎么流

```
CIF / Structure
    → CHGNet.predict_structure_embedding   # 结构向量（冻结）
    → Q-Former + query_tokens              # 桥接（可训）
    → llm_proj                             # 投到 LLM 隐空间
    → 与 prompt token 拼接
    → Mistral generate / forward(loss)     # LLM（冻结）
    → 文本答案 / train_loss
```

**桥接 = `query_tokens` + `Qformer` + `llm_proj`。**  
官方权重：`model_weight/model_weights.ckpt`。

---

## 推荐阅读顺序（共 10 步）

### 第 0 步：项目地图（10 分钟）

| 文件 | 读什么 |
|------|--------|
| `README.md` | 目录与脚本列表 |
| 本文 `CODE_READING_ORDER.md` | 路线图 |
| `config/inference_MatterChat.yaml` | 设备、权重、LLM、query 数 |

**跳过：** `Model/modeling_mistral.py`、`configuration_mistral.py`（HF 风格大文件，当黑盒即可）。

---

### 第 1 步：从推理入口看清「怎么用」（必读）

| 顺序 | 文件 | 重点 |
|------|------|------|
| 1 | `inference_cif_fig2.py` | 加载 ckpt → `generate({material_sample, prompt})` → 写 `output_dir` |
| 2 | `config/inference_MatterChat.yaml` | 路径是否指向本地 `model_weight` |
| 3 | `output_dir/conversation_log_*.out` | 看输入输出长什么样 |

读懂一行即可：

```python
material_model.model.generate({"material_sample": structure, "prompt": prompt})
```

---

### 第 2 步：主模型骨架（桥接所在）

| 顺序 | 文件 | 重点 |
|------|------|------|
| 1 | `Model/material_Q_former_LLM.py` | `Blip2Base`：CHGNet、BERT tokenizer、Q-Former 初始化 |
| 2 | `Model/material_Q_Former_LLM_complete.py` | `Blip2MistralInstruct`：组装三件套；**`forward` / `generate`** |

阅读建议：

1. 先读 `__init__`：谁冻结、谁可训。  
2. 再读 `generate`（推理路径，比 `forward` 更直观）。  
3. 最后读 `forward`（训练 loss：答案部分算 CE，结构/问题部分 label=-100）。

---

### 第 3 步：结构编码器（可选深入）

| 顺序 | 文件 | 重点 |
|------|------|------|
| 1 | `Model/chgnet_lib/model/model_embedding.py` | `CHGNet.load()`、`predict_structure_embedding` |
| 2 | `Model/chgnet_lib/graph/converter.py` | Structure → 图 |

不必一次读完整个 `chgnet_lib/`。

---

### 第 4 步：Q-Former 实现细节（做自己的桥时必读）

| 顺序 | 文件 | 重点 |
|------|------|------|
| 1 | `Model/material_Q_former_base.py` | 带 cross-attention 的 Bert；query 如何看 `encoder_hidden_states` |
| 2 | 回到 `complete.py` 里 `llm_proj` | Q-Former 隐维 → Mistral 隐维 |

---

### 第 5 步：批量评测与 RAG（第二优先级）

| 顺序 | 文件 | 重点 |
|------|------|------|
| 1 | `inference_MatterChat_fig5.py` | 验证集多任务准确率 / MSE |
| 2 | `config/inference_MatterChat_RAG.yaml` | 多了 train_db、val_rag |
| 3 | `inference_MatterChat_RAG_fig5.py` | 相似材料检索 + 投票/增强 |

**中文化不必从这里改起。**

---

### 第 6 步：工具与基类

| 文件 | 用途 |
|------|------|
| `util_com/com_util.py` | `pad_tensors`、解析数值、MSE 等 |
| `Model/base_model.py` | `load_checkpoint` 等通用加载 |
| `util_com/utils.py` | 下载/路径工具（含 Google Drive 辅助） |

---

### 第 7 步：训练（要自己训桥时再读）

| 文件 | 注意 |
|------|------|
| `training_code/train_matterchat.py` | stage2 问答训练；路径是作者集群绝对路径，需改成本地 |
| 缺失依赖 | `material_dataset.MT_dataset_stage_2`、`util_com.optimizer_custom` **不在本开源包**，需自写 Dataset |

训练一步在做什么：结构 → CHGNet embedding → `forward` → `loss` → AdamW。

---

### 第 8 步：其他脚本（按需）

| 文件 | 用途 |
|------|------|
| `inference_cif_fig3.py` | 更多 CIF 对话 |
| `inference_vis_fig4.py` | 相似性可视化（SOAP 等，偏分析） |
| `training_code/chgnet_*.py` / `mace_*.py` / `schnet_*.py` | 对比用的纯 GNN 基线，不是 MatterChat 主线 |

---

## 按目标选读

| 你的目标 | 最少阅读集 |
|----------|------------|
| 只会跑推理 | yaml → `inference_cif_fig2.py` → `generate` |
| 搞懂桥接 | `material_Q_former_LLM.py` → `complete.py` 的 init/generate/forward |
| 换自己的桥 / 重训 | 上面 + `train_matterchat.py` + 自写 Dataset |
| 上中文界面 | 先搞懂 `generate` 的英文 prompt；外挂翻译/模板，**先别改 RAG** |
| 改结构编码器 | `model_embedding.py` + `init_Qformer(..., vision_width=...)` |

---

## 目录职责速查

```
MatterChat_code/
├── config/              # 推理超参与路径
├── data_sample/         # 示例 CIF、部分 pkl
├── Model/               # ★ 模型核心（先读这里）
├── model_weight/        # Mistral / BERT / ckpt（大文件）
├── inference_*.py       # ★ 推理入口（从 fig2 开始）
├── inference_log/       # 论文参考输出
├── output_dir/          # 你本地跑出来的结果
├── training_code/       # 训练参考（不完整依赖）
├── util_com/            # 工具
└── conda_env.yaml       # 环境
```

---

## 读代码时的检查清单

- [ ] 能说出冻结的是谁、训练的是谁  
- [ ] 能画出 `generate` 里「结构 token 拼在 prompt 前面」  
- [ ] 知道 `text_input` = 问题、`text` = 答案（训练）  
- [ ] 知道 ckpt 扩展名实际是 `.ckpt`（不是 README 里的 `.pkl`）  
- [ ] 知道官方问答是英文模板句式  

---

## 建议不要一上来精读的文件

1. `Model/modeling_mistral.py`（整份 LLM 实现）  
2. 全部 `chgnet_lib` 源码（先会调用 embedding 即可）  
3. `inference_log/*.out` 超长日志（只需抽样对照）  
```
