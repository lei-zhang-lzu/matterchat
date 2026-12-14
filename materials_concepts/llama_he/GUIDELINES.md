# 高熵语料：Llama 风格概念标注规范

对齐 [materials_concept_extraction](https://github.com/aimat-lab/materials_concept_extraction) 与 Marwitz 论文的抽取约定。目标是产出可微调的 `id,tags,abstract` 表，而不是继续用 RAKE。

## 文件格式

`data/llama_he/annotate_50.txt` 中每篇一块：

```
W4281560890

<title + abstract wrapped to 80 cols>

§
#hint rake phrase here   ← 可删；以 # 开头的行解析时忽略
high entropy alloy aerogel
electrocatalytic performance
§

================================================================================
```

- 概念**一行一个**，写在两个 `§` 之间  
- 解析脚本会：小写、去首尾空白、把 `-` 换成空格（化学式里尽量不要写会误伤的连字符，或标完后再检查）

## 必守规则（与官方 system prompt 一致）

1. 只抽摘要里**确实出现或可直接名义化**的概念；不要发明摘要没有的应用/机理。  
2. 输出短语列表；同一概念只出现一次。  
3. **复数 → 单数**：`tungsten-copper composites` → `tungsten copper composite`。  
4. 去掉无意义标点；化学式数字/点保留：`sn3.0ag0.5cu` 可留。  
5. 并列拆开：`gold and titanium plating` → `gold plating` + `titanium plating`。  
6. **不要**抽过于泛的单词：`alloy` / `material` / `property` / `result` 单独不要；`mechanical property` 这类可保留（论文示例里有）。  
7. 允许轻度 paraphrasing / 名义化（`mixed powders are heated` → `mixed powder heating`），这是 Llama 概念相对 RAKE 的核心差别。  
8. 单元素化学式一般交给 `elements` 列；短语里的合金/化合物名可以留。

## 和 RAKE 的差别（标的时候对照 #hint）

| 常见 RAKE 噪声 | 应怎么处理 |
|--|--|
| `much higher` / `promising new material` | 删 |
| `situ fourier transform infrared` | 改成完整、可读概念，如 `in situ fourier transform infrared spectroscopy`（若摘要支持） |
| 碎片化近义重复 | 合并为一条规范短语 |
| 只有统计显著性、无材料语义 | 删 |

## 建议节奏

1. 先标 **10 篇**统一口径，再继续到 50。  
2. 50 篇通过 `parse_annotations.py` 后，可再抽 50–100 篇用 API/小模型打草稿，人工改正（官方 fine_tuning 迭代）。  
3. 累计约 **100–200** 条高质量 `train.csv` 后再跑 `train_qlora.py`。

## 官方示例（材料科学，非高熵）

见同级仓库 `materials_concept_extraction/data/train.csv` 与 `tagging/chatgpt-prompt.txt`。标之前先读 2–3 条官方样本对齐风格。
