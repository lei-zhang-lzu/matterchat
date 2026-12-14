# 补充信息

## 普通陶瓷和普通气凝胶并入后的概念图

本补充信息只记录已经跑完的 `heplain`。文献表 `high-entropy.works.csv` 有 58,186 行。其中 8,995 行是先前的高熵快照，概念标签原样保留。另外 49,191 行在并入前没有概念标签，由已经微调好的 Qwen2.5-3B-Instruct 抽取，再经同一套修订清洗进入概念图。这个 3B 没有用这 58,186 篇重新训练。

图、向量和测试 ROC-AUC 只属于这 58,186 行。8,995 篇高熵子集上的 0.728 和 0.661 来自另一张表、另一批测试对。原文全库 mixture 的测试 AUC 约为 0.94，也不是同一次评估。这里没有专家访谈、报告生成或 Science4Cast 对照。

## 1 文献表

**补充图 1.** `heplain` 使用的文献表。8,995 篇高熵快照保留已有标签。并入普通库之前，表里另有 458 行还没有标签。普通陶瓷和普通气凝胶库新加入 48,733 行。这 49,191 行由现有 QLoRA 适配器抽概念。合并后每篇一行，共 58,186 行，其中 57,668 行有 DOI。

![Supplementary Fig. 1](fig_heplain_dataset.png)

发表年：2020 年及以前 24,913 篇，2021–2023 年 15,120 篇，2024 年及以后 18,153 篇。标识里，OpenAlex 的 W 标识 7,066 篇，Web of Science 2,102 篇，其余 49,018 篇。后一组主要来自这次并入的普通库。

## 2 新文献上的概念抽取

微调数据是官方 `train_official_xxl.csv` 的 200 条，不是这 58,186 篇。每条训练文本写成 `<s>` + 摘要 + `#KEYWORDS#` + 概念列表 + `</s>`。基座是本地 Qwen2.5-3B-Instruct 快照。量化为 4-bit NF4，双重量化；计算精度在显卡支持 bfloat16 时用 bfloat16，否则用 float16。LoRA 秩 16，`lora_alpha` 32，dropout 0.05，不加 bias，适配器在 `q_proj`、`k_proj`、`v_proj` 和 `o_proj`。训练 4 个 epoch，学习率 5×10⁻⁴，最大长度 1,024，批大小 1，梯度累积 8，优化器 paged AdamW 8-bit，随机种子 42。语言建模的标签由输入 token 本身构成。适配器目录是 `qlora_out_official`。高熵快照和这次新文献都没有用来更新它。

推理只对 49,191 篇空标签摘要做。提示是 `<s>` + 摘要 + `#KEYWORDS#`，贪心解码，最多 128 个新 token，每 25 篇写一次 `plain.tags.csv`。原始输出平均每篇 15.23 个概念，37 篇为空。

### 标签清洗

修订后的清洗只改已经生成的标签字符串，不改 3B 的权重。规则如下。

- 小写，连字符改空格，去掉标点，合并多余空格。
- 只有最后一个词落在明确的复数表里时才改成单数。表内包括 oxides、ceramics、alloys、coatings、particles、properties 等。不对任意词尾 `s` 删字母，因此 `analysis` 和 `synthesis` 保持完整。
- 丢掉单独出现的泛词，包括 alloy、material、oxide、ceramic、analysis、property、method、structure 等。
- 丢掉含有截断残片的标签。残片词是 `ate`、`bia`、`mechan`、`analysi`、`synthesi`。
- 单词标签只在它是元素符号、约定缩写（如 xrd、sem、sps）、化学式，或长度至少为 4 时保留。`x`、`ray`、`ion`、`gas`、`sol`、`gel`、`arc` 作为短词例外保留。
- 同一篇内先按字符串去重。若较短标签的词按顺序包含在较长标签里，就丢掉较短的那条。若两个标签只有一个词不同，且该词只差 `s`、`es`、`ed`、`ing`、`ly`、`er`、`al`，或首字母相同且序列相似度至少 0.80，则保留较长的那条。
- 合并之后每篇最多保留 20 条。

清洗后这 49,191 篇平均 12.56 个概念，53 篇为空。空标签的文献不向图里贡献节点。

### 两篇新文献

下面两篇都在这次新抽取的 49,191 行里，不在 8,995 篇高熵快照中。摘要和概念保持英文，与文献表原文一致。

**补充图 4.** `c9aa57cae7ed588c9cfb4a495736153e9cb83d1a`（2026-12-02，DOI 10.1126/sciadv.aei2684）。清洗留下了二氧化碳加氢和气凝胶氧化物的过程概念。较短的 `butane`、`propane`、`zeolite`、`magnesium zinc` 被并进更长的标签。`SAPO-34` 被写成 `saapo34 zeolite`，这是缩写切分的失败。

Abstract

Carbon dioxide (CO2) hydrogenation into liquefied petroleum gas (LPG, composed of propane and butane), offers a promising route for producing carbon-neutral fuels. However, one of the challenges of this process is the difficulty in achieving high yields at low hydrogen-to-carbon ratios. In this work, we use CO2 itself not only as a drying medium but also as a reactive agent to guide the structural evolution of active sites during the catalyst synthesis. This method prompts the precursor to reorganize into a defective architecture inherently favorable for CO2 adsorption and activation. The resulting catalyst comprises a magnesium and zinc (Mg-Zn) codoped zirconium dioxide aerogel oxide integrated with SAPO-34 zeolite, denoted sc-MZZO/SAPO-34. The MgZn doping enhances CO2 conversion and effectively modulates the propane-to-butane ratio within the LPG product.

Cleaned concepts

carbon neutral fuel; catalyst synthesis; co2 adsorption; co2 activation; co2 hydrogenation; butane propane; carbon dioxide; drying medium; hydrogen to carbon ratio; lpg formation; methanol mediated route; magnesium zinc codoped zirconium dioxide aerogel oxide; saapo34 zeolite

**补充图 5.** `d9902e1a05e8525adc1907cd73d51a63e688cf59`（2021-01-02，DOI 10.1080/10584587.2020.1860604）。摘要讨论 Al2O3、ZnO 和 MgO 掺杂的 Ba0.7Sr0.3TiO3 陶瓷金属–绝缘体–金属电容。模型同时留下了完整的 `ba0.7sr0.3tio3` 和写坏的 `ba0.7sr0.3titoo3`，并把 MgO 写成 `mg0o`。单独的 `capacitance` 因为词序包含在 `frequency independent specific capacitance` 里而被删掉。`intrinsic ba` 是截断后仍被保留的残段。

Abstract

In this paper, the performance parameters, capacitance and leakage current of Al2O3, ZnO and MgO doped Ba0.7Sr0.3TiO3 ceramics based metal-insulator-metal (MIM) capacitors are investigated. The specific capacitance of intrinsic Ba0.7Sr0.3TiO3 ceramic based MIM capacitor changes with frequency whereas Al2O3 doped Ba0.7Sr0.3TiO3 ceramics based MIM capacitor exhibits almost frequency independent specific capacitance. 2.0 wt% ZnO doped Ba0.7Sr0.3TiO3 ceramics based MIM capacitor exhibits highest specific capacitance. The doping of Ba0.7Sr0.3TiO3 ceramics with ZnO is not sufficient for enhancing leakage current performance. On investigation, 4.0 wt% MgO doped Ba0.7Sr0.3TiO3 ceramics based MIM capacitor is found better for energy storage application.

Cleaned concepts

al2o3; doped ba0.7sr0.3titoo3 ceramic; frequency independent specific capacitance; energy storage application; leakage current; metal insulator metal capacitor; mim capacitor; mg0o; ba0.7sr0.3tio3; doping; intrinsic ba

## 3 概念图

同一篇摘要里、通过过滤的概念和元素记号连成团，边的时间是该文的发表日。短语通道要求概念至少出现 5 次，词数 2–8，去掉独立数字和非 ASCII 字符串，字符串短于 5 个字符的不进图。元素通道单独处理文献表里的 `elements` 列：记号至少出现 3 次；解析出的元素符号至少 2 个，且同一种符号不重复。数字在解析时被跳过，所以 Al2O3 被看成 Al 和 O。PWB 被看成 P、W、B，因此留在图里。

`heplain` 有 17,269 个节点、1,146,497 条边。最常见的度数是 36，有 306 个节点。度数为 2 的节点只有 PWB，出现 3 次。短语通道会因为长度不足 5 丢掉它，它是从元素通道留下来的。出现次数和度数都最高的是 mechanical property，3,616 次，度数 26,173。概念名包含 high entropy 的节点有 107 个，出现次数靠前的是 high entropy alloy（1,108 次，度数 8,154）和 high entropy oxide（1,091 次，度数 7,514）。

单独的词 `aerogel` 不能成为节点。出现次数靠前的气凝胶节点是 carbon aerogel（381 次，度数 2,438）、silica aerogel（380 次，度数 2,170）和 graphene aerogel（342 次，度数 2,133）。

**补充表 1.** `heplain` 中出现次数最多的 25 个概念。出现次数是文献数，度数是多重图中的关联边数。

| Concept | Occurrence | Degree |
|---|---:|---:|
| mechanical property | 3616 | 26173 |
| scanning electron microscopy | 2454 | 18833 |
| Al2O3 | 2335 | 16558 |
| x ray diffraction | 2178 | 18041 |
| SiC | 1693 | 11194 |
| thermal conductivity | 1684 | 11717 |
| SiO2 | 1313 | 9876 |
| CO2 | 1277 | 8418 |
| compressive strength | 1190 | 8412 |
| high entropy alloy | 1108 | 8154 |
| thermal stability | 1093 | 8345 |
| high entropy oxide | 1091 | 7514 |
| sintering temperature | 1070 | 7840 |
| TiO2 | 1050 | 7768 |
| fracture toughness | 1030 | 8003 |
| ZrO2 | 985 | 7323 |
| flexural strength | 948 | 7093 |
| dielectric property | 910 | 6840 |
| ceramic material | 864 | 4819 |
| dielectric constant | 790 | 6083 |
| spark plasma sintering | 756 | 5678 |
| physical property | 755 | 5335 |
| electrical conductivity | 754 | 5534 |
| scanning electron microscope | 751 | 5421 |
| mechanical strength | 707 | 4865 |

**补充图 2.** `heplain` 的度数分布，以及按年累积的边端点集中度。左图每个点是一个对数区间里的节点数。右图把节点按度数从高到低排列，纵轴是这些节点所占的边端点比例。虚线表示每个节点占有相同份额。

![Supplementary Fig. 2](fig_heplain_graph.png)

到 2016、2018、2020、2023 和 2025 年底，度数最高的 10% 节点分别连接了 52.3%、55.3%、57.9%、58.3% 和 57.8% 的边端点。集中度升到 2020 年附近之后保持平直。

概念向量是 MatSciBERT（`m3rg-iitd/matscibert`）的 768 维表示。摘要按 510 个 token 切段。概念字符串能在小写摘要里找到时，取对应 token 的平均；找不到时，取整段摘要 token 的平均。进入图的概念出现共 298,105 次，其中 198,682 次能按子串找到，比例 0.666；2,565 篇文献的在图概念全部对不上子串。

**补充表 2.** `heplain` 的 2026 年概念向量中，四个概念的五个欧氏近邻。high entropy oxide 和 high entropy ceramic 的近邻仍是高熵材料短语。thermal barrier coating 的近邻是涂层变体。ceramic aerogel 的最近邻距离已经到 6.09，后面的气凝胶类型更远。这张表描述向量空间里的邻近关系，不是材料推荐排序。单独的 `aerogel` 不是节点。

| Concept | Neighbor | Distance |
|---|---|---:|
| high entropy oxide | high entropy material | 1.358 |
| | metal element | 1.403 |
| | high entropy metal oxide | 1.464 |
| | high entropy perovskite oxide | 1.465 |
| | high entropy engineering | 1.470 |
| high entropy ceramic | high entropy oxide ceramic | 1.607 |
| | high entropy carbide | 1.862 |
| | high entropy concept | 1.964 |
| | high entropy boride | 2.018 |
| | high entropy ceramic material | 2.094 |
| thermal barrier coating | thermal barrier coating material | 2.723 |
| | ceramic thermal barrier coating | 2.996 |
| | environmental barrier coating | 2.996 |
| | thermal barrier material | 3.494 |
| | thermal barrier coating system | 3.781 |
| ceramic aerogel | ceramic fiber aerogel | 6.089 |
| | alumina aerogel | 6.670 |
| | organic aerogel | 6.905 |
| | fibrous aerogel | 7.331 |
| | polymer aerogel | 7.419 |

## 4 链路预测

正样本是在起始年末尚未相连、在三年后的年末已经相连的概念对。负样本是两个时间点都尚未相连的概念对。训练集的起始年是 2020，因此正样本是 2020 年底之前没有边、到 2023 年底出现了边的概念对。这样的正样本有 192,124 对，已经超过原先用于 8,995 篇子集的 45,000 上限。若仍把上限放在 45,000，训练标签里就没有负样本，训练无法开始。这次把上限放到 450,000：先放入全部 192,124 个正样本，再补 257,876 个负样本。正样本占 42.7%，接近 8,995 篇修订后那次的 42.2%。然后按 80/20 分成训练和验证。

测试集的起始年是 2023，从当时度数至少为 1 的节点中随机抽取 5,000 对，标签看 2026 年底是否相连。测试集不对正样本过采样。正样本是 10/5,000，即 0.20%。

**补充表 3.** `heplain` 的样本量和测试 ROC-AUC。训练和验证的正样本之和是 192,124。保存的检查点是第 70 轮。

| 切分 | 正样本 | 样本数 | 测试 ROC-AUC |
|---|---:|---:|---:|
| 训练 | 153,616 | 360,000 | |
| 验证 | 38,508 | 90,000 | |
| 测试 | 10 | 5,000 | 0.720 |

训练脚本每 10 个 epoch 在这 5,000 个测试对上计算 ROC-AUC，并按其中的最高值保留检查点。因此 0.720 是测试集上 20 次观察里的最大值。第 200 轮是 0.716。第 100 轮曾降到 0.615。10 个正样本下，大约 0.05 的起伏可以来自同一次抽样里的几对边，不能把 0.720 读成稳定地高于 8,995 篇子集上的 0.661。

在默认阈值 0.5，第 70 轮的混淆矩阵是 TP 4、FP 796、FN 6、TN 4,194。精确率 4/800 = 0.005，召回率 4/10 = 0.400。正样本只占测试对的 0.20%，所以这个阈值下的精确率停在 0.005。

**补充图 3.** `heplain` 在测试集上的 ROC-AUC 随 epoch 变化。纵轴从 0.50 起。较大的点是第 70 轮，0.720。

![Supplementary Fig. 3](fig_heplain_auc.png)

## 5 超参数

多层感知机与两个 3B 高熵子集运行相同。输入是一对概念的 768 维向量拼接。隐藏层依次为 1,024、819 和 10，输出 1 维。激活为 ReLU，dropout 0.1。优化器 Adam，学习率 1×10⁻³，每 40 个 epoch 乘 0.95。批大小 1,000，每个批中正样本目标比例 0.3。每个 epoch 只抽这一个批，不是把 360,000 对都过一遍；每 10 个 epoch 才在全部 5,000 个测试对上计算一次 ROC-AUC。训练 200 个 epoch，随机种子 42。`model.pt` 是第 70 轮的权重。

**补充表 4.** `heplain` 的链路预测设置。与 8,995 篇子集的差别是训练对上限，以及测试正样本只有 10 个。

| 设置 | 取值 |
|---|---|
| 运行名 | heplain |
| 文献表 | 58,186 行 |
| 层宽 | [1536, 1024, 819, 10, 1] |
| 学习率 | 1×10⁻³ |
| 学习率衰减 | 每 40 轮 ×0.95 |
| 批大小 | 1,000 |
| 批内正样本比例 | 0.3 |
| dropout | 0.1 |
| epoch | 200 |
| 随机种子 | 42 |
| 概念向量 | MatSciBERT，768 维，拼接 |
| 训练边的时间窗 | 2020 年底未连接，2023 年底已连接 |
| 测试边的时间窗 | 2023 年底未连接，2026 年底是否连接 |
| 训练样本上限 | 450,000，先放入全部 192,124 个正样本 |
| 测试样本 | 5,000，随机抽取，不过采样正样本 |
