# 补充信息

## 用大语言模型和概念图预测高熵材料中的新概念组合

本补充信息只记录已经完成的 8,995 篇高熵文献实验。概念由本地 Qwen2.5-3B-Instruct 的 QLoRA 适配器抽出，经修订后的清洗规则进入概念图，再用 MatSciBERT 编码，并由多层感知机做时间链路预测。图中的坐标、图例和标题保持英文；正文和表注用中文。

下列数字属于两个已完成的运行。`he8995llama` 使用修订前的标签，`he8995clean` 使用修订后的标签，二者都只包含这 8,995 篇。普通陶瓷库和普通气凝胶库的标注仍在进行，没有进入这些图、这些表和这些 AUC。这里也没有原文补充信息中的专家访谈、报告生成和 Science4Cast 对照。

原文全库上的 mixture 模型测试 AUC 约为 0.94。本文件中的 0.728 和 0.661 来自高熵子集、另一套概念和另一套测试对，不能写成对那个数字的复现或超越。

## 1 概念抽取

标注数据沿用概念抽取论文已经做好的官方训练集 `train_xxl`，共 200 条。每条训练文本写成 `<s>` + 摘要 + `#KEYWORDS#` + 概念列表 + `</s>`。基座模型是 Qwen2.5-3B-Instruct。微调使用 4-bit NF4 QLoRA，双重量化；LoRA 秩 16，`lora_alpha` 32，dropout 0.05，适配器加在 `q_proj`、`k_proj`、`v_proj` 和 `o_proj`。训练 4 个 epoch，学习率 5×10⁻⁴，最大长度 1,024，批大小 1，梯度累积 8，随机种子 42。高熵文献本身没有用来重新训练这个 3B 模型。

对 8,995 篇摘要的推理使用贪心解码，最多生成 128 个新 token。原始输出平均每篇 15.62 个概念，没有空标签。

### 标签清洗

修订后的清洗只作用在已经生成的标签上，不改 3B 的权重。规则如下。

- 小写，连字符改空格，去掉标点。
- 只有最后一个词落在明确的复数表里时才改成单数。不对任意词尾 `s` 删字母，因此 `analysis` 和 `synthesis` 保持完整。
- 丢掉单独出现的泛词，包括 alloy、material、oxide、ceramic、analysis 等。
- 丢掉截断残片 `ate`、`bia`、`mechan`、`analysi`、`synthesi`。
- 单词标签只在它是元素符号、约定缩写、化学式，或长度至少为 4 时保留。`x`、`ray`、`ion`、`gas`、`sol`、`gel`、`arc` 作为短词例外保留，以便留下 `x ray diffraction`。
- 同一篇内先按字符串去重；若较短标签的词按顺序包含在较长标签里，或两个标签只有一个词不同且该词只差 `s`、`es`、`ed`、`ing`、`ly`、`er`、`al` 或相似度过 0.80，则保留较长的那条。
- 合并之后每篇最多保留 20 条。

清洗后平均每篇 13.09 个概念，仍然没有空标签。

### 修订前清洗的 40 篇抽检

下面这组比例描述的是修订前的清洗结果，不能当作现行 `he8995clean` 标签的质量。按发表年分层抽取 40 篇，种子 40：2020 年及以前 14 篇，2021–2023 年 14 篇，2024 年及以后 12 篇。对照摘要计分：A 为概念大体忠实，B 为主题对但有重复、截断或空泛词，C 为大量重复或严重截断。

| 档 | 篇数 | 比例 |
|---|---:|---:|
| A | 21 | 52.5% |
| B | 16 | 40.0% |
| C | 3 | 7.5% |

A 与 B 合计 37/40，即 92.5%。三个 C 档是 W2022476018（1974 年，Raman 近重复占满标签，且不是高熵文献）、W2999252725（标签截成 `mechan`）和 W3016987347（出现 `ate`）。2021 年及以后的抽中论文没有 C 档。这组抽检里的主要损坏来自旧规则把 `analysis`、`synthesis` 切成残片，以及近义标签重复。修订后的规则针对的就是这两类输出。

### 抽取例子

下面两篇使用修订后的标签。摘要和概念保持英文，与语料原文一致。

**补充图 3.** W4409048836（2025）。模型把元素串 `PtRuRhPdIr` 拆成了 `pt ruth rh pd ir`，这是化学式切分的失败，不是摘要里没有这些元素。

Abstract

The development of efficient electrocatalysts for alkaline hydrogen oxidation reaction (HOR) is essential for anion exchange membrane fuel cells and advancing the hydrogen economy. Herein, we demonstrated PtRuRhPdIr high-entropy alloy aerogels (HEAAs) with highly distorted structure as efficient HOR electrocatalysts and realized effective control of PtRu-based metallic aerogels (MAs) with elemental components ranging from two to seven. Specially, PtRuRhPdIrHEAAs on carbon (PtRuRhPdIr HEAAs/C) exhibit excellent HOR activity, with Pt group metal (PGM)-normalized mass activity (5.75 A mgPGM-1) at 50 mV and exchange current density normalized by electrochemical surface area (0.69 mA cm-2), approximately 16.9 and 4.1 times that of the commercial Pt/C (0.34 A mgPGM-1, 0.17 mA cm-2), respectively. The mechanism study shows that the highly distorted PtRuRhPdIrHEAAs provide abundant unsaturated sites for HOR, and the synergistic effect of multiple-active sites balances the adsorption of H* and *OH, boosting the HOR performance.

Cleaned concepts

electrocatalyst; alkaline hydrogen oxidation reaction; anion exchange membrane fuel cell; hydrogen economy; pt ruth rh pd ir high entropy alloy aerogel; metallic aerogel; electrochemical surface area; exchange current density; mass activity; unsaturated site

**补充图 4.** W4416663409（2024）。陶瓷气凝胶的热稳定性、热导率和烧蚀信息被保留下来。单独的词 `aerogel` 没有成为图节点，见第 2 节。

Abstract

Ceramic aerogels show promising applications in extreme environments such as aerospace, but are severely limited by the sintering-prone nature of nano-units at high temperatures. However, they typically exhibit inadequate dimensional stability when exposed to high-temperature atmospheres, which can result in the deterioration of macroscopic characteristics, eventually restricting their extreme-ambient conditions. Here, (YYbErDyGd)2SiO5 ceramic aerogel (ESA) was prepared at 1050 ℃ by introducing high entropy into ceramic aerogel, thereby enhancing its high-temperature thermal stability by using high entropy effect. ESA was exposed to a temperature of 1600 ℃ for 2 h without undergoing sintering. In addition, different fiber-reinforced ceramic aerogel composites are also explored, with a thermal conductivity of only 0.032 W/(m·K) at room temperature and 0.108 W/(m·K) at high temperatures at 1000 °C. These composites demonstrate without any visible damage or deformation to extreme conditions across a substantial temperature range (-196 to 1300 °C), a property that is paramount for applications in extreme environments. At1100 -1300 °C, after 2 h of calcination, the composites exhibit a shrinkage rate of only 0.25%. After 600 s of butane torch ablation at 1300 °C, the back temperature is only 110 °C. Meanwhile, under 60% compression deformation, its maximum compression strength is 0.386 MPa. Even after 20 high-temperature thermal cycles (each at 1300 °C for 2 h), the sample maintains a low thermal conductivity of 0.043 W/(m·K) and a compressive strength of 0.259 MPa. This work will provide a new perspective for exploring the limits of strength and thermal properties of ceramic composites in the field of high-temperature insulation, particularly in extreme conditions.

Cleaned concepts

fiber reinforced ceramic aerogel composite; aerospace application; sintering prone; macroscopic characteristic; high entropy effect; thermal conductivity; extreme environment; high temperature thermal stability; extreme ambient condition; butane torch ablation; compression deformation; high temperature thermal cycle

## 2 概念图性质

同一篇摘要里、通过词频和词数过滤的概念两两相连，边的时间是该文的发表日。概念最低出现 5 次，词数 2–8，去掉独立数字和非 ASCII 字符串，字符串长度短于 5 的概念不进图。元素最低出现 3 次，且每篇至少识别出 2 个元素才保留元素节点。因此单词 `aerogel` 不能成为节点。修订后的图里，概念名包含 aerogel 的节点只有 `high entropy alloy aerogel` 一个；补充图 4 里的陶瓷气凝胶短语没有达到 5 次出现。

`he8995llama` 有 3,395 个节点、202,054 条边。`he8995clean` 有 3,107 个节点、161,429 条边。清洗去掉近重复之后，节点少 288 个，边少 40,625 条。

**补充表 1.** `he8995clean` 中出现次数最多的 25 个概念。出现次数是文献数，度数是该节点在多重图中的关联边数。出现最多的是 high entropy oxide（1,078 次，度数 6,158）。度数最高的是 high entropy alloy（1,016 次，度数 6,176）。

| Concept | Occurrence | Degree |
|---|---:|---:|
| high entropy oxide | 1078 | 6158 |
| high entropy alloy | 1016 | 6176 |
| mechanical property | 765 | 5170 |
| high entropy ceramic | 448 | 2654 |
| lattice distortion | 427 | 2757 |
| x ray diffraction | 368 | 2630 |
| oxygen evolution reaction | 362 | 2186 |
| spark plasma sintering | 315 | 2183 |
| crystal structure | 302 | 1947 |
| high entropy material | 289 | 1778 |
| thermal stability | 276 | 1855 |
| fracture toughness | 272 | 1872 |
| thermal conductivity | 270 | 1823 |
| Al2O3 | 267 | 1755 |
| scanning electron microscopy | 266 | 1935 |
| corrosion resistance | 260 | 1868 |
| configurational entropy | 249 | 1525 |
| CO2 | 242 | 1427 |
| oxygen vacancy | 239 | 1475 |
| oxidation resistance | 237 | 1529 |
| density functional theory | 232 | 1376 |
| wear resistance | 221 | 1619 |
| lithium ion battery | 183 | 1193 |
| electrochemical performance | 182 | 1156 |
| structural stability | 179 | 1205 |

**补充图 1.** 修订后概念图的度数分布，以及按年累积的边端点集中度。左图每个点是一个对数区间里的节点数，两轴都是对数坐标。最常见的度数是 28，有 62 个节点；最低度数是 2，例如 SrFeO3；最高度数是 6,176。右图把节点按度数从高到低排列，纵轴是这些节点所占据的边端点比例。虚线表示每个节点占有相同份额。

![Supplementary Fig. 1](fig_si_graph.png)

到 2016、2018、2020、2023 和 2025 年底，度数最高的 10% 节点分别连接了 38.5%、41.9%、48.4%、52.2% 和 52.1% 的边端点。集中度从 2016 年到 2023 年上升，2023 年与 2025 年的曲线基本重合。

概念向量是 MatSciBERT（`m3rg-iitd/matscibert`）的 768 维表示。摘要按 510 个 token 切段，去掉 CLS 和 SEP。概念字符串能在小写摘要里找到时，取对应 token 的平均；找不到时，取整段摘要 token 的平均。在 `he8995clean` 中，进入图的概念出现共 44,181 次，其中 28,106 次能在摘要里按子串找到，比例 0.636；481 篇文献的在图概念全部对不上子串。子串对不上时，该概念拿到的是摘要平均向量。

**补充表 2.** `he8995clean` 的 2026 年概念向量中，四个概念的五个欧氏近邻。high entropy oxide 的近邻是较宽的材料短语，距离 1.36–1.45。thermal barrier coating 和 x ray diffraction 的近邻是各自的具体变体。spark plasma sintering 的最近邻是 reactive spark plasma sintering（距离 4.933），再往后的烧结方法距离已经到 8.8 以上。这张表描述向量空间里的邻近关系，不是材料推荐排序。`pyrochlore`、`fluorite` 和单独的 `aerogel` 不是图中的节点，所以没有近邻。

| Concept | Neighbor | Distance |
|---|---|---:|
| high entropy oxide | high entropy material | 1.355 |
| | electrochemical property | 1.407 |
| | density functional theory calculation | 1.418 |
| | metal element | 1.422 |
| | physicochemical property | 1.448 |
| thermal barrier coating | thermal barrier coating material | 2.383 |
| | environmental barrier coating | 3.097 |
| | thermal barrier material | 3.374 |
| | thermal barrier coating system | 3.760 |
| | tbc material | 3.878 |
| spark plasma sintering | reactive spark plasma sintering | 4.933 |
| | pressureless sintering | 8.767 |
| | vacuum sintering | 8.962 |
| | hot pressing sintering | 9.777 |
| | reactive flash sintering | 10.154 |
| x ray diffraction | energy dispersive x ray spectroscopy | 0.864 |
| | x ray diffraction analysis | 0.948 |
| | x ray photoelectron spectroscopy | 1.061 |
| | structural property | 1.132 |
| | powder x ray diffraction | 1.339 |

## 3 链路预测

正样本是在起始年末尚未相连、在三年后的年末已经相连的概念对。负样本是两个时间点都尚未相连的概念对。训练集的起始年是 2020，因此正样本是 2020 年底之前没有边、到 2023 年底出现了边的概念对。训练集先放入全部这样的正样本，再随机补负样本，直到 45,000 对，然后按 80/20 分成训练和验证。测试集的起始年是 2023，从当时度数至少为 1 的节点中随机抽取 5,000 对，标签看 2026 年底是否相连。测试集不对正样本过采样。

五个运行的时间窗相同，测试对的数量和正样本比例不同，所以 AUC 可以并列看，阈值之后的真正例个数不能直接比。

**补充表 3.** 各运行自己的测试对上的 ROC-AUC。训练正样本是训练集与验证集中的正样本之和。

| 运行 | 概念来源 | 训练正样本 / 训练加验证样本 | 测试正样本 | 测试对 | 测试 ROC-AUC |
|---|---|---:|---:|---:|---:|
| he6868 | 较早的 RAKE 子集 | 27,820 / 70,000 | 50 | 10,000 | 0.675 |
| he8995 | RAKE | 35,244 / 90,000 | 63 | 15,000 | 0.685 |
| he8995c | 清洗后的 RAKE | 37,086 / 90,000 | 161 | 15,000 | 0.696 |
| he8995llama | 3B，修订前清洗 | 22,887 / 45,000 | 59 | 5,000 | 0.728 |
| he8995clean | 3B，修订后清洗 | 19,006 / 45,000 | 75 | 5,000 | 0.661 |

前四行的 AUC 是已保存最优检查点在各自测试对上重新计算的 ROC-AUC。`he8995clean` 的 0.661 是训练日志里同一测试函数给出的 0.6608。RAKE 三行的“训练正样本”是 `data.pkl` 里训练集与验证集正样本之和，分母是该运行实际生成的训练加验证样本数。

`he8995llama` 的测试正样本占 59/5,000，即 1.18%。`he8995clean` 为 75/5,000，即 1.50%。训练集则把全部正样本保留后再补负样本，所以正样本比例高得多：修订前 22,887/45,000（50.9%），修订后 19,006/45,000（42.2%）。正样本减少，是因为近重复概念不再互相连边。

训练脚本每 10 个 epoch 在这 5,000 个测试对上计算 ROC-AUC，并按其中的最高值保留检查点。因此 0.728 和 0.661 是测试集上 20 次观察里的最大值，比只做一次锁定评估乐观。在默认阈值 0.5，修订前最佳检查点（第 130 轮）的混淆矩阵是 TP 34、FP 1,202、FN 25、TN 3,739，精确率 0.0275，召回率 0.576。修订后最佳检查点（第 120 轮）是 TP 42、FP 1,789、FN 33、TN 3,136，精确率 0.0229，召回率 0.560。正样本只占测试对的大约 1%–1.5%，所以 0.5 阈值下的精确率停留在 0.03 附近。

**补充图 2.** 两个 3B 运行在同一测试定义下的 ROC-AUC 随 epoch 变化。纵轴从 0.50 起。较大的点是该曲线的最高值。

![Supplementary Fig. 2](fig_si_test_auc.png)

修订前的最高值在第 130 轮，0.7282；第 200 轮是 0.7091。修订后的最高值在第 120 轮，0.6608；第 60 轮是 0.6603，峰值附近较平；第 200 轮降到 0.6254。继续训练到 200 轮没有抬高峰值。

0.728 到 0.661 的下降与图变小、近重复边被去掉同时发生。修订后图上的概念–摘要子串命中率是 0.636，下降不能归到“概念更对不上摘要字面”。被去掉的边里包含 spectrum/spectra 这一类容易同时出现的重复标签，它们会让链路预测变容易。0.661 是去掉这些边之后、在 75 个测试正样本上的分数；75 个正样本下，大约 0.02 的 AUC 起伏可以来自抽样。

## 4 数据集

**补充图 5.** 建模用文献表的组装。(a) OpenAlex 的 W 标识、Web of Science 和其他记录合并为 8,995 篇。(b) 每个标识保留一行，且该行已有概念标签。(c) 这张表不纳入后来加入的普通陶瓷和普通气凝胶库；其中 8,898 篇保留了 DOI。第 2–3 节只用这 8,995 篇。

![Supplementary Fig. 5](fig_si_dataset.png)

链路预测使用的快照是 `high-entropy.works.he8995clean.csv`，正好 8,995 篇，与标签文件的文献标识一一对应。发表年：2020 年及以前 1,820 篇，2021–2023 年 2,232 篇，2024 年及以后 4,943 篇。8,898 篇有 DOI。标识里，OpenAlex 的 W 标识 6,791 篇，Web of Science 2,102 篇，其余 102 篇。

后续又补过 2020 年以前缺摘要的高熵论文、高熵陶瓷和气凝胶，以及普通陶瓷和普通气凝胶。这些行里有的还没有 3B 标签。它们不在第 2 节和第 3 节的图与模型里。

## 5 语言模型微调

**补充图 6.** Qwen2.5-3B 的一次 QLoRA 微调。左列是官方 train_xxl 的 200 篇已标注摘要。中列把这些摘要和基座模型训成微调后的 3B。右列用该模型从 8,995 篇高熵摘要抽出概念列表。

![Supplementary Fig. 6](fig_si_qlora.png)

微调数据是官方 200 条标注，不是这 8,995 篇。序列、量化、LoRA 和学习率见第 1 节。因果语言模型的标签等于输入 token。推理阶段只加载这份适配器，对高熵摘要生成概念，不更新权重。

修订清洗改变的是标签字符串和由此建成的图。它不构成一份新的人工纠错集，所以没有按原文补充图 1 的回路去重新微调 3B。

## 6 链路预测模型的超参数

两个 3B 运行使用同一个多层感知机。输入是一对概念的 768 维向量拼接，长度 1,536。隐藏层依次为 1,024、819 和 10，输出 1 维。激活为 ReLU，dropout 0.1。优化器 Adam，学习率 1×10⁻³，每 40 个 epoch 乘 0.95。批大小 1,000，每个批中正样本目标比例 0.3。训练 200 个 epoch，随机种子 42。日志每 10 个 epoch 写一次。保存的 `model.pt` 是测试 ROC-AUC 最高的那一轮。

**补充表 4.** 链路预测超参数。`he8995llama` 与 `he8995clean` 使用同一组设置。

| 设置 | 取值 |
|---|---|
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
| 训练样本上限 | 45,000，先放入全部正样本 |
| 测试样本 | 5,000，随机抽取，不过采样正样本 |
