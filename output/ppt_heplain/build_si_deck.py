"""Chinese group-meeting deck for the heplain supplementary information."""
from __future__ import annotations

import sys
from pathlib import Path

from pptx import Presentation
from pptx.util import Inches

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_results import (  # noqa: E402
    L,
    SH,
    SW,
    W,
    add_table,
    add_text,
    blank,
    footer,
    notes,
    picture,
    title,
)

ROOT = Path(r"F:\cursor_project\cursor_project\Matterchat")
SI = ROOT / "output" / "si"
OUT = ROOT / "output" / "ppt_heplain"


def slide_cover(prs):
    slide = blank(prs)
    add_text(
        slide, Inches(0.55), Inches(1.45), Inches(12), Inches(0.36),
        [{"text": "补充信息  ·  heplain", "size": 16, "color": "1F4E79", "bold": True}],
    )
    add_text(
        slide, Inches(0.55), Inches(2.05), Inches(12), Inches(1.7),
        [{"text": "普通陶瓷和普通气凝胶", "size": 34, "bold": True},
         {"text": "并入后的概念图", "size": 34, "bold": True, "before": 4}],
    )
    add_text(
        slide, Inches(0.55), Inches(4.2), Inches(11), Inches(1.2),
        [{"text": "58,186 篇  ·  17,269 个节点  ·  1,146,497 条边", "size": 18, "color": "5C6770"},
         {"text": "测试 ROC-AUC  0.720", "size": 18, "color": "5C6770", "before": 6}],
    )
    notes(slide, "这份 PPT 只讲已经写进 SI 的 heplain。3B 没有用这 58,186 篇重新训练。0.720 不要说成高于 8,995 篇子集，也不要说成接近原文全库约 0.94。")


def slide_scope(prs):
    slide = blank(prs)
    title(slide, "这三组数字不是同一次测试")
    add_text(
        slide, L, Inches(1.3), W, Inches(1.2),
        [{"text": "本文件的图、向量和 0.720 只属于这 58,186 行。", "size": 18}],
    )
    add_table(
        slide, L, Inches(2.6), W, Inches(2.15),
        [
            ["评估", "文献", "测试 ROC-AUC"],
            ["这次 heplain", "58,186 行", "0.720"],
            ["高熵子集，清洗前", "8,995 篇", "0.728"],
            ["高熵子集，清洗后", "8,995 篇", "0.661"],
            ["原文全库 mixture", "另一套全库", "约 0.94"],
        ],
        font=15,
    )
    add_text(
        slide, L, Inches(5.15), W, Inches(1.2),
        [{"text": "没有专家访谈，没有报告生成，也没有 Science4Cast 对照。", "size": 16, "color": "5C6770"}],
    )
    footer(slide, "补充信息开篇")
    notes(slide, "表只是把 SI 里点名的四次评估并排放上，方便口头分开。它们的概念表和测试对都不同。0.720 不是对 0.661 或 0.94 的复现。")


def slide_table(prs):
    slide = blank(prs)
    title(slide, "8,995 篇保留标签，49,191 篇是这次抽取的")
    picture(slide, SI / "fig_heplain_dataset.png", L, Inches(1.08), W, Inches(4.55))
    add_text(
        slide, L, Inches(5.75), W, Inches(1.15),
        [{"text": "458 行原本没有标签，普通库新加入 48,733 行。合并后 57,668 行有 DOI。", "size": 15},
         {"text": "≤2020 年 24,913 篇；2021–2023 年 15,120 篇；≥2024 年 18,153 篇。", "size": 15, "before": 4}],
    )
    footer(slide, "补充图 1")
    notes(slide, "8,995 是高熵快照，标签原样保留。49,191 = 458 + 48,733。标识里 OpenAlex W 有 7,066 篇，Web of Science 2,102 篇，其余 49,018 篇主要来自这次并入的普通库。")


def slide_qlora(prs):
    slide = blank(prs)
    title(slide, "3B 只给空标签的摘要抽概念")
    add_table(
        slide, L, Inches(1.25), W, Inches(3.55),
        [
            ["步骤", "这次实际用的设置"],
            ["微调数据", "官方 train_xxl，200 条，不是这 58,186 篇"],
            ["适配器", "Qwen2.5-3B-Instruct，4-bit NF4，秩 16，alpha 32"],
            ["训练", "4 个 epoch，学习率 5×10⁻⁴，种子 42"],
            ["推理", "49,191 篇，贪心解码，最多 128 个新 token"],
            ["清洗前 / 后", "平均 15.23 个概念 → 12.56 个；空标签 37 篇 → 53 篇"],
        ],
        font=14,
    )
    add_text(
        slide, L, Inches(5.15), W, Inches(1.3),
        [{"text": "高熵快照和这次新文献都没有用来更新这个适配器。", "size": 16},
         {"text": "空标签的文献不向图里贡献节点。", "size": 16, "before": 6}],
    )
    footer(slide, "补充信息第 2 节")
    notes(slide, "训练文本是摘要加 #KEYWORDS# 再加概念列表。LoRA 加在 q、k、v、o 四个投影上，dropout 0.05。提示在推理时只到 #KEYWORDS#。清洗只改字符串。")


def slide_examples(prs):
    slide = blank(prs)
    title(slide, "清洗留住了写坏的化学式")
    add_text(
        slide, L, Inches(1.2), Inches(5.95), Inches(0.4),
        [{"text": "气凝胶  ·  2026", "size": 16, "bold": True, "color": "1F4E79"}],
    )
    add_text(
        slide, L, Inches(1.7), Inches(5.95), Inches(4.6),
        [{"text": "DOI 10.1126/sciadv.aei2684", "size": 14, "color": "5C6770"},
         {"text": "较短的 butane、propane、zeolite 被并进更长的标签。", "size": 15, "before": 10},
         {"text": "SAPO-34 被写成 saapo34 zeolite。", "size": 15, "before": 8},
         {"text": "这是缩写切分的失败，清洗没有把它改回来。", "size": 15, "before": 8}],
    )
    add_text(
        slide, Inches(6.8), Inches(1.2), Inches(5.9), Inches(0.4),
        [{"text": "陶瓷电容  ·  2021", "size": 16, "bold": True, "color": "1F4E79"}],
    )
    add_text(
        slide, Inches(6.8), Inches(1.7), Inches(5.9), Inches(4.6),
        [{"text": "DOI 10.1080/10584587.2020.1860604", "size": 14, "color": "5C6770"},
         {"text": "完整的 ba0.7sr0.3tio3 和写坏的 titoo3 同时留下。", "size": 15, "before": 10},
         {"text": "MgO 被写成 mg0o。", "size": 15, "before": 8},
         {"text": "单独的 capacitance 并进了更长的比电容标签。", "size": 15, "before": 8}],
    )
    footer(slide, "补充图 4、5  ·  两篇都不在 8,995 篇快照里")
    notes(slide, "两篇都在新抽取的 49,191 行里。气凝胶那篇还留下了二氧化碳加氢和镁锌共掺杂氧化锆气凝胶。陶瓷那篇的 intrinsic ba 是截断后仍被保留的残段。不要把这两篇读成模型推荐。")


def slide_graph(prs):
    slide = blank(prs)
    title(slide, "前 10% 的概念约占六成边端点")
    picture(slide, SI / "fig_heplain_graph.png", L, Inches(1.05), W, Inches(4.85))
    add_text(
        slide, L, Inches(6.0), W, Inches(0.9),
        [{"text": "2016 到 2025：52.3%、55.3%、57.9%、58.3%、57.8%。2020 年后不再上升。", "size": 14},
         {"text": "单独的 aerogel 不是节点。度数为 2 的节点只有 PWB。", "size": 14, "before": 3}],
    )
    footer(slide, "补充图 2")
    notes(slide, "短语至少出现 5 次、2 到 8 个词、不少于 5 个字符。元素记号至少出现 3 次，且能解析出至少两个不重复的元素符号。PWB 被拆成 P、W、B，从元素通道留下。mechanical property 出现 3,616 次，度数 26,173。含 high entropy 的节点有 107 个。")


def slide_neighbors(prs):
    slide = blank(prs)
    title(slide, "高熵短语彼此靠近，气凝胶更远")
    add_table(
        slide, L, Inches(1.3), W, Inches(3.3),
        [
            ["概念", "最近邻", "欧氏距离"],
            ["high entropy oxide", "high entropy material", "1.358"],
            ["high entropy ceramic", "high entropy oxide ceramic", "1.607"],
            ["thermal barrier coating", "thermal barrier coating material", "2.723"],
            ["ceramic aerogel", "ceramic fiber aerogel", "6.089"],
        ],
        font=15,
    )
    add_text(
        slide, L, Inches(5.0), W, Inches(1.5),
        [{"text": "在图概念出现 298,105 次，其中 198,682 次能在摘要里按子串找到，比例 0.666。", "size": 15},
         {"text": "这是向量空间里的邻近，不是材料推荐。", "size": 15, "before": 6}],
    )
    footer(slide, "补充表 2  ·  2026 年 MatSciBERT 向量")
    notes(slide, "ceramic aerogel 后面的邻居是 alumina、organic、fibrous、polymer aerogel，距离 6.67 到 7.42。2,565 篇文献的在图概念全部对不上子串。向量是 MatSciBERT 768 维：概念能在小写摘要里找到时取对应 token 的平均，否则取整段摘要。")


def slide_split(prs):
    slide = blank(prs)
    title(slide, "正样本超过 45,000，上限改成 450,000")
    add_text(
        slide, L, Inches(1.15), W, Inches(0.85),
        [{"text": "2020 年底未连接、2023 年底已连接的概念对有 192,124 个。上限若仍是 45,000，训练集里就没有负样本。", "size": 16}],
    )
    add_table(
        slide, L, Inches(2.2), W, Inches(2.15),
        [
            ["切分", "正样本", "样本数", "测试 ROC-AUC"],
            ["训练", "153,616", "360,000", ""],
            ["验证", "38,508", "90,000", ""],
            ["测试", "10", "5,000", "0.720"],
        ],
        font=15,
    )
    add_text(
        slide, L, Inches(4.7), W, Inches(1.7),
        [{"text": "先放入全部正样本，再补 257,876 个负样本。正样本占 42.7%。", "size": 16},
         {"text": "测试从 2023 年底度数至少为 1 的节点里随机抽 5,000 对，正样本占 0.20%。", "size": 16, "before": 6}],
    )
    footer(slide, "补充表 3")
    notes(slide, "然后 80/20 分成训练和验证。测试标签看 2026 年底是否相连，不过采样正样本。多层感知机层宽 1536、1024、819、10、1。每个 epoch 只抽 1,000 对。")


def slide_auc(prs):
    slide = blank(prs)
    title(slide, "0.720 是 20 次观察里的最大值")
    picture(slide, SI / "fig_heplain_auc.png", L, Inches(1.25), Inches(6.4), Inches(5.4))
    add_text(
        slide, Inches(7.2), Inches(1.6), Inches(5.5), Inches(4.6),
        [{"text": "第 70 轮 0.720，权重留在这里。", "size": 16},
         {"text": "第 100 轮降到 0.615。", "size": 16, "before": 10},
         {"text": "第 200 轮是 0.716。", "size": 16, "before": 10},
         {"text": "阈值 0.5：TP 4，FP 796。", "size": 16, "before": 10},
         {"text": "精确率 0.005，召回率 0.400。", "size": 16, "before": 10}],
    )
    footer(slide, "补充图 3  ·  纵轴从 0.50 起")
    notes(slide, "混淆矩阵还有 FN 6、TN 4,194，加起来是 5,000。正样本只占测试对的 0.20%，所以阈值 0.5 的精确率停在 0.005。10 个正样本下，大约 0.05 的起伏可以来自几对边，不能把 0.720 读成稳定高于 0.661。")


def slide_close(prs):
    slide = blank(prs)
    title(slide, "这份 SI 能说的就到这里")
    add_text(
        slide, L, Inches(1.3), Inches(6.0), Inches(0.4),
        [{"text": "可以说", "size": 18, "bold": True, "color": "1F4E79"}],
    )
    add_text(
        slide, L, Inches(1.85), Inches(6.0), Inches(4.4),
        [{"text": "49,191 篇用已有适配器抽出概念，再进同一张图。", "size": 16},
         {"text": "图是枢纽结构，2020 年后集中度持平。", "size": 16, "before": 12},
         {"text": "保存的检查点在这 5,000 对上是 0.720。", "size": 16, "before": 12}],
    )
    add_text(
        slide, Inches(6.8), Inches(1.3), Inches(5.9), Inches(0.4),
        [{"text": "先分开说", "size": 18, "bold": True, "color": "1F4E79"}],
    )
    add_text(
        slide, Inches(6.8), Inches(1.85), Inches(5.9), Inches(4.4),
        [{"text": "化学式会被写坏，清洗不负责改正。", "size": 16},
         {"text": "0.728、0.661 和约 0.94 是另两次评估。", "size": 16, "before": 12},
         {"text": "阈值 0.5 的精确率只有 0.005。", "size": 16, "before": 12}],
    )
    footer(slide, "补充信息第 4–5 节")
    notes(slide, "结束时回到开篇的界限。适配器目录是 qlora_out_official。model.pt 是第 70 轮。没有做专家评分，也没有做 GNN。")


def main():
    prs = Presentation()
    prs.slide_width = SW
    prs.slide_height = SH
    prs.core_properties.title = "heplain 补充信息"
    slide_cover(prs)
    slide_scope(prs)
    slide_table(prs)
    slide_qlora(prs)
    slide_examples(prs)
    slide_graph(prs)
    slide_neighbors(prs)
    slide_split(prs)
    slide_auc(prs)
    slide_close(prs)
    dest = OUT / "heplain_si_cn.pptx"
    prs.save(dest)
    print(dest, len(prs.slides))


if __name__ == "__main__":
    main()
