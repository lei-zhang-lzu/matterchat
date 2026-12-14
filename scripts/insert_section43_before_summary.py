"""在第4章 4.3 小结之前插入 MatterChat 续写内容，并将小结改为 4.4 且合并更新。"""
from __future__ import annotations

import shutil
import sys
from datetime import datetime
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, RGBColor
from docx.text.paragraph import Paragraph

DESKTOP = Path(r"C:\Users\lzu\Desktop")
# 优先使用未追加第5章的原始备份
SRC_CANDIDATES = [
    DESKTOP / "结构智能设计.docx",
    DESKTOP / "结构智能设计_备份_20260814_214418.docx",
    DESKTOP / "结构智能设计_备份_20260814_214407.docx",
]
OUT = DESKTOP / "结构智能设计.docx"
ALT_OUT = DESKTOP / "结构智能设计_续写4.3.docx"

ORIGINAL_SUMMARY = (
    "基于三维六切向反手性超材料提出了一种对称性破缺型超材料体系，该体系的丰富性为超材料的设计"
    "提供了广泛的候选解决方案。在此基础上，建立了两个适用于图神经网络（GNNs）训练的数据集，"
    "以适应各种图学习任务。并开发了一个基于GNNs的对称性破缺型超材料智能设计框架，实现了"
    "相对密度的准确预测（R2=0.9929）。此外，为了克服传统GNNs在全局结构特征建模方面的局限性，"
    "设计了一个多尺度结构感知注意力（MSA）模块。MSA模块的有效性在自定义数据集、公共基准数据集"
    "和基准GNNs架构上均得到了有效验证。通过结合MSA模块与物理先验信息，改进后的模型实现了"
    "应力-应变曲线的高精度预测，准确率高达97.65%。此外，使用GNNExplainer的可解释性分析提高了"
    "模型决策过程的透明度和可信度。基于这些，进一步提出了一种基于边属性的图生成策略，使对称性"
    "破缺型超材料能够根据指定的相对密度和应力-应变曲线进行定制设计。有限元模拟和相关实验进一步"
    "证实了逆向设计过程的高精度和实际可行性，展示了其在各种超材料和相关领域更广泛应用的巨大潜力。"
)

NEW_SUMMARY_EXTENSION = (
    "在超材料体系之外，本文进一步将图神经网络拓展至晶体材料场景：以 CHGNet 晶体图神经网络"
    "（原子图—键图双层消息传递）替代 4.1 节中的 GCN 基准网络，承担结构编码与 RAG 检索双重"
    "角色，并与 Q-Former、Mistral-7B 构成 MatterChat 多模态问答栈；SCIGEN 生成阶段亦引入 GNN "
    "稳定性筛选，形成「GNN 编码—大模型解读—GNN 筛选—GNN 再编码」的图学习闭环。结合 128,609 "
    "条 MP 结构的 RAG 数值融合、SISSO 吉布斯自由能混合计算及微信小程序「智语小悠」工程化部署，"
    "本章工作实现了从超材料人工图 G=(V,E,Eattr) 到晶体自然图（原子—键双层图）的 GNN 方法"
    "延伸，以及从桌面端 GNN 训练推理到移动端结构智能服务的完整贯通。"
)


def _find_src() -> Path:
    for p in SRC_CANDIDATES:
        if p.exists() and p.stat().st_size > 40_000_000:
            # 排除已含第5章的文件（段落数明显增多且体积变小）
            if "续写" in p.name:
                continue
            return p
    raise FileNotFoundError("未找到原始 结构智能设计.docx")


def _make_para_element(parent) -> Paragraph:
    new_p = OxmlElement("w:p")
    return Paragraph(new_p, parent)


def _style_run(run, size=12, east_asia="宋体", color=None):
    run.font.name = "Times New Roman"
    run.font.size = Pt(size)
    r = run._element.get_or_add_rPr()
    r.rFonts.set(qn("w:eastAsia"), east_asia)
    if color:
        run.font.color.rgb = color


def _insert_heading_before(ref: Paragraph, text: str, level: int = 2) -> Paragraph:
    new_para = _make_para_element(ref._parent)
    ref._p.addprevious(new_para._p)
    # 使用 heading style
    style_name = f"Heading {level}"
    try:
        new_para.style = style_name
    except KeyError:
        pass
    run = new_para.add_run(text)
    _style_run(run, size=14 if level == 2 else 12, east_asia="黑体")
    return new_para


def _insert_body_before(ref: Paragraph, text: str) -> Paragraph:
    new_para = _make_para_element(ref._parent)
    ref._p.addprevious(new_para._p)
    run = new_para.add_run(text)
    _style_run(run)
    new_para.paragraph_format.first_line_indent = Pt(24)
    new_para.paragraph_format.line_spacing = 1.5
    return new_para


def _insert_figure_before(ref: Paragraph, caption: str) -> Paragraph:
    new_para = _make_para_element(ref._parent)
    ref._p.addprevious(new_para._p)
    new_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = new_para.add_run(f"【此处插入插图】\n{caption}")
    _style_run(run, size=10.5, color=RGBColor(0x88, 0x88, 0x88))
    return new_para


def _section43_blocks() -> list[tuple[str, str]]:
    """4.3 节正文块（倒序插入）。"""
    return [
        ("figure", "图5-20  晶体材料智能问答中 GNN 的多路径复用示意。（a）CHGNet 原子图—键图编码；（b）RAG 检索与 SCIGEN 生成筛选。"),
        (
            "body",
            "工程部署方面，上述以 GNN 为核心的推理链路经 Flask 网关与微信小程序「智语小悠」对外"
            "提供服务：客户端负责交互与异步轮询，GPU 端串行执行 CHGNet 前向与 MatterChat 生成，"
            "避免并发 OOM；性质指纹缓存可在相同晶体图输入下跳过重复 GNN 编码。三页签分别对应"
            "通用对话、GNN 增强材料问答与 SCIGEN+GNN 结构生成，材料事件跨页签注入 Claude 上下文，"
            "使图神经网络推理结果可在移动端自然语言场景中复用。",
        ),
        (
            "body",
            "在结构生成环节，SCIGEN 约束扩散模型完成 motif 约束下的晶体结构采样后，可选 GNN "
            "对候选结构进行稳定性与热力学 screening，再经 CIF 导入 MatterChat 会话触发新一轮 "
            "CHGNet 编码与性质解读，形成「扩散生成 → GNN 筛选 → GNN 再编码 → 大模型问答」闭环。"
            "该流程与 4.2 节基于边属性 Eattr 的超材料图生成形成对照：前者在晶体坐标空间中采样，"
            "后者在人工拓扑图空间中枚举，但二者均以 GNN 作为结构—性能映射的核心算子。",
        ),
        (
            "body",
            "除主问答路径外，CHGNet GNN 嵌入亦驱动检索增强（RAG）模块：对 128,609 条 MP 训练"
            "结构预计算 GNN 图嵌入并建立索引，查询时对当前晶体图嵌入取 top-2 余弦邻居，以 DFT "
            "标签与模型输出融合，抑制带隙、形成能等标量幻觉。同一 GNN 编码器因而同时承担"
            "「变长原子图 → Q-Former 输入」与「固定维图向量 → 相似材料检索」两种角色，体现了"
            "图神经网络在结构智能设计中的基础地位。吉布斯自由能查询另以 SISSO 物理描述符补充"
            "温度修正，与 GNN 形成混合推理。",
        ),
        (
            "body",
            "具体而言，CHGNet 以原子图与键图（Line Graph）双层图表示晶体：原子图在 5 Å 截断内"
            "连边刻画两体相互作用，键图以化学键为节点引入三体与键角信息；经 AtomConv、BondConv "
            "与 AngleUpdate 四轮消息传递，输出 64 维原子级特征向量。与 4.1 节 GCN 在超材料图 "
            "G=(V,E) 上聚合节点邻域信息类似，CHGNet 在天然晶体图上实现了对成键环境、配位层状"
            "与局部几何的层次化编码，但图节点由人工拓扑节点换为真实原子与化学键，边属性则由"
            "Eattr 换为键长 RBF 与键角 Fourier 基，更贴近 DFT 所描述的真实材料结构。",
        ),
        (
            "body",
            "MatterChat 在此基础上采用 BLIP-2 范式：冻结 CHGNet GNN 输出的 [N_atoms, 64] 原子"
            "嵌入序列，经可训练 Q-Former 的 Cross-Attention 压缩为 32 个结构软提示，再对齐冻结的 "
            "Mistral-7B-Instruct 生成性质回答。Cross-Attention 与 4.1 节 MSA 模块同属注意力机制"
            "对图特征的加权聚合，但前者服务于多模态语言生成，后者服务于应力—应变曲线回归；"
            "二者共同说明：图神经网络提取的结构表征需通过适当的读出与融合模块，方可对接不同下游"
            "任务。Materials Project 结构经服务端 mp-api 拉取为 pymatgen Structure 后进入 GNN "
            "编码流水线，API 密钥不下发客户端。",
        ),
        (
            "body",
            "针对上述差异，本文设计以 GNN 为结构感知核心的四层集成架构：微信小程序负责交互；"
            "Flask 网关代理 MatterChat（:8000）与 SCIGEN（:8001）GPU 服务；MatterChat 端以 "
            "CHGNet GNN 为统一结构编码器，支撑问答、RAG 与 SISSO 管线；SCIGEN 端在扩散生成后"
            "以 GNN 完成稳定性筛选。该架构将 4.1–4.2 节桌面端 GNN 训练—推理经验延伸至移动端，"
            "使图神经网络由超材料力学预测工具升级为晶体材料智能服务的底层结构引擎。",
        ),
        (
            "body",
            "从前述 4.1–4.2 节可知，图神经网络是对称性破缺型超材料智能设计的核心算子：GCN 在"
            "图 G=(V,E) 或 G=(V,E,Eattr) 上通过邻域消息传递学习相对密度与应力—应变响应，MSA "
            "模块进一步以多头注意力扩展 GNN 的全局感知能力，4.2 节则以边属性矩阵驱动图空间逆向"
            "生成。晶体材料虽不以人工周期微结构为对象，但同样具备天然的图结构表示——每个晶体"
            "均可映射为原子为节点、化学键为边的图，其性质预测与生成因而同样适合 GNN 建模。",
        ),
        (
            "body",
            "上述超材料 GNN 框架在周期性微结构体系中验证了结构—力学性能映射与逆向生成的有效性。"
            "本节将同一「图结构输入 → GNN 表征 → 下游任务」范式拓展至晶体材料领域：与超材料以"
            "人工图 G=(V,E,Eattr) 描述拓扑缺陷不同，晶体材料以 CIF 表征真实原子排列，其 GNN "
            "建模自然指向 CHGNet 等晶体图神经网络；实验人员则需在移动端以自然语言查询带隙、形成能"
            "及吉布斯自由能等性质。MatterChat 以 GNN 为「结构眼睛」、大语言模型为「语言接口」，"
            "为晶体材料结构智能设计提供了可落地的多模态路径。",
        ),
        ("heading", "4.3 晶体材料智能问答与移动端集成"),
    ]


def _insert_section_before(ref: Paragraph) -> None:
    """在 4.3 小结 之前依次插入（后 insert 的在前，故倒序调用）。"""
    blocks = _section43_blocks()

    anchor = ref
    for kind, content in blocks:
        if kind == "heading":
            anchor = _insert_heading_before(anchor, content, level=2)
        elif kind == "figure":
            anchor = _insert_figure_before(anchor, content)
        else:
            anchor = _insert_body_before(anchor, content)


def _update_summary(doc: Document) -> None:
    for para in doc.paragraphs:
        t = para.text.strip()
        if t == "4.3 小结" or t.startswith("4.3 小结"):
            para.clear()
            run = para.add_run("4.4 小结")
            _style_run(run, size=14, east_asia="黑体")
            try:
                para.style = "Heading 2"
            except KeyError:
                pass
            continue
        if t == ORIGINAL_SUMMARY or (
            t.startswith("基于三维六切向反手性超材料") and "R2=0.9929" in t
        ):
            para.clear()
            run = para.add_run(ORIGINAL_SUMMARY + NEW_SUMMARY_EXTENSION)
            _style_run(run)
            para.paragraph_format.first_line_indent = Pt(24)
            para.paragraph_format.line_spacing = 1.5
            return


def main() -> None:
    src = _find_src()
    backup = DESKTOP / f"结构智能设计_备份_{datetime.now():%Y%m%d_%H%M%S}.docx"
    shutil.copy2(src, backup)
    print(f"已备份: {backup}")

    doc = Document(str(src))

    summary_para = None
    for para in doc.paragraphs:
        if para.text.strip() in ("4.3 小结", "4.4 小结") or para.text.strip().startswith("4.3 小结"):
            summary_para = para
            break

    if summary_para is None:
        print("未找到「4.3 小结」标题，请检查文档结构。", file=sys.stderr)
        sys.exit(1)

    # 若已插入过 4.3 晶体材料，则跳过
    for para in doc.paragraphs:
        if "4.3 晶体材料智能问答" in para.text:
            print("文档已含 4.3 晶体材料节，跳过重复插入。")
            sys.exit(0)

    _insert_section_before(summary_para)
    _update_summary(doc)

    try:
        doc.save(str(OUT))
        print(f"已更新: {OUT}")
    except PermissionError:
        doc.save(str(ALT_OUT))
        print(f"原文件被占用，已保存: {ALT_OUT}")


if __name__ == "__main__":
    main()
