"""生成 MatterChat 项目总结 PPT。"""
from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

OUT = Path(__file__).resolve().parent.parent / "MatterChat_项目总结_模型详解.pptx"

ACCENT = RGBColor(148, 7, 10)  # #94070a
DARK = RGBColor(34, 34, 34)
GRAY = RGBColor(90, 90, 90)
BLUE = RGBColor(46, 117, 182)
GREEN = RGBColor(46, 139, 87)
LIGHT_BLUE = RGBColor(222, 235, 247)
LIGHT_GREEN = RGBColor(226, 240, 217)
LIGHT_GRAY = RGBColor(242, 242, 242)


def _set_title(slide, title: str, subtitle: str = "") -> None:
    slide.shapes.title.text = title
    if subtitle and len(slide.placeholders) > 1:
        slide.placeholders[1].text = subtitle


def _add_bullets(text_frame, items: list[str], size: int = 20) -> None:
    text_frame.clear()
    for i, line in enumerate(items):
        p = text_frame.paragraphs[0] if i == 0 else text_frame.add_paragraph()
        p.text = line
        p.level = 0
        p.font.size = Pt(size)
        p.font.color.rgb = DARK
        p.space_after = Pt(6)


def _add_section_slide(prs: Presentation, title: str, subtitle: str = "") -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[0])
    slide.shapes.title.text = title
    slide.placeholders[1].text = subtitle
    slide.shapes.title.text_frame.paragraphs[0].font.color.rgb = ACCENT


def _add_content_slide(prs: Presentation, title: str, bullets: list[str], size: int = 20) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    _set_title(slide, title)
    body = slide.placeholders[1].text_frame
    _add_bullets(body, bullets, size=size)


def _add_two_col_slide(prs: Presentation, title: str, left: list[str], right: list[str]) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[5])  # blank
    # title box
    tx = slide.shapes.add_textbox(Inches(0.5), Inches(0.3), Inches(9), Inches(0.8))
    tf = tx.text_frame
    tf.text = title
    tf.paragraphs[0].font.size = Pt(32)
    tf.paragraphs[0].font.bold = True
    tf.paragraphs[0].font.color.rgb = ACCENT

    for items, x in ((left, 0.5), (right, 5.2)):
        box = slide.shapes.add_textbox(Inches(x), Inches(1.2), Inches(4.3), Inches(5.5))
        _add_bullets(box.text_frame, items, size=18)


def _flow_box(
    slide,
    left,
    top,
    width,
    height,
    text: str,
    *,
    fill: RGBColor = LIGHT_GRAY,
    font_size: int = 14,
    bold: bool = False,
    font_color: RGBColor = DARK,
):
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    shape.line.color.rgb = BLUE
    shape.line.width = Pt(1.5)
    tf = shape.text_frame
    tf.clear()
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.text = text
    p.alignment = PP_ALIGN.CENTER
    p.font.size = Pt(font_size)
    p.font.bold = bold
    p.font.color.rgb = font_color
    return shape


def _flow_arrow(slide, x1, y1, x2, y2, *, color: RGBColor = BLUE):
    conn = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, x1, y1, x2, y2)
    conn.line.color.rgb = color
    conn.line.width = Pt(2.0)
    conn.line.end_arrowhead = True
    return conn


def _flow_label(slide, left, top, width, height, text: str, *, color: RGBColor = ACCENT, size: int = 12):
    box = slide.shapes.add_textbox(left, top, width, height)
    tf = box.text_frame
    tf.text = text
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    p.font.size = Pt(size)
    p.font.bold = True
    p.font.color.rgb = color
    return box


def _add_architecture_flowchart_slide(prs: Presentation) -> None:
    """CHGNet 双路径架构流程图（问答 + RAG）。"""
    slide = prs.slides.add_slide(prs.slide_layouts[5])
    tx = slide.shapes.add_textbox(Inches(0.5), Inches(0.25), Inches(9), Inches(0.7))
    tx.text_frame.text = "MatterChat 结构编码双路径流程图"
    tx.text_frame.paragraphs[0].font.size = Pt(30)
    tx.text_frame.paragraphs[0].font.bold = True
    tx.text_frame.paragraphs[0].font.color.rgb = ACCENT

    W = Inches(3.6)
    H = Inches(0.72)
    cx = Inches(3.2)

    b1 = _flow_box(
        slide, cx, Inches(1.0), W, H,
        "CHGNet 结构编码器",
        fill=LIGHT_BLUE, bold=True, font_size=16,
    )
    b2 = _flow_box(
        slide, cx, Inches(1.95), W, H,
        "每个原子 64 维特征向量\n[N_atoms, 64]",
        fill=LIGHT_BLUE, font_size=14,
    )
    _flow_arrow(slide, cx + W / 2, Inches(1.72), cx + W / 2, Inches(1.95))

    split_y = Inches(2.95)
    _flow_label(slide, cx - Inches(0.1), Inches(2.78), W, Inches(0.35), "↓ 分叉", color=BLUE, size=11)

    # QA path (center column)
    qa_x = cx
    _flow_label(slide, qa_x, Inches(3.05), W, Inches(0.35), "问答路径", color=ACCENT, size=13)

    b3 = _flow_box(
        slide, qa_x, Inches(3.45), W, Inches(0.62),
        "query_tokens [1, 32, 768]",
        fill=LIGHT_GRAY, font_size=13, font_color=ACCENT,
    )
    _flow_label(slide, qa_x + Inches(0.2), Inches(4.08), Inches(3.2), Inches(0.3), "「我要问什么」", color=GRAY, size=11)

    b4 = _flow_box(
        slide, qa_x, Inches(4.35), W, Inches(0.72),
        "Q-Former\n(BERT + Cross-Attention)",
        fill=LIGHT_GRAY, font_size=13, font_color=ACCENT,
    )
    _flow_label(slide, qa_x + Inches(0.2), Inches(5.08), Inches(3.2), Inches(0.3), "「结构里有什么」", color=GRAY, size=11)

    b5 = _flow_box(slide, qa_x, Inches(5.35), W, Inches(0.58), "Linear(768 → 4096)", fill=LIGHT_GRAY, font_size=13)
    b6 = _flow_box(slide, qa_x, Inches(6.05), W, Inches(0.58), "Mistral-7B-Instruct", fill=LIGHT_BLUE, bold=True, font_size=14)

    mid = qa_x + W / 2
    _flow_arrow(slide, mid, Inches(2.67), mid, Inches(3.45))
    _flow_arrow(slide, mid, Inches(4.07), mid, Inches(4.35))
    _flow_arrow(slide, mid, Inches(5.07), mid, Inches(5.35))
    _flow_arrow(slide, mid, Inches(5.93), mid, Inches(6.05))

    # RAG path (right column)
    rag_x = Inches(6.85)
    rag_w = Inches(2.8)
    _flow_label(slide, rag_x, Inches(2.72), rag_w, Inches(0.35), "RAG 路径 →", color=GREEN, size=13)

    b_rag = _flow_box(
        slide, rag_x, Inches(3.15), rag_w, Inches(1.05),
        "mean-pool → [64]\n余弦相似度检索\n相似 MP 材料",
        fill=LIGHT_GREEN, font_size=13, font_color=GREEN,
    )
    b_rag2 = _flow_box(
        slide, rag_x, Inches(4.45), rag_w, Inches(0.95),
        "top-2 邻居标签\n数值平均 / 布尔投票",
        fill=LIGHT_GREEN, font_size=12,
    )

    split_x = cx + W
    rag_mid_x = rag_x + rag_w / 2
    _flow_arrow(
        slide,
        split_x,
        Inches(2.31),
        rag_mid_x,
        Inches(3.15),
        color=GREEN,
    )
    _flow_arrow(slide, rag_mid_x, Inches(4.20), rag_mid_x, Inches(4.45), color=GREEN)

    # Input / output notes
    _flow_box(
        slide, Inches(0.45), Inches(1.95), Inches(2.2), Inches(0.72),
        "输入：pymatgen\nStructure (CIF)",
        fill=RGBColor(255, 255, 255), font_size=12,
    )
    _flow_arrow(slide, Inches(2.65), Inches(2.31), cx, Inches(2.31))

    _flow_box(
        slide, Inches(0.45), Inches(6.05), Inches(2.2), Inches(0.72),
        "输出：自然语言\n性质回答",
        fill=RGBColor(255, 255, 255), font_size=12,
    )
    _flow_arrow(slide, qa_x, Inches(6.34), Inches(2.65), Inches(6.34), color=BLUE)

    note = slide.shapes.add_textbox(Inches(0.5), Inches(6.75), Inches(9), Inches(0.5))
    note.text_frame.text = (
        "同一次 CHGNet 编码：问答路径走 Q-Former→Mistral；RAG 路径 mean-pool 后检索 128k 训练库，融合 MP 标签防幻觉"
    )
    note.text_frame.paragraphs[0].font.size = Pt(11)
    note.text_frame.paragraphs[0].font.color.rgb = GRAY

    # suppress unused variable warnings
    _ = (b1, b2, b3, b4, b5, b6, b_rag, b_rag2, split_y)


def build() -> Path:
    prs = Presentation()
    prs.slide_width = Inches(10)
    prs.slide_height = Inches(7.5)

    # 1 封面
    s = prs.slides.add_slide(prs.slide_layouts[0])
    s.shapes.title.text = "MatterChat 材料智能问答平台"
    s.placeholders[1].text = (
        "结构感知多模态 LLM · RAG 增强 · 微信小程序 · SCIGEN 结构生成\n"
        "课题组 AI 小程序集成项目总结  |  2026"
    )
    s.shapes.title.text_frame.paragraphs[0].font.color.rgb = ACCENT

    # 2 背景
    _add_content_slide(
        prs,
        "项目背景",
        [
            "材料科学需要同时理解晶体结构（3D 原子排布）与自然语言（文献、性质描述）",
            "通用大模型（GPT-4 等）难以直接处理 CIF/结构图，性质预测精度有限",
            "MatterChat（Nature Machine Intelligence, 2026）提出结构感知多模态 LLM",
            "本项目的工程目标：将 MatterChat 接入课题组微信小程序，服务材料问答与结构生成",
            "论文：https://doi.org/10.1038/s42256-026-01214-y",
        ],
    )

    # 3 整体架构
    _add_content_slide(
        prs,
        "系统整体架构",
        [
            "微信小程序（智语小悠）",
            "    ↓ HTTPS / 局域网 HTTP",
            "Flask 站点（eips-lab.com :5003 / 本地 :5000）",
            "    ├─ /api/mini/matterchat/*  → MatterChat FastAPI :8000（GPU）",
            "    └─ /api/mini/scigen/*      → SCIGEN FastAPI :8001（GPU）",
            "异步任务 + 轮询：规避微信 wx.request 60 秒超时",
            "本地联调：config.js USE_LOCAL_DEV=true；生产：apiBase=https://eips-lab.com",
        ],
    )

    # 4 MatterChat 模型
    _add_content_slide(
        prs,
        "MatterChat 模型原理",
        [
            "输入：pymatgen Structure（CIF）+ 英文/映射后英文 prompt",
            "CHGNet（冻结）：结构 → 原子级 embedding [N_atoms × 64]",
            "Q-Former 桥（可训）：32 个 query token 对齐结构与语言",
            "Mistral-7B-Instruct（冻结）：生成自然语言回答",
            "支持 12 类材料任务：化学式、空间群、带隙、形成能、稳定性、磁性等",
            "化合物吉布斯自由能：MatterChat 形成能 → SISSO ΔGf(T)（Bartel 2018）",
            "训练数据：Materials Project 约 14.3 万晶体结构",
        ],
    )

    # ── 专题一：CHGNet ──
    _add_section_slide(
        prs,
        "专题一：CHGNet 结构编码器",
        "Crystal Hamiltonian Graph Neural Network  |  MatterChat 的「结构眼睛」",
    )
    _add_content_slide(
        prs,
        "CHGNet 是什么？",
        [
            "CHGNet = Crystal Hamiltonian Graph Neural Network（晶体哈密顿图神经网络）",
            "UC Berkeley / Materials Project 团队，Nature Machine Intelligence 2023",
            "通用机器学习势函数（MLIP）：从结构预测能量 e、力 f、应力 s、磁矩 m",
            "在 MPtrj（Materials Project Trajectory）等大规模 DFT 数据上预训练",
            "MatterChat 用法：不跑能量预测头，只取 message passing 后的 atom_feas",
            "输出：每个原子 64 维特征向量 [N_atoms, 64]，参数完全冻结",
        ],
        size=18,
    )
    _add_content_slide(
        prs,
        "CHGNet：双图架构",
        [
            "原子图（Atom Graph）：节点=原子，5 Å 截断内连边 → 两体（键）相互作用",
            "键图（Bond Graph / Line Graph）：节点=化学键，共享原子且键长<3 Å 连边",
            "键图使模型感知三体（键角）信息，如 H-O-H 角度",
            "Structure → CrystalGraphConverter → 原子图 + 键图 + 角信息",
            "默认超参：atom/bond/angle_fea_dim=64，n_conv=4 轮消息传递",
        ],
        size=18,
    )
    _add_content_slide(
        prs,
        "CHGNet：消息传递三层",
        [
            "AtomConv：聚合 [中心原子, 键特征, 邻居原子] → 更新 64 维原子向量（残差）",
            "BondConv：在键图上传播，融入角信息 → 更新键特征",
            "AngleUpdate：三体项，刻画键角对局域环境的影响",
            "4 轮堆叠后，每个原子向量编码多跳邻域的化学与几何信息",
            "编码方式：元素 AtomEmbedding；键长 RadialBessel RBF；键角 Fourier 基",
        ],
        size=18,
    )
    _add_content_slide(
        prs,
        "CHGNet 在 MatterChat 中的用法",
        [
            "加载：CHGNet.load('MPtrj-efsm')，权重 e30f77s348m32.pth.tar",
            "predict_structure_embedding(structure) → atom_feas [N, 64]",
            "使用 model_embedding.py 变体：跳过 MLP readout，直接返回原子特征",
            "问答路径：完整 [N, 64] → Q-Former cross-attention（每原子一个结构 token）",
            "RAG 路径：mean-pool → [64] 固定向量 → 余弦相似度检索相似材料",
            "同 session 可缓存 embedding，跳过重复 CHGNet 编码",
        ],
        size=18,
    )
    _add_architecture_flowchart_slide(prs)

    # ── 专题二：桥接模型 ──
    _add_section_slide(
        prs,
        "专题二：桥接模型（Bridge）",
        "BLIP-2 范式  |  query_tokens + Q-Former + llm_proj",
    )
    _add_content_slide(
        prs,
        "为什么需要桥接？",
        [
            "模态鸿沟：CHGNet 输出数值向量 [N×64]，Mistral 输入离散 token + 4096 维隐空间",
            "CHGNet 懂结构，Mistral 懂语言，但两者无法直接对话",
            "桥接任务：把「晶体长什么样」压缩成 LLM 能理解的软提示（soft prompt）",
            "设计思路来自 BLIP-2（Salesforce）：冻结两端大模型，只训练中间连接器",
            "MatterChat 真正新训的部分就是桥接（参数量远小于 CHGNet + Mistral）",
        ],
        size=18,
    )
    _add_content_slide(
        prs,
        "桥接三件套",
        [
            "① query_tokens [1, 32, 768]：32 个可学习「结构摘要槽」，训练学会向 CHGNet 提什么问题",
            "② Q-Former（BERT + Cross-Attention）：query 通过 cross-attn 逐原子阅读结构",
            "③ llm_proj：Linear(768 → 4096)，Q-Former 输出对齐 Mistral 隐空间",
            "冻结：CHGNet + Mistral-7B-Instruct  |  可训：query_tokens + Qformer + llm_proj",
            "官方权重：model_weight/model_weights.ckpt",
            "配置：num_query_token=32，qformer_text_input=False（结构在 Q-Former，问题在 Mistral）",
        ],
        size=17,
    )
    _add_content_slide(
        prs,
        "桥接：推理数据流",
        [
            "Structure → CHGNet → material_embed [1, N_atoms, 64]",
            "query_tokens → Q-Former(cross-attn) → llm_proj → inputs_llm [1, 32, 4096]",
            "英文 prompt → Mistral tokenizer → prompt embed [1, L, 4096]",
            "拼接：[32 个结构软提示 | 问题 token] → Mistral.generate() → 文本答案",
            "LLM 生成每个词时都能 attend 到前面 32 个结构软提示 → 结构感知问答",
            "类 BLIP-2：图像 patch → 原子 embedding；ViT → CHGNet；Flan-T5 → Mistral",
        ],
        size=17,
    )
    _add_content_slide(
        prs,
        "桥接：训练策略",
        [
            "输入序列：[32 结构软提示 | 问题 token | 答案 token]",
            "Loss：结构软提示 label=-100（不算）；问题部分 label=-100；答案部分算交叉熵",
            "训练数据：text_input=英文问题，text=英文答案，structure=对应晶体",
            "CHGNet 冻结，embedding 在线或预计算；梯度只回传到桥接三件套",
            "目标：让 32 个 query 学会从任意大小晶体中抽取 LLM 可用的结构摘要",
        ],
        size=18,
    )

    # ── 专题三：Cross-Attention ──
    _add_section_slide(
        prs,
        "专题三：Cross-Attention 交叉注意力",
        "Q-Former 桥接的核心机制  |  Query 读 Encoder",
    )
    _add_content_slide(
        prs,
        "Self-Attention vs Cross-Attention",
        [
            "Self-Attention：Q、K、V 来自同一序列 → 序列内部关系（query 之间互看）",
            "Cross-Attention：Q 来自 Decoder 侧，K/V 来自 Encoder 侧 → 跨模态对齐",
            "MatterChat 映射：",
            "  Q 侧 = 32 个 query_tokens [32, 768]（「我要问什么」）",
            "  K/V 侧 = CHGNet atom_feas [N_atoms, 64]（「结构里有什么」）",
            "作用：让固定 32 个 query 从变长 N 个原子中选择性抽取结构信息",
        ],
        size=17,
    )
    _add_content_slide(
        prs,
        "Cross-Attention 计算过程",
        [
            "Q = W_q · H_query          （query_tokens，768 维）",
            "K = W_k · H_encoder        （原子 embedding 64 维 → 投影到注意力空间）",
            "V = W_v · H_encoder",
            "Attention = softmax(QK^T / √d_k) · V",
            "注意力矩阵 [32, N_atoms]：第 i 行 = 第 i 个 query 对每个原子的关注权重",
            "Multi-Head（12 头）：不同头学不同「看结构的角度」，输出拼接",
        ],
        size=17,
    )
    _add_content_slide(
        prs,
        "Q-Former 每层结构",
        [
            "对每个 query token 依次执行：",
            "  ① Self-Attention — query 之间互相交流",
            "  ② Cross-Attention — query 读取 encoder_hidden_states（CHGNet 原子）",
            "  ③ Feed-Forward — 非线性变换",
            "cross_attention_freq=2：每隔 2 层 BERT 插一层 Cross-Attn（约 3 次）",
            "代码：BertSelfAttention 中 is_cross_attention 时 K/V 来自 encoder_hidden_states",
            "encoder_width=64 必须与 CHGNet atom_fea_dim 一致",
        ],
        size=17,
    )
    _add_content_slide(
        prs,
        "Cross-Attention 为何优于简单拼接？",
        [
            "直接拼 [N,64] 进 LLM：N 随材料变化，序列长度不固定，大结构会撑爆上下文",
            "全局 mean-pool 成一个向量：丢失「哪个原子重要」的信息",
            "32 query + Cross-Attention：固定 32 槽位；可学习「看哪里」；任意 N 均可处理",
            "本质：可学习的、带注意力的池化/摘要机制",
            "完整链路：Structure → CHGNet → [N,64] → Cross-Attn → [32,768] → llm_proj → Mistral",
        ],
        size=18,
    )

    # ── 专题四：SISSO 吉布斯自由能 ──
    _add_section_slide(
        prs,
        "专题四：SISSO 温度依赖吉布斯自由能",
        "Bartel et al. Nat. Commun. 2018  |  MatterChat 化合物 ΔGf(T) 估算",
    )
    _add_content_slide(
        prs,
        "为什么需要 SISSO？",
        [
            "Materials Project 等数据库主要提供 0 K DFT 形成焓 ΔHf，缺少有限温度 Gibbs 自由能",
            "实验/相图/Pourbaix 分析需要 ΔGf(T)，传统做法依赖 phonon + 热容或 CALPHAD，成本高",
            "Bartel et al. (2018) 用 SISSO 从 ~1300 种固体 DFT 数据中发现简洁解析描述符",
            "核心思想：固体 ΔGf(T) 的温度修正 Gδ(T) 可由少量结构描述符 + T 解析表达",
            "MP / pymatgen 已集成：GibbsComputedStructureEntry，Pourbaix 等场景常用 300 K",
            "论文：https://doi.org/10.1038/s41467-018-06682-4",
        ],
        size=17,
    )
    _add_content_slide(
        prs,
        "SISSO 方法是什么？",
        [
            "SISSO = Sure Independence Screening and Sparsity Operator（确定独立筛选 + 稀疏算子）",
            "一种符号回归 / 压缩 sensing 方法：从大量候选解析式中筛选最稀疏、最准确的形式",
            "输入：结构描述符（体积 V、质量 m、元素属性等）× 温度 T 的组合特征空间",
            "输出：可解释的闭式公式 Gδ(T)，而非黑箱神经网络",
            "Bartel 2018 在 ~1295 个 MP 固体上训练，交叉验证 MAE ≈ 50 meV/atom",
            "与 CALPHAD、实验相比：精度有限，但计算成本极低（单次 DFT 结构即可）",
        ],
        size=17,
    )
    _add_content_slide(
        prs,
        "热力学框架：ΔGf(T) 如何组成",
        [
            "吉布斯生成自由能（每化学式单位，eV）：",
            "  ΔGf(T) = N_atom · [ΔHf + Gδ(T)] − Σ αi · Gi(T)",
            "ΔHf：0 K 形成焓 per atom（MP 凸包相对元素参考态，eV/atom）",
            "Gδ(T)：SISSO 学到的固相温度修正项（eV/atom），仅对化合物非零",
            "Gi(T)：各元素在温度 T 的 Gibbs 化学势（FactSage 表，pymatgen g_els.json）",
            "单质元素：ΔGf(T) ≡ 0（相对自身参考态，按热力学定义）",
        ],
        size=16,
    )
    _add_content_slide(
        prs,
        "SISSO 描述符 Gδ(T)（Bartel Eq. 4）",
        [
            "Gδ 只依赖三个量（无需 phonon、无需实验 Cp）：",
            "  V = 每原子体积 (Å³/atom)  ← 来自 DFT 弛豫结构",
            "  m = 约化质量 (amu)        ← 来自化学式（Eq. 6 元素对加权）",
            "  T = 温度 (K)              ← 用户指定，300–2000 K",
            "闭式公式（eV/atom）：",
            "  Gδ = [−2.48×10⁻⁴ lnV − 8.94×10⁻⁵ m/V]·T + 0.181 lnT − 0.882",
            "同组成不同多型仅通过 V 区分；缺陷、非化学计量、无序未建模",
        ],
        size=16,
    )
    _add_content_slide(
        prs,
        "SISSO 所需输入与数据来源",
        [
            "必需输入（化合物）：",
            "  ① 晶体结构（CIF / pymatgen Structure）→ 体积 V",
            "  ② 形成焓 ΔHf（eV/atom）→ MP 相图或 MatterChat 推理",
            "  ③ 温度 T（默认 300 K，环境变量 MATTERCHAT_GIBBS_TEMP）",
            "内置数据（无需用户提供）：",
            "  Gi(T)：pymatgen entries/data/g_els.json（FactSage 元素 Gibbs）",
            "  常见气体（CO₂ 等）：NIST-JANAF 实验 ΔGf，不走 SISSO",
            "MP API：get_entries_in_chemsys(..., use_gibbs=300) 可批量获取 Gibbs entries",
        ],
        size=16,
    )
    _add_content_slide(
        prs,
        "MatterChat 中的 SISSO 集成流程",
        [
            "触发：用户问「吉布斯自由能 / 自由能 / Gibbs free energy」（property_specs）",
            "【步骤 1】形成能 ΔHf：",
            "  MatterChat 推理（可选 RAG 融合）→ 失败则 session/MP 缓存 → MP API",
            "【步骤 2】SISSO：gibbs_sisso.py → ΔGf(T) per atom",
            "  兼容 pymatgen.entries / analysis.compatibility 两路径 + 原生回退实现",
            "回答格式：",
            "  「步骤1 形成能 … → 步骤2 SISSO @ 300K → ΔGf = … eV/atom」+ 误差说明",
            "单质直接返回 ΔGf=0 并提示查凸包/形成能评估晶型稳定性",
        ],
        size=16,
    )
    _add_two_col_slide(
        prs,
        "SISSO：精度、局限与适用场景",
        [
            "适用：",
            "  无机晶体固体化合物",
            "  300–1800 K 快速估算",
            "  MP 数据管线 / Pourbaix",
            "  与 MatterChat 形成能联用",
            "精度：",
            "  ~50 meV/atom（论文 CV）",
            "  非实验热力学数据",
        ],
        [
            "局限：",
            "  单质 ΔGf 恒为 0",
            "  同组成多型只靠 V 区分",
            "  不含 phonon / 非谐效应",
            "  非化学计量与缺陷未建模",
            "不适用：",
            "  需要实验级 ΔG 的场合",
            "  复杂 CALPHAD 相平衡",
        ],
    )

    # 5 API 服务
    _add_content_slide(
        prs,
        "MatterChat API 服务（FastAPI :8000）",
        [
            "POST /api/session/fetch-mp — 化学式/mp-id 加载 MP 结构（list_only 候选列表）",
            "POST /api/session/upload-cif — 上传 CIF 创建会话",
            "POST /api/chat — 材料问答（session_id + question + use_rag）",
            "化合物自由能：自动走 形成能 → SISSO 两步管线（sisso_used 字段）",
            "GET  /api/health — 模型/RAG/MP Key 状态",
            "结构 embedding 会话缓存：同材料多轮问答跳过重复 CHGNet 编码",
            "MATTERCHAT_PRELOAD=1 启动预加载，减少首次等待",
        ],
    )

    # 6 RAG
    _add_content_slide(
        prs,
        "RAG 相似材料增强",
        [
            "对齐 inference_MatterChat_RAG_fig5.py：检索 + 投票/平均融合",
            "训练库：128,609 条（Material_data_postprocess1_out_correct_train.pkl）",
            "结构向量：CHGNet atom embedding → mean-pool → 64 维 → 余弦相似度（sim）",
            "top-2 相似材料 + 模型输出 → 布尔 3 票多数 / 数值三者平均",
            "索引缓存：.rag_emb.npz（约 32 MB），断点续建 .rag_emb.partial.npz",
            "带隙 eV；形成能 / 凸包距离 eV/atom；中文提问自动格式化单位",
        ],
    )

    # 7 小程序
    _add_content_slide(
        prs,
        "微信小程序功能",
        [
            "三页签：通用对话（Claude）| 材料问答（MatterChat）| 结构生成（SCIGEN）",
            "材料页：化学式/mp-id 加载 → MP 候选列表 → 点选 → 提问",
            "RAG 开关：默认开启；health 显示索引进度 index_done / index_total",
            "热力学建议问题：形成能、凸包、稳定性、吉布斯自由能、实验观测、带隙等",
            "SCIGEN 生成完成后「用于问答」一键加载 CIF 到 MatterChat",
            "材料问答异步 job_id 轮询，最长约 5 分钟",
        ],
    )

    # 8 SCIGEN
    _add_content_slide(
        prs,
        "SCIGEN 结构生成（:8001）",
        [
            "论文：Structural constraint integration…（Nature Materials, arXiv:2407.04557）",
            "约束扩散生成：Kagome / 蜂窝 / 三角 / 方形等几何 motif",
            "POST /api/generate → job_id；GPU 扩散数分钟；轮询 /api/jobs/{id}",
            "输出 CIF → 小程序一键导入材料问答会话",
            "独立 conda 环境 scigen（与 matterchat_5080 分离）",
        ],
    )

    # 9 部署
    _add_content_slide(
        prs,
        "部署模式",
        [
            "本地开发：MatterChat :8000 + Flask :5000 + 小程序 USE_LOCAL_DEV",
            "生产环境：eips-lab.com Nginx → Flask :5003 → 同机 GPU :8000/:8001",
            "注意：本地 MatterChat 不会自动服务线上小程序，需生产服务器独立部署",
            "RAG 部署需同步 pkl + .rag_emb.npz，避免重复 1～2 小时建索引",
            "详见 research_team_wesite/deploy/matterchat-production.md",
        ],
    )

    # 10 技术栈
    _add_two_col_slide(
        prs,
        "技术栈一览",
        [
            "MatterChat / CHGNet / PyTorch",
            "Mistral-7B-Instruct",
            "FastAPI + uvicorn",
            "Flask + httpx 代理",
            "Materials Project API",
            "pymatgen / CIF",
        ],
        [
            "微信小程序（wx.request 轮询）",
            "Claude API（通用对话）",
            "SCIGEN / DiffCSP 扩散",
            "SQLite mini_jobs 异步任务",
            "conda: matterchat_5080, scigen",
            "Nginx + 宝塔 Python 5003",
        ],
    )

    # 11 已实现能力
    _add_content_slide(
        prs,
        "已实现核心能力",
        [
            "✓ MatterChat GPU 推理 API + 会话管理 + MP 结构拉取",
            "✓ RAG 实时检索（128k 索引）+ 性质融合 + sim 相似度展示",
            "✓ 数值回答单位（eV / eV/atom）+ 中文格式化",
            "✓ Flask 小程序代理 + 异步问答 + 材料记忆",
            "✓ SCIGEN 结构生成 + 生成结构导入问答",
            "✓ 性质问答缓存：相同结构+问题跳过 GPU 推理",
            "✓ 化合物 ΔGf(T)：MatterChat 形成能 + SISSO（Bartel 2018 / pymatgen）",
            "✓ 异步任务 + 停止按钮 + 永不超时轮询",
        ],
    )

    # 12 局限与展望
    _add_content_slide(
        prs,
        "局限与后续工作",
        [
            "模型对带隙等数值仍有生成偏差，RAG 可缓解但依赖相似材料质量",
            "RAG 检索采用 mean-pool 余弦相似度，与论文 cos_sim2 略有差异",
            "SISSO ΔGf 典型误差 ~50 meV/atom；单质恒为 0，需用凸包/形成能判稳定性",
            "生产 eips-lab.com 需完成 GPU 服务常驻与 .rag_emb.npz 同步",
            "可选：论文式 cos_sim2 检索、MP 真值对照展示、多材料对比会话",
            "可选： systemd/宝塔守护 uvicorn、监控与日志告警",
        ],
    )

    # 13 结束
    s = prs.slides.add_slide(prs.slide_layouts[0])
    s.shapes.title.text = "谢谢"
    s.placeholders[1].text = (
        "MatterChat_code  |  research_team_wesite/miniprogram  |  SCIGEN\n"
        "本地启动：uvicorn :8000 + Flask :5000 + 微信开发者工具"
    )

    prs.save(str(OUT))
    return OUT


if __name__ == "__main__":
    path = build()
    print(f"已生成: {path}")
