"""在第4章之后续写第5章（MatterChat 微信小程序集成），追加至桌面 结构智能设计.docx。"""
from __future__ import annotations

import shutil
import sys
from datetime import datetime
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Pt, RGBColor

DESKTOP = Path(r"C:\Users\lzu\Desktop")
SRC = next(
    p for p in DESKTOP.glob("*.docx")
    if not p.name.startswith("~$") and p.stat().st_size > 1_000_000
)
BACKUP = DESKTOP / f"结构智能设计_备份_{datetime.now():%Y%m%d_%H%M%S}.docx"
OUT = SRC  # 原地追加；失败时可从 BACKUP 恢复


def _style_para(p, east_asia="宋体", size=12):
    for run in p.runs:
        run.font.name = "Times New Roman"
        run.font.size = Pt(size)
        run._element.rPr.rFonts.set(qn("w:eastAsia"), east_asia)


def _add_heading(doc: Document, text: str, level: int) -> None:
    h = doc.add_heading(text, level=level)
    for run in h.runs:
        run.font.name = "Times New Roman"
        run._element.rPr.rFonts.set(qn("w:eastAsia"), "黑体")
        if level == 1:
            run.font.color.rgb = RGBColor(0x94, 0x07, 0x0A)


def _add_body(doc: Document, text: str) -> None:
    p = doc.add_paragraph(text)
    p.paragraph_format.first_line_indent = Pt(24)
    p.paragraph_format.line_spacing = 1.5
    _style_para(p)


def _add_figure_placeholder(doc: Document, caption: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(f"【此处插入插图】\n{caption}")
    run.font.name = "Times New Roman"
    run.font.size = Pt(10.5)
    run.font.color.rgb = RGBColor(0x88, 0x88, 0x88)
    r = run._element.get_or_add_rPr()
    r.rFonts.set(qn("w:eastAsia"), "宋体")
    doc.add_paragraph()


def append_chapter5(doc: Document) -> None:
    doc.add_page_break()

    _add_heading(doc, "5 晶体材料智能问答与移动端集成", 1)

    _add_body(
        doc,
        "前文针对人工构筑的超材料体系，建立了基于图神经网络的结构—性能映射与逆向设计框架，"
        "实现了相对密度与应力—应变响应的高精度预测与目标驱动生成。然而，晶体材料设计所涉及的"
        "对象尺度、数据形态与应用场景与超材料存在显著差异：晶体结构通常以 CIF 文件与 Materials "
        "Project（MP）数据库条目表征，性质空间涵盖带隙、形成能、热力学稳定性及吉布斯自由能等"
        "多物理量；实验人员更希望在实验室现场以自然语言快速查询结构信息，而非局限于桌面端的"
        "命令行脚本。因此，有必要将结构智能设计从超材料 GNN 范式拓展至多模态大语言模型驱动的"
        "晶体材料问答，并通过移动端工程化手段降低使用门槛。本节介绍课题组微信小程序「智语小悠」"
        "中 MatterChat 材料智能问答、SCIGEN 约束扩散结构生成与 Claude 通用对话的集成实现，"
        "形成「结构生成—性质解读—跨场景记忆」的完整工作流。",
    )

    # ── 5.1 ──
    _add_heading(doc, "5.1 研究背景与系统架构", 2)
    _add_body(
        doc,
        "MatterChat 是发表于 Nature Machine Intelligence（2026）的结构感知多模态大语言模型，"
        "采用 BLIP-2「冻结编码器—可训练桥接—冻结大语言模型」范式，将晶体结构与自然语言问题"
        "映射为带隙、形成能、稳定性等 12 类性质回答。然而，官方发布以 Python 推理脚本为主，"
        "难以直接服务于移动端实验人员。微信小程序是国内应用最广泛的轻应用载体，但 wx.request "
        "存在约 60 秒的单次 HTTP 超时，GPU 推理常需数分钟，且生产环境要求 HTTPS 域名白名单"
        "与算力服务端部署，因此材料大模型的移动端落地不能简单等同于 API 封装。",
    )
    _add_body(
        doc,
        "针对上述约束，本文设计并实现了四层集成架构：微信小程序客户端负责交互与轮询；Flask "
        "网关承担微信登录鉴权、HTTPS 终止、Claude 对话调度及 MatterChat/SCIGEN 反向代理，"
        "并以 SQLite 持久化异步任务与跨页签材料记忆；MatterChat FastAPI（端口 8000，GPU）"
        "提供结构编码、多模态问答、RAG 检索与 SISSO 吉布斯自由能计算；SCIGEN FastAPI（端口 "
        "8001，GPU）提供 Kagome、蜂窝、三角、方形等几何约束下的约束扩散结构生成及可选 GNN "
        "稳定性筛选。小程序不直接访问 GPU 服务，所有算力密集型操作均在服务端完成，符合移动"
        "端科学计算的「轻客户端、重服务端」通用模式。",
    )
    _add_figure_placeholder(
        doc,
        "图5-20  晶体材料智能问答移动端集成系统架构。（a）四层部署架构；（b）三页签功能划分。",
    )

    # ── 5.2 ──
    _add_heading(doc, "5.2 MatterChat 结构感知多模态问答", 2)
    _add_body(
        doc,
        "MatterChat 推理栈由 CHGNet 结构编码器、Q-Former 桥接层、线性投影层与 Mistral-7B-Instruct "
        "语言模型四部分组成。CHGNet 在 MPtrj 轨迹数据上预训练，以原子图—键图双层图神经网络输出 "
        "64 维原子特征；Q-Former 以 32 个可学习 query token 经 Cross-Attention 将变长原子序列"
        "压缩为固定长度结构软提示；投影层将其对齐至 Mistral 4096 维隐空间；冻结的 Mistral-7B "
        "以 beam search 自回归生成英文性质回答。推理时，pymatgen Structure 经 CHGNet 编码后送入 "
        "Q-Former，结构软提示与问题 token embedding 拼接后输入 Mistral。Cross-Attention 形成 "
        "[32, N_atoms] 注意力权重，在固定上下文长度内实现对任意规模晶体的可学习池化，优于全序列"
        "拼接或全局 mean-pool。官方在约 14.3 万 MP 晶体结构上微调桥接层，本项目加载官方 "
        "checkpoint（model_weights.ckpt），中文问题经 property_specs 模块映射为英文性质模板"
        "后进入上述流水线。",
    )
    _add_body(
        doc,
        "CHGNet 嵌入在本系统中沿两条路径复用：问答路径保留完整 [N_atoms, 64] 序列供 Q-Former "
        "结构感知生成；RAG 路径对 atom embedding 作 mean-pool 与 L2 归一化，在 128,609 条 MP "
        "结构索引上做余弦相似度检索。同一会话缓存 cached_material_embed，避免多轮提问重复编码。"
        "Materials Project 集成模块封装 mp-api，支持 mp-id 或化学式检索并按 stability 与 energy "
        "above hull 排序下载 CIF 及 formation_energy_per_atom；API 密钥仅存于服务端，客户端经 "
        "HTTPS 网关间接访问。",
    )

    # ── 5.3 ──
    _add_heading(doc, "5.3 检索增强与吉布斯自由能混合计算", 2)
    _add_body(
        doc,
        "生成式大模型对标量性质（带隙、形成能等）存在数值幻觉风险。为提升回答可靠性，系统引入"
        "检索增强生成（RAG）模块，对齐 MatterChat 论文 Fig.5 方法：对 128,609 条 MP 训练结构的 "
        "CHGNet 嵌入建立索引，查询时取余弦相似度 top-2 邻居，对数值性质将模型预测与邻居 DFT "
        "标签算术平均，对布尔性质采用三票多数投票，回答附带相似度字段供用户审计。",
    )
    _add_body(
        doc,
        "针对吉布斯自由能查询，系统进一步采用 Bartel 等人提出的 SISSO 温度依赖描述符，执行"
        "「形成焓估算 → SISSO 温度修正 → 完整 ΔGf(T) 组装」混合物理—数据驱动管线。形成焓 "
        "ΔHf 优先由 MatterChat 推理（可选 RAG），失败时回退至 session 缓存或 MP API；再代入 "
        "闭式公式 Gδ(T) 计算温度修正项，并结合 pymatgen FactSage 元素化学势表组装 ΔGf(T)。"
        "单质材料按热力学定义返回 ΔGf ≡ 0。该方法典型误差约 50 meV/atom，将数据驱动推理与"
        "物理符号回归相结合，在保持可解释性的同时拓展了 MatterChat 的热力学问答能力。",
    )

    # ── 5.4 ──
    _add_heading(doc, "5.4 约束扩散结构生成与闭环集成", 2)
    _add_body(
        doc,
        "除性质解读外，结构智能设计亦需正向生成能力。系统集成 SCIGEN 约束扩散模型，支持在 "
        "Kagome、蜂窝、三角、方形等几何 motif 约束下，由用户指定元素与生成数量（1–20）异步"
        "生成候选晶体结构，可选 GNN 对生成结果做稳定性与热力学 screening。生成结构的 CIF 可"
        "一键导入 MatterChat 材料问答会话，自动切换至材料页签，形成「SCIGEN 生成 → GNN 筛选 "
        "→ MatterChat 解读」闭环。该设计与第 4 章超材料逆向设计形成呼应：前者以 GNN 在图空间"
        "内搜索满足目标力学响应的超材料拓扑，后者以扩散模型在晶体空间内生成满足几何约束的结构，"
        "再经多模态大模型完成性质解释，共同构成覆盖「预测—生成—解读」的结构智能设计方法体系。",
    )

    # ── 5.5 ──
    _add_heading(doc, "5.5 微信小程序工程化实现", 2)
    _add_body(
        doc,
        "微信小程序「智语小悠」采用三页签模式：通用页签调用 Claude API 提供多轮对话、附件理解"
        "与联网搜索；材料页签经 Flask 代理 MatterChat，支持 MP 加载、RAG 开关、中文关键词映射"
        "与异步轮询进度；结构页签对接 SCIGEN 生成与筛选。材料加载与问答事件写入 material_memory.db，"
        "注入 Claude system prompt，实现跨页签材料上下文记忆。",
    )
    _add_body(
        doc,
        "针对微信约 60 秒请求超时与 GPU 推理数分钟耗时的矛盾，系统采用 FastAPI 异步 job 与 "
        "Flask–SQLite 任务队列的双层架构，客户端以 3 秒间隔轮询，支持 10–30 分钟等待；GPU "
        "推理由互斥锁串行化，防止并发 OOM。性质问答缓存以晶体几何指纹（merge_sites 后晶格与"
        "位点的 SHA256 哈希）结合性质 prompt 与 RAG 开关构成缓存键，相同结构与相同问题的重复"
        "请求秒级返回，跳过 GPU 推理。上述工程措施使 MatterChat 在真实微信网络约束下实现了"
        "分钟级材料问答的稳定可用，系统已在本地 RTX 5080 环境完成端到端验证，生产域名 "
        "eips-lab.com 的 GPU 常驻部署正在进行中。",
    )
    _add_figure_placeholder(
        doc,
        "图5-21  微信小程序材料问答交互流程。（a）MP 结构加载与候选选择；（b）异步轮询与结果展示。",
    )

    # ── 5.6 ──
    _add_heading(doc, "5.6 小结", 2)
    _add_body(
        doc,
        "本节将结构智能设计从超材料 GNN 预测与逆向生成拓展至晶体材料多模态问答与移动端集成。"
        "基于 MatterChat（CHGNet–Q-Former–Mistral-7B）的结构感知推理，结合 12.8 万 MP 结构 RAG "
        "数值融合与 SISSO 吉布斯自由能混合计算，显著提升了标量性质问答的可靠性；SCIGEN 约束"
        "扩散生成与 MatterChat 解读的闭环集成，实现了「生成—筛选—解释」一体化工作流；Flask "
        "网关、双层异步任务与性质指纹缓存等工程化设计，解决了材料大模型在微信生态中的超时与"
        "部署难题。与第 4 章相比，本章方法面向晶体材料数据库与自然语言交互场景，侧重多模态"
        "大语言模型与物理描述符的混合推理及移动端落地，二者在「结构—性能映射」这一核心命题上"
        "相互补充，共同丰富了结构智能设计的方法论体系与应用边界。后续可在 RAG 检索精度对齐"
        "（cos_sim2）、Gibbs 训练标签入库及生产环境 GPU 常驻守护等方面继续完善。",
    )


def main() -> None:
    if not SRC.exists():
        print(f"未找到源文件: {SRC}", file=sys.stderr)
        sys.exit(1)

    shutil.copy2(SRC, BACKUP)
    print(f"已备份: {BACKUP}")

    doc = Document(str(SRC))
    append_chapter5(doc)
    try:
        doc.save(str(OUT))
        print(f"已追加第5章: {OUT}")
    except PermissionError:
        alt = DESKTOP / "结构智能设计_续写第5章.docx"
        doc.save(str(alt))
        print(f"原文件被占用，已保存至: {alt}")
        print("请关闭 Word 后重新运行脚本覆盖原文件，或手动合并。")


if __name__ == "__main__":
    main()
