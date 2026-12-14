"""生成项目进展报告 Word 文档（论文式叙述体，少用表格与列举）。"""
from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Pt, RGBColor

OUT = Path(__file__).resolve().parent.parent / "docs" / "项目进展报告.docx"

ACCENT = RGBColor(0x94, 0x07, 0x0A)


def _set_doc_font(doc: Document) -> None:
    style = doc.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(11)
    style._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    for level in range(1, 4):
        hs = doc.styles[f"Heading {level}"]
        hs.font.name = "Times New Roman"
        hs._element.rPr.rFonts.set(qn("w:eastAsia"), "黑体")
        hs.font.color.rgb = ACCENT if level == 1 else RGBColor(0x22, 0x22, 0x22)


def _p(doc: Document, text: str) -> None:
    doc.add_paragraph(text)


def build() -> Path:
    doc = Document()
    _set_doc_font(doc)

    t = doc.add_paragraph()
    t.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = t.add_run("MatterChat 微信小程序集成项目\n进展报告")
    run.bold = True
    run.font.size = Pt(22)
    run.font.color.rgb = ACCENT

    sub = doc.add_paragraph()
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r2 = sub.add_run("智语小悠 · 材料智能问答与结构生成集成\n报告日期：2026 年 3 月")
    r2.font.size = Pt(12)

    doc.add_page_break()

    # ── 摘要 ──
    doc.add_heading("摘要", level=1)
    _p(
        doc,
        "本报告系统梳理 MatterChat 微信小程序集成项目的建设进展。项目将 MatterChat 结构感知多模态"
        "大模型、SCIGEN 约束扩散结构生成与 Claude 通用对话集成于课题组小程序「智语小悠」，面向实验"
        "现场与教学场景提供移动端材料智能服务。截至报告撰写时，MatterChat GPU 推理 API、基于 12.8 万"
        "Materials Project 结构的 RAG 增强、SISSO 吉布斯自由能混合计算管线、性质指纹缓存与双层异步"
        "任务机制均已实现并在 RTX 5080 环境验证；生产版三页签小程序与 Flask HTTPS 网关已完成联调。"
        "生产域名 eips-lab.com 的 GPU 常驻部署与 Gibbs 训练标签入库尚待收尾。下文从项目背景、"
        "系统架构、模型原理、工程实现、阶段成果与后续计划等方面展开论述。",
    )
    _p(doc, "关键词：MatterChat；微信小程序；检索增强生成；SISSO；SCIGEN；异步推理")

    # ── 一、项目概述 ──
    doc.add_heading("一、项目概述", level=1)
    doc.add_heading("1.1 建设背景与目标", level=2)
    _p(
        doc,
        "材料科学人工智能模型（如 MatterChat）通常以命令行脚本或服务器端推理形式存在，实验人员在"
        "实验室现场或移动场景下难以直接调用。微信小程序是国内应用最广泛的轻应用平台之一，但其约 60 秒"
        "的网络超时、HTTPS 域名白名单以及客户端无 GPU 算力等约束，使材料大模型的移动端落地不能简单"
        "等同于 API 封装。",
    )
    _p(
        doc,
        "本项目旨在将 MatterChat（结构感知多模态材料大模型）、SCIGEN（约束扩散晶体结构生成）与 Claude "
        "通用对话集成到课题组微信小程序，使实验人员可在手机端加载 Materials Project 或本地 CIF 结构、"
        "以中文或英文提问材料性质、生成满足几何约束的晶体结构并获得可解释回答。具体而言，系统需满足"
        "四项核心要求：支持 MP 结构拉取与 CIF 上传后的多轮性质问答；在分钟级 GPU 推理条件下仍能"
        "通过微信客户端的网络约束稳定运行；针对带隙、形成能、吉布斯自由能等标量性质，通过 RAG 与 SISSO "
        "等物理–数据混合手段抑制大模型数值幻觉；将 SCIGEN 生成结构一键导入 MatterChat 会话，形成"
        "「生成—筛选—解读」闭环。",
    )

    doc.add_heading("1.2 当前阶段结论", level=2)
    _p(
        doc,
        "项目核心功能模块已基本完成。MatterChat 以 FastAPI 形式部署于本地 8000 端口，在 RTX 5080 上"
        "完成端到端验证；RAG 索引覆盖 128,609 条 MP 训练结构，嵌入向量持久化于 .rag_emb.npz；"
        "吉布斯自由能采用「MatterChat 形成能推理 → SISSO 闭式公式」两步管线；性质问答缓存与 FastAPI/"
        "Flask 双层异步任务机制解决了微信超时问题；生产版三页签小程序（通用对话、材料问答、结构生成）"
        "与 Flask 网关已完成 MatterChat、SCIGEN、Claude 的代理联调。",
    )
    _p(
        doc,
        "尚待完善的工作主要集中在生产部署与数据扩展两个方向。eips-lab.com 生产架构文档已就绪，"
        "但 GPU 服务器常驻推理进程与 RAG 索引文件同步仍待运维落地；训练 pkl 尚未纳入 gibbs_free_energy "
        "字段，RAG 暂无法融合 Gibbs 标签，MatterChat 针对 Gibbs 的桥接层微调脚手架亦未启动实验。",
    )

    # ── 二、系统架构 ──
    doc.add_heading("二、系统架构与模块划分", level=1)
    _p(
        doc,
        "系统采用「轻客户端、重服务端」的四层架构。最上层为微信小程序客户端，包含生产版 "
        "research_team_wesite/miniprogram（三页签完整功能）与演示版 Matterchat/miniprogram（直连 "
        "FastAPI 的材料问答 demo）。客户端经 HTTPS 或局域网 HTTP 与 Flask 网关通信；网关负责微信"
        "登录鉴权、Claude 对话调度、MatterChat 与 SCIGEN 的反向代理，并以 SQLite 持久化异步任务"
        "状态与跨页签材料记忆。网关之下为两个独立的 GPU 推理服务：MatterChat FastAPI（端口 8000，"
        "conda 环境 matterchat_5080）承担结构编码、多模态问答、RAG 检索与 SISSO 计算；SCIGEN "
        "FastAPI（端口 8001，conda 环境 SCIGEN）承担约束扩散结构生成与可选 GNN 稳定性筛选。"
        "小程序不直接访问 GPU 服务，所有算力密集型操作均在服务端完成。",
    )
    _p(
        doc,
        "代码组织与上述架构相对应。MatterChat_code/api/ 实现 FastAPI 服务，涵盖会话管理、同步/异步"
        "问答、RAG 存储、性质缓存与任务队列；gibbs_sisso.py 封装 SISSO 吉布斯自由能计算与形成能"
        "解析；property_specs.py 统一管理 12 类材料性质的 prompt 注册与中文映射；chat_agent.py 提供 "
        "CLI 对话与模型加载封装；scripts/ 目录包含 MP 结构拉取、批量分析、PPT 与报告生成等工具脚本；"
        "training_code/ 备有性质 QA 微调脚手架。miniprogram/ 为 MatterChat 专用简化 demo；"
        "research_team_wesite/ 为生产 Flask 网关与完整小程序；docs/ 存放论文稿与本进展报告。",
    )

    doc.add_page_break()

    # ── 三、模型详细介绍 ──
    doc.add_heading("三、项目所用模型详细介绍", level=1)
    _p(
        doc,
        "本项目涉及结构编码图神经网络、多模态桥接 Transformer、大语言模型、约束扩散生成模型、"
        "通用对话 API 以及物理符号回归描述符等多类方法。以下按材料问答主数据流顺序，以论文式表述"
        "逐一说明各模型的原理、参数状态及在本系统中的角色。",
    )

    doc.add_heading("3.1 MatterChat 结构感知多模态大模型", level=2)
    _p(
        doc,
        "MatterChat 发表于 Nature Machine Intelligence（2026，DOI: 10.1038/s42256-026-01214-y），"
        "是本项目材料问答的核心引擎。模型采用 BLIP-2「冻结编码器 + 冻结大语言模型 + 可训练桥接层」"
        "范式，将晶体结构（CIF）与自然语言问题映射为材料性质回答。其模型栈由四部分构成：结构编码器 "
        "CHGNet（MPtrj-efsm 预训练权重，参数量约 40 万，推理时冻结）将 CIF 解析为原子级 64 维特征"
        "序列；桥接层 Q-Former（BERT 架构叠加 Cross-Attention，参数量约 1 亿，已加载官方微调 "
        "checkpoint）以 32 个可学习 query token 阅读变长原子序列并压缩为固定长度结构摘要；线性投影层"
        "（768→4096 维，已微调）将 Q-Former 输出对齐至 Mistral 隐空间；语言模型 Mistral-7B-Instruct "
        "v0.3（70 亿参数，完全冻结）接收结构软提示与用户问题 token 的 embedding 拼接，以 beam search"
        "（num_beams=5）自回归生成英文回答。",
    )
    _p(
        doc,
        "推理数据流如下。服务接收 pymatgen Structure 对象与英文 prompt（中文问题经 property_specs "
        "映射为英文性质模板），CHGNet 执行 predict_structure_embedding 得到 [1, N_atoms, 64] 的材料嵌入；"
        "Q-Former 中 32 个 query token 通过 Cross-Attention 对全部原子 embedding 加权聚合；投影层将 "
        "768 维 Q-Former 输出映射至 4096 维 Mistral 隐空间；最终将 32 个结构软提示与用户问题 token "
        "embedding 拼接后送入 Mistral 生成，输出带隙、形成能、稳定性等 12 类任务的自然语言答案。"
        "官方在约 14.3 万 MP 晶体结构上微调桥接三件套（query_tokens、Q-Former、llm_proj），本项目使用 "
        "model_weight/model_weights.ckpt（PyTorch Lightning 格式），配置文件为 "
        "config/inference_MatterChat.yaml，设定 num_query_token=32、device=cuda:0。",
    )
    _p(
        doc,
        "Cross-Attention 机制是 MatterChat 处理变长晶体结构的关键。Q 向量来自 32 个可学习 query "
        "token，K/V 来自 CHGNet 原子 embedding，注意力矩阵维度为 [32, N_atoms]。相较将全部原子特征"
        "拼接送入 LLM 或简单全局 mean-pool，32 query + Cross-Attention 实现了固定长度、可学习注意力"
        "池化，对任意原子数的晶体均可处理。",
    )

    doc.add_heading("3.2 CHGNet 晶体图神经网络", level=2)
    _p(
        doc,
        "CHGNet（Crystal Hamiltonian Graph Neural Network，Nat. Mach. Intell. 2023）是 MatterChat 的"
        "结构编码器，在 MPtrj 轨迹数据集上预训练，原为通用机器学习势函数；本项目仅调用其 embedding "
        "头。网络以原子图与键图双层结构建模晶体：原子图在 5 Å 截断半径内连边编码两体相互作用，"
        "键图以化学键为节点编码三体与键角信息，消息传递由 AtomConv、BondConv 与 AngleUpdate 组成并"
        "堆叠 4 轮，输出 64 维原子特征向量。",
    )
    _p(
        doc,
        "在本项目中，CHGNet 嵌入沿两条路径复用。问答路径保留完整 [N_atoms, 64] 序列送入 Q-Former，"
        "支撑结构感知的文本生成；RAG 路径对 atom embedding 做 mean-pool 并 L2 归一化，得到 64 维"
        "结构向量用于 128,609 条 MP 结构的余弦相似度检索。同一会话缓存 cached_material_embed，"
        "后续提问跳过重复 CHGNet 前向。",
    )

    doc.add_heading("3.3 Q-Former 桥接模型", level=2)
    _p(
        doc,
        "Q-Former 借鉴 Salesforce BLIP-2（ICML 2023），解决变长原子序列与固定长度 LLM 输入之间的"
        "模态鸿沟。模型含 Self-Attention 与 Cross-Attention 两类机制：前者使 32 个 query token "
        "相互协调；后者以 query 为 Q（768 维）、CHGNet 输出为 K/V，形成 [32, N_atoms] 注意力矩阵。"
        "采用 12 头多头注意力，BERT 层中每隔 2 层插入一次 Cross-Attention，约共 3 次跨模态阅读。"
        "该设计在固定 32 槽位的前提下保留了对重要原子的选择性关注，是 MatterChat 处理任意尺度"
        "晶体的核心桥梁。",
    )

    doc.add_heading("3.4 Mistral-7B-Instruct 语言生成器", level=2)
    _p(
        doc,
        "Mistral-7B-Instruct v0.3 是 70 亿参数指令微调大语言模型，隐空间维度 4096，本项目完全冻结。"
        "其输入为 Q-Former 输出的 32 个结构软提示与用户问题 token embedding 的拼接序列。7B 规模"
        "可在单卡 RTX 5080 上与 CHGNet 共存推理，显存占用约数 GB 级（预加载后常驻）。",
    )

    doc.add_heading("3.5 RAG 检索增强", level=2)
    _p(
        doc,
        "RAG 在本项目中并非独立训练的神经网络，而是基于 CHGNet 结构嵌入的检索–融合后处理模块，"
        "对齐 MatterChat 论文 Fig.5 方法。索引库为官方训练 pkl，共 128,609 条 MP 结构；每条结构的"
        "向量由 CHGNet atom embedding 经 mean-pool 与 L2 归一化得到 64 维表示，持久化于 "
        ".rag_emb.npz（约 32 MB）。查询时以余弦相似度检索 top-2 邻居；对数值性质取模型预测与两邻居 "
        "DFT 标签的算术平均，对布尔性质采用三票多数投票。RAG 由 MATTERCHAT_RAG_ENABLED=1 控制，"
        "回答附带 sim=0.xx 相似度字段供审计，以 MP DFT 标签约束模型数值输出。",
    )

    doc.add_heading("3.6 SISSO 吉布斯自由能描述符", level=2)
    _p(
        doc,
        "SISSO 由 Bartel 等人提出（Nat. Commun. 2018），从 DFT 数据经符号回归发现温度修正项 Gδ(T) "
        "的闭式公式。本项目在用户询问吉布斯自由能时，执行「形成焓估算 → SISSO 温度修正 → 完整 "
        "ΔGf(T) 组装」的混合物理–数据驱动管线。形成焓 ΔHf 优先由 MatterChat 推理（可选 RAG），"
        "失败时回退至 session 缓存或 MP API。",
    )
    _p(
        doc,
        "Gδ(T) 闭式公式为：Gδ = [−2.48×10⁻⁴·lnV − 8.94×10⁻⁵·m/V]·T + 0.181·lnT − 0.882（eV/atom），"
        "其中 V 为每原子体积，m 为约化质量，T 默认 300 K。完整吉布斯形成自由能为 "
        "ΔGf(T) = N_atom·[ΔHf + Gδ(T)] − Σ αi·Gi(T)，Gi(T) 取自 pymatgen FactSage 元素化学势表。"
        "单质材料按热力学定义 ΔGf ≡ 0。典型误差约 50 meV/atom。",
    )

    doc.add_heading("3.7 SCIGEN 约束扩散结构生成", level=2)
    _p(
        doc,
        "SCIGEN 在小程序「结构」页签提供约束扩散晶体结构生成能力，支持 Kagome、蜂窝、三角、方形等"
        "几何约束类型。用户指定元素与生成数量后，扩散模型在 GPU 上异步生成候选结构，可选 GNN 做"
        "稳定性 screening。生成 CIF 可一键导入 MatterChat 材料问答 session，完成「生成—筛选—解读」"
        "闭环。SCIGEN 部署于独立 conda 环境，uvicorn 监听 8001 端口。",
    )

    doc.add_heading("3.8 Claude 通用对话模型", level=2)
    _p(
        doc,
        "小程序「通用」页签调用 Anthropic Claude API，提供多轮对话、附件理解与联网搜索，与 MatterChat "
        "材料专用模型形成互补。材料页签的加载与问答事件写入 material_memory.db，注入 Claude system "
        "prompt，实现跨页签材料上下文记忆。",
    )

    doc.add_heading("3.9 模型协作关系", level=2)
    _p(
        doc,
        "三页签在模型层面分工明确且相互衔接。通用页签以 Claude 处理开放性文本与搜索任务；材料页签"
        "沿「CIF → CHGNet → Q-Former → Mistral-7B → 回答」主路径执行结构感知问答，数值性质可选经 "
        "RAG 融合 MP 标签，自由能问题则分流至 MatterChat 形成能推理与 SISSO 公式计算；结构页签由 "
        "SCIGEN 扩散生成并经 GNN 筛选后，将 CIF 导入材料页签继续解读。",
    )

    doc.add_page_break()

    # ── 四、工程实现 ──
    doc.add_heading("四、工程实现要点", level=1)

    doc.add_heading("4.1 性质问答注册与中文映射", level=2)
    _p(
        doc,
        "property_specs.py 以注册表模式统一管理 12 类材料性质，每类定义英文 prompt 模板、中文触发"
        "关键词、pkl 字段名、物理单位及 RAG 融合类型。zh_to_en_prompt() 将中文问题映射为英文性质"
        "模板；format_property_answer() 统一格式化数值回答，提升移动端可读性。",
    )

    doc.add_heading("4.2 性质指纹缓存", level=2)
    _p(
        doc,
        "property_cache.py 基于晶体几何指纹实现问答结果缓存。指纹算法对结构 merge_sites 后取晶格与"
        "位点信息的 SHA256 哈希；缓存键含结构指纹、英文 prompt 与 RAG 开关状态。相同 CIF 与相同"
        "问题的重复提问可在秒级返回，显著降低 GPU 负载。",
    )

    doc.add_heading("4.3 异步任务与超时工程", level=2)
    _p(
        doc,
        "微信约 60 秒的单次请求限制与 MatterChat 30 秒至 8 分钟的 GPU 推理耗时存在根本矛盾。"
        "系统采用双层异步架构：FastAPI 层提供 /api/chat/async 与 job 轮询/取消接口；Flask 层以 "
        "SQLite 持久化任务状态，客户端以 3 秒间隔轮询，支持 10–30 分钟等待。GPU 推理由 infer_lock "
        "串行化，避免并发 CUDA OOM。",
    )

    doc.add_heading("4.4 Materials Project 集成", level=2)
    _p(
        doc,
        "fetch_mp_structure.py 封装 mp-api 调用，支持 mp-id 或化学式搜索，按 stability 与 energy "
        "above hull 排序候选，下载 CIF 并返回 formation_energy_per_atom。MP_API_KEY 配置于服务端，"
        "不下发客户端。",
    )

    doc.add_heading("4.5 微信小程序与 Flask 网关", level=2)
    _p(
        doc,
        "生产版小程序经微信登录获取 Bearer token 后访问 Flask 网关，集成 Claude 对话、MatterChat "
        "材料问答与 SCIGEN 结构生成三页签，并维护跨页签材料记忆。演示版为单页材料问答，直连 "
        "FastAPI 8000 端口，含网络重试机制。Flask 模块分布于 research_team_wesite/wechat_claude/，"
        "openid 与 MatterChat session_id 映射，TTL 24 小时。",
    )

    doc.add_heading("4.6 部署与运维", level=2)
    _p(
        doc,
        "本地开发在 conda 环境 matterchat_5080 中启动 MatterChat（MATTERCHAT_PRELOAD=1，uvicorn "
        "8000 端口），另开终端启动 Flask（5000 端口）。生产栈经 Nginx 443 终止 HTTPS，转发至 Flask "
        "5003，再代理至本机 MatterChat 8000 与 SCIGEN 8001。开发验证硬件为 RTX 5080。",
    )

    doc.add_heading("4.7 训练与扩展脚手架", level=2)
    _p(
        doc,
        "项目已备但未全面启用的扩展能力包括 property_qa 数据集与桥接层微调脚本、pkl 标签合并工具、"
        "批量 CIF 分析脚本。Gibbs CSV 批量导出脚本尚未实现，制约 RAG 对 Gibbs 标签的融合能力。",
    )

    # ── 五、阶段成果 ──
    doc.add_heading("五、阶段成果", level=1)
    _p(
        doc,
        "项目按七个阶段递进完成：MatterChat 本地 CLI 对话；FastAPI 服务与 MP/CIF 集成；128,609 条 "
        "RAG 索引构建；性质指纹缓存与异步 job 机制；Flask 三页签生产小程序与 SCIGEN 闭环；SISSO "
        "Gibbs 管线与 pymatgen 多版本兼容；项目 PPT、论文稿与架构流程图。上述里程碑表明，从模型"
        "推理到移动端工程化的完整链路已打通。",
    )

    # ── 六、已知问题与后续计划 ──
    doc.add_heading("六、已知问题与后续计划", level=1)
    _p(
        doc,
        "当前已知风险包括：微信 WiFi 切换时的 ERR_NETWORK_CHANGED 轮询中断（已通过客户端重试缓解）；"
        "服务重启中断进行中推理；开放描述性问题的幻觉风险（RAG/SISSO 目前仅约束标量性质）；RAG "
        "mean-pool 与论文 cos_sim2 方案的检索精度差距；生产 GPU 尚未常驻；训练 pkl 缺少 Gibbs 字段。",
    )
    _p(
        doc,
        "后续工作将沿四条主线推进：完成 eips-lab.com 生产部署收尾并同步 RAG 索引；实现 MP Gibbs "
        "批量导出并合并训练 pkl；评估 cos_sim2 检索优化；建立推理耗时、job 队列与缓存命中率的"
        "监控日志。",
    )

    # ── 七、技术栈 ──
    doc.add_heading("七、技术栈", level=1)
    _p(
        doc,
        "系统技术栈涵盖前端微信小程序、网关层 Flask/SQLite/Nginx/httpx、推理 API 层 FastAPI/uvicorn、"
        "深度学习框架 PyTorch/PyTorch Lightning/Transformers、材料机器学习组件 CHGNet 与 MatterChat "
        "桥接 checkpoint、大语言模型 Mistral-7B-Instruct 与 Claude API、材料数据处理 pymatgen/mp-api、"
        "热力学计算 SISSO 与 FactSage 表、结构生成 SCIGEN 约束扩散，以及 conda 环境 matterchat_5080 "
        "与 SCIGEN 下的 CUDA 加速。",
    )

    doc.add_paragraph()
    p = doc.add_paragraph("—— 报告完 ——")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER

    doc.save(str(OUT))
    return OUT


if __name__ == "__main__":
    path = build()
    print(f"已生成: {path}")
