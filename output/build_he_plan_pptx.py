#!/usr/bin/env python3
"""HE plan deck with detailed dataset + model sections (2026-12-03)."""

from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Emu, Inches, Pt

OUT = r"F:\cursor_project\cursor_project\Matterchat\output\final_presentation_cn.pptx"
FIG = Path(r"F:\cursor_project\cursor_project\Matterchat\output\figures")

W, H = 13.333, 7.5
INK = "1B2421"
MUTED = "5C6762"
RED = "8E3B32"
PAPER = "F6F3EE"
WHITE = "FFFcf8"
TEAL = "1E4D52"
TOTAL = 22


def rgb(value: str) -> RGBColor:
    return RGBColor.from_string(value)


def set_run(run, size, color, bold=False, latin="Calibri", east="Microsoft YaHei"):
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = rgb(color)
    run.font.name = latin
    rpr = run._r.get_or_add_rPr()
    rfonts = rpr.find(qn("a:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("a:rFonts")
        rpr.append(rfonts)
    rfonts.set(qn("a:latin"), latin)
    rfonts.set(qn("a:ea"), east)
    rfonts.set(qn("a:cs"), latin)


def add_rect(slide, x, y, w, h, fill):
    shape = slide.shapes.add_shape(1, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.fill.solid()
    shape.fill.fore_color.rgb = rgb(fill)
    shape.line.fill.background()
    return shape


def add_text(
    slide,
    text,
    x,
    y,
    w,
    h,
    size=18,
    color=INK,
    bold=False,
    align=PP_ALIGN.LEFT,
    anchor=MSO_ANCHOR.TOP,
):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = box.text_frame
    frame.word_wrap = True
    frame.auto_size = None
    for m in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(frame, m, Emu(0))
    frame._txBody.bodyPr.set(
        "anchor",
        {MSO_ANCHOR.TOP: "t", MSO_ANCHOR.MIDDLE: "ctr", MSO_ANCHOR.BOTTOM: "b"}[anchor],
    )
    for index, line in enumerate(text.split("\n")):
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        paragraph.alignment = align
        paragraph.space_before = Pt(0)
        paragraph.space_after = Pt(0)
        run = paragraph.add_run()
        run.text = line
        set_run(run, size, color, bold)
    return box


def add_pic(slide, name, x, y, w):
    path = FIG / name
    if path.exists():
        return slide.shapes.add_picture(str(path), Inches(x), Inches(y), width=Inches(w))
    add_text(slide, f"[缺图 {name}]", x, y, w, 0.4, 12, RED)
    return None


def notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text


def background(slide):
    add_rect(slide, 0, 0, W, H, PAPER)


def footer(slide, page):
    add_text(slide, "高熵陶瓷文献概念链接预测  ·  项目计划", 0.55, 7.12, 8.5, 0.28, 11, MUTED)
    add_text(slide, f"{page} / {TOTAL}", 11.4, 7.12, 1.4, 0.28, 11, MUTED, align=PP_ALIGN.RIGHT)


def put_table(slide, rows, x, y, w, h, widths, size=13):
    shape = slide.shapes.add_table(
        len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(h)
    )
    table = shape.table
    for index, width in enumerate(widths):
        table.columns[index].width = Inches(width)
    for r, row in enumerate(rows):
        for c, value in enumerate(row):
            cell = table.cell(r, c)
            cell.text = str(value)
            cell.margin_left = Inches(0.06)
            cell.margin_right = Inches(0.05)
            cell.margin_top = Inches(0.03)
            cell.margin_bottom = Inches(0.02)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            header = r == 0
            cell.fill.solid()
            cell.fill.fore_color.rgb = rgb(
                TEAL if header else (WHITE if r % 2 else "EFEAE3")
            )
            for paragraph in cell.text_frame.paragraphs:
                paragraph.alignment = PP_ALIGN.LEFT
                for run in paragraph.runs:
                    set_run(run, size, WHITE if header else INK, bold=header)
    return shape


def save_prs(prs):
    for candidate in (
        OUT,
        OUT.replace(".pptx", "_updated.pptx"),
        OUT.replace(".pptx", "_cost.pptx"),
        OUT.replace(".pptx", "_dataset.pptx"),
    ):
        try:
            prs.save(candidate)
            return candidate
        except PermissionError:
            continue
    raise PermissionError("无法写入 pptx，请先关闭已打开的演示文稿")


def build():
    prs = Presentation()
    prs.slide_width = Inches(W)
    prs.slide_height = Inches(H)
    prs.core_properties.title = "高熵陶瓷文献概念链接预测项目计划"
    blank = prs.slide_layouts[6]

    # ---- 1 cover ----
    s = prs.slides.add_slide(blank)
    background(s)
    add_rect(s, 0, 0, 0.18, H, RED)
    add_text(s, "项目计划  ·  2026-12-03", 0.7, 1.2, 10, 0.4, 16, RED, True)
    add_text(s, "高熵陶瓷文献的\n概念链接预测", 0.7, 1.75, 11, 1.9, 42, INK, True)
    add_text(
        s,
        "数据集专节 + 各模型专节 + 成本配图\n主线：官方口径微调 Qwen2.5-3B 全表标注",
        0.7,
        4.0,
        11.5,
        0.9,
        18,
        MUTED,
    )
    add_text(
        s,
        "Marwitz et al., Nat. Mach. Intell., 2026  ·  DOI 10.1038/s42256-026-01206-y",
        0.7,
        5.7,
        11.5,
        0.4,
        15,
        INK,
    )
    notes(s, "汇报顺序：任务 → 数据集 → 模型栈 → 对照结果 → 成本 → 下一步。")

    # ---- 2 task ----
    s = prs.slides.add_slide(blank)
    background(s)
    add_text(s, "任务：三年窗概念链接预测", 0.55, 0.28, 12, 0.45, 26, INK, True)
    add_text(
        s,
        "边 = 同一摘要共现。训练看 2020 前未连、至 2023 出现；测试看 2023 前未连、至 2026 出现。",
        0.55,
        1.0,
        12.2,
        0.7,
        17,
        INK,
    )
    steps = [
        ("检索", "S2 + WoS"),
        ("表", "8995×9"),
        ("概念", "RAKE→3B"),
        ("图", "共现+日期"),
        ("向量", "MatSciBERT"),
        ("分类", "MLP"),
    ]
    for i, (a, b) in enumerate(steps):
        x = 0.55 + i * 2.1
        add_rect(s, x, 2.1, 1.95, 1.55, WHITE)
        add_text(s, a, x + 0.12, 2.25, 1.7, 0.45, 20, INK, True)
        add_text(s, b, x + 0.12, 2.85, 1.7, 0.5, 14, MUTED)
    add_text(s, "输出链接概率。不生成化学式，不做铪酸盐/配方排序。", 0.55, 4.0, 12, 0.4, 16, MUTED)
    add_pic(s, "fig_iterative_labeling.png", 0.55, 4.5, 12.2)
    footer(s, 2)

    # ===================== DATASET SECTION =====================
    # ---- 3 section divider ----
    s = prs.slides.add_slide(blank)
    background(s)
    add_rect(s, 0, 0, 0.18, H, TEAL)
    add_text(s, "第一部分", 0.7, 2.4, 10, 0.4, 16, RED, True)
    add_text(s, "数据集详解", 0.7, 3.0, 10, 0.8, 40, INK, True)
    add_text(
        s,
        "检索 → 对齐 → WoS 并入 → 九年表字段 → 时间分布 → 过滤规则",
        0.7,
        4.1,
        11,
        0.5,
        18,
        MUTED,
    )
    footer(s, 3)

    # ---- 4 retrieval ----
    s = prs.slides.add_slide(blank)
    background(s)
    add_text(s, "数据集 · 检索式与原始命中", 0.55, 0.22, 12, 0.4, 24, INK, True)
    put_table(
        s,
        [
            ("检索式", "原始命中（Semantic Scholar）"),
            ("high-entropy oxide", "8127"),
            ("high entropy ceramics", "1794"),
            ("high-entropy ceramic", "1319"),
            ("high-entropy carbide", "1409"),
            ("entropy-stabilized oxide", "1141"),
            ("high-entropy nitride", "727"),
            ("high-entropy boride", "352"),
            ("high-entropy silicide", "142"),
            ("high-entropy aerogel / high entropy aerogel", "88 / 88"),
        ],
        0.45,
        0.75,
        8.4,
        5.6,
        [5.2, 3.2],
        12,
    )
    add_text(s, "去重后", 9.2, 1.1, 3.5, 0.35, 14, RED, True)
    add_text(s, "约 12101 条", 9.2, 1.5, 3.5, 0.45, 22, INK, True)
    add_text(s, "有摘要", 9.2, 2.3, 3.5, 0.35, 14, RED, True)
    add_text(s, "约 5947 条", 9.2, 2.7, 3.5, 0.45, 22, INK, True)
    add_text(s, "仅气凝胶有摘要", 9.2, 3.5, 3.5, 0.35, 14, RED, True)
    add_text(s, "34 条\n不单独建模型", 9.2, 3.9, 3.5, 0.8, 16, MUTED)
    add_text(s, "接口\nS2 bulk search\n收集日 2026-12-01", 9.2, 5.0, 3.5, 1.2, 14, MUTED)
    footer(s, 4)
    notes(s, "原始命中重叠，不可直接相加。文件在 Matterchat/data/hec_abstracts。")

    # ---- 5 pipeline growth ----
    s = prs.slides.add_slide(blank)
    background(s)
    add_text(s, "数据集 · 从原始记录到训练表", 0.55, 0.22, 12, 0.4, 24, INK, True)
    put_table(
        s,
        [
            ("阶段", "规模", "关键操作"),
            ("S2 有摘要", "≈5947", "十检索式去重"),
            ("OpenAlex 对齐", "匹配约 11265/12101", "写 W 号、concepts、source_id；补摘要 1519"),
            ("质量过滤 → he6868", "6868", "去撤稿 17；摘要 250–3000 字符；去 LaTeX 噪声"),
            ("Web of Science 并入", "+2102", "核心合集 Full Record 四批 xls，按 DOI 合并"),
            ("当前训练表", "8995 × 9 列", "high-entropy.works.csv"),
        ],
        0.4,
        0.8,
        12.5,
        4.6,
        [3.2, 2.8, 6.5],
        13,
    )
    add_text(
        s,
        "WoS 文件：wos_1_1000 / 1001_2000 / 2001_3000 / 3001_3782.xls；备份 bak_before_wos。",
        0.55,
        5.7,
        12.2,
        0.45,
        14,
        MUTED,
    )
    footer(s, 5)

    # ---- 6 schema ----
    s = prs.slides.add_slide(blank)
    background(s)
    add_text(s, "数据集 · 九列字段说明", 0.55, 0.2, 12, 0.4, 24, INK, True)
    put_table(
        s,
        [
            ("列", "来源与含义", "当前覆盖（约）"),
            ("id", "优先 OpenAlex W…；WoS 行为 WOS:…", "W 6791 / WOS 2102 / 其他 102"),
            ("doi", "https://doi.org/…", "8898 非空"),
            ("display_name", "题名", "全表"),
            ("publication_date", "发表日 YYYY-MM-DD", "1959–2026"),
            ("abstract", "S2 / OpenAlex / WoS 摘要", "全表训练用"),
            ("concepts", "OpenAlex (名, 层级, 分数)", "部分 WoS 行可空"),
            ("source_id", "OpenAlex 期刊 S…", "多数有值"),
            ("elements", "化学式分词；去掉 In/At/C/K 等误识别", "7295 非空"),
            ("llama_concepts", "列名沿用论文；现为 RAKE，正替换为 3B", "均 8.8 条；空 65"),
        ],
        0.35,
        0.7,
        12.6,
        5.8,
        [2.6, 5.8, 4.2],
        12,
    )
    footer(s, 6)
    notes(s, "对外必须写清：llama_concepts 列当前算法是 RAKE 或 3B，不是 Llama-2-13B。")

    # ---- 7 years chart ----
    s = prs.slides.add_slide(blank)
    background(s)
    add_text(s, "数据集 · 发表年分布与时间窗", 0.55, 0.2, 12, 0.4, 24, INK, True)
    data = CategoryChartData()
    data.categories = ["≤2020", "2021–2023", "≥2024"]
    data.add_series("篇数", (1820, 2232, 4943))
    chart = s.shapes.add_chart(
        XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.5), Inches(0.85), Inches(7.8), Inches(5.4), data
    ).chart
    chart.has_legend = False
    chart.has_title = False
    plot = chart.plots[0]
    plot.has_data_labels = True
    plot.gap_width = 65
    chart.series[0].format.fill.solid()
    chart.series[0].format.fill.fore_color.rgb = rgb(TEAL)
    add_text(s, "训练窗", 8.7, 1.2, 4, 0.35, 14, RED, True)
    add_text(s, "特征截至 2020\n标签看至 2023", 8.7, 1.6, 4, 0.8, 16, INK)
    add_text(s, "测试窗", 8.7, 2.7, 4, 0.35, 14, RED, True)
    add_text(s, "特征截至 2023\n标签看至 2026", 8.7, 3.1, 4, 0.8, 16, INK)
    add_text(
        s,
        "论文原切分 2016/2019。\n高熵文献偏新，故改为\n同样三年跨度的 2020/2023。",
        8.7,
        4.3,
        4.2,
        1.5,
        14,
        MUTED,
    )
    footer(s, 7)
    notes(s, "1820+2232+4943=8995。一半以上在 2024 年后。")

    # ---- 8 filters ----
    s = prs.slides.add_slide(blank)
    background(s)
    add_text(s, "数据集 · 过滤与构图入选规则", 0.55, 0.2, 12, 0.4, 24, INK, True)
    put_table(
        s,
        [
            ("层", "规则"),
            ("文献入表", "有摘要；长度约 250–3000 字符；去撤稿/副文本；尽量有 DOI"),
            ("RAKE 短语（对照）", "2–4 词；篇内最多 25→全局 DF≥3→篇内最多 12"),
            ("清洗 RAKE（he8995c）", "统一抽取；单复数合并；停用泛词；构图 DF≥5"),
            ("元素节点", "出现≥3；短语内至少 2 个元素符号"),
            ("边", "同摘要概念对 + 发表日；链接预测用时间戳"),
            ("LLM 概念（主线）", "官方口径 3B 抽取；软清洗后再构图 min_occurence=5"),
        ],
        0.45,
        0.75,
        12.4,
        5.5,
        [3.4, 9.0],
        13,
    )
    footer(s, 8)

    # ===================== MODEL SECTION =====================
    s = prs.slides.add_slide(blank)
    background(s)
    add_rect(s, 0, 0, 0.18, H, RED)
    add_text(s, "第二部分", 0.7, 2.4, 10, 0.4, 16, RED, True)
    add_text(s, "各模型详解", 0.7, 3.0, 10, 0.8, 40, INK, True)
    add_text(
        s,
        "概念抽取 · 向量编码 · 链接分类 · 与论文 13B 对照",
        0.7,
        4.1,
        11,
        0.5,
        18,
        MUTED,
    )
    footer(s, 9)

    # ---- 10 stack ----
    s = prs.slides.add_slide(blank)
    background(s)
    add_text(s, "模型栈总览", 0.55, 0.22, 12, 0.4, 26, INK, True)
    put_table(
        s,
        [
            ("模块", "本项目选用", "输入 → 输出", "备注"),
            ("概念抽取（对照）", "RAKE", "摘要 → 短语列表", "he6868 / he8995 / he8995c"),
            ("概念抽取（主线）", "Qwen2.5-3B QLoRA", "摘要 → 官方口径概念", "qlora_out_official"),
            ("论文对照", "Llama-2-13B LoRA", "约 22.1 万篇", "本机不做全量"),
            ("向量编码", "MatSciBERT", "摘要 token 均值 → 概念均值 768d", "修订号 24a4e431…"),
            ("链接分类", "MLP", "概念对 1536d → 概率", "无 20 维拓扑特征"),
        ],
        0.35,
        0.8,
        12.6,
        5.2,
        [3.2, 3.2, 3.6, 2.6],
        12,
    )
    footer(s, 10)

    # ---- 11 concept models ----
    s = prs.slides.add_slide(blank)
    background(s)
    add_text(s, "概念抽取模型对照", 0.55, 0.2, 12, 0.4, 24, INK, True)
    put_table(
        s,
        [
            ("", "RAKE（对照）", "Qwen2.5-3B（主线）", "Llama-2-13B（论文）"),
            ("训练数据", "无监督", "官方 train_xxl 200 条", "人工 100→200 迭代"),
            ("显存", "CPU/可忽略", "QLoRA 4-bit ≈8GB", "8-bit 需 A100 级"),
            ("本项目速度", "分钟级全表", "约 6–8 秒/篇", "折 HE≈6.5 A100·h"),
            ("样本均概念数", "约 8.8（清洗后更少节点）", "试推理约 17", "论文篇均约 16.3"),
            ("角色", "可复现基线", "当前全表标注器", "方法上限参考"),
        ],
        0.3,
        0.75,
        12.7,
        5.0,
        [2.4, 3.4, 3.5, 3.4],
        12,
    )
    add_text(
        s,
        "DeepSeek API 可作草稿对照，不作主结果（易过抽，口径未在 train_xxl 上校准）。",
        0.55,
        6.0,
        12.2,
        0.4,
        14,
        RED,
    )
    footer(s, 11)

    # ---- 12 3B detail ----
    s = prs.slides.add_slide(blank)
    background(s)
    add_text(s, "主线模型：Qwen2.5-3B QLoRA", 0.55, 0.2, 12, 0.4, 24, INK, True)
    put_table(
        s,
        [
            ("项", "设定"),
            ("基座", "Qwen2.5-3B-Instruct（ModelScope 本地权重）"),
            ("教师数据", "materials_concept_extraction/data/train_xxl.csv（200）"),
            ("格式", "<s>{abstract}#KEYWORDS#{['c1',…]}</s>"),
            ("LoRA", "r=16, α=32；目标 q/k/v/o_proj；4-bit NF4"),
            ("训练", "4 epoch，lr=5e-4，batch=1，grad_accum=8"),
            ("适配器路径", "data/llama_he/qlora_out_official/"),
            ("推理输出", "he8995.official_tags.csv（每 25 条落盘，可续跑）"),
            ("下游", "软清洗 → apply_to_works → 构图 he8995llama → MLP"),
        ],
        0.45,
        0.7,
        12.4,
        5.8,
        [3.2, 9.2],
        13,
    )
    footer(s, 12)

    # ---- 13 matscibert ----
    s = prs.slides.add_slide(blank)
    background(s)
    add_text(s, "向量模型：MatSciBERT", 0.55, 0.22, 12, 0.4, 24, INK, True)
    specs = [
        ("权重", "MatSciBERT，修订号 24a4e431…"),
        ("单篇表示", "最后一层 token 均值（不用 pooler）"),
        ("概念表示", "只平均「截止日期前、摘要真含该短语」的论文向量"),
        ("维度", "概念 768；一对概念拼接 1536"),
        ("分 run 目录", "embeddings_he6868 / he8995 / he8995c /（即将）he8995llama"),
        ("年份切片", "分别平均到 2020 / 2023 / 2026，缺席概念用全量回填"),
    ]
    for i, (h, b) in enumerate(specs):
        y = 0.85 + i * 0.9
        add_text(s, h, 0.55, y, 2.4, 0.6, 16, RED, True, anchor=MSO_ANCHOR.MIDDLE)
        add_text(s, b, 3.1, y, 9.6, 0.6, 16, INK, anchor=MSO_ANCHOR.MIDDLE)
    footer(s, 13)

    # ---- 14 mlp ----
    s = prs.slides.add_slide(blank)
    background(s)
    add_text(s, "链接分类模型：MLP", 0.55, 0.2, 12, 0.4, 24, INK, True)
    put_table(
        s,
        [
            ("超参", "取值", "超参", "取值"),
            ("网络", "1536→1024→819→10→1", "损失", "二元交叉熵"),
            ("学习率", "0.001", "调度", "每 40 epoch ×0.95"),
            ("batch", "1000", "正例采样比", "0.3"),
            ("dropout", "0.1", "epoch", "200"),
            ("种子", "42", "设备", "cuda（RTX 5080）"),
            ("未用", "论文 20 维拓扑特征", "脚本", "model/combi/train.py"),
        ],
        0.45,
        0.75,
        12.4,
        4.6,
        [2.4, 3.8, 2.4, 3.8],
        13,
    )
    add_text(
        s,
        "各 run 只换「概念来源 / 图 / 向量」，分类器结构与超参保持不变，便于对照。",
        0.55,
        5.7,
        12.2,
        0.45,
        15,
        MUTED,
    )
    footer(s, 14)

    # ---- 15 runs ----
    s = prs.slides.add_slide(blank)
    background(s)
    add_text(s, "已训练 run 对照", 0.55, 0.2, 12, 0.4, 24, INK, True)
    put_table(
        s,
        [
            ("Run", "概念", "图规模", "测试正例", "最佳 AUC", "路径"),
            ("he6868", "RAKE", "6125 / 200377", "50", "0.709", "model/he6868/"),
            ("he8995", "RAKE 未统一", "6813 / 266034", "63", "0.685", "model/he8995/"),
            ("he8995c", "清洗 RAKE", "4859 / 268836", "≈161", "0.696", "model/he8995c/"),
            ("he8995llama", "3B LLM", "待重建", "待测", "进行中", "待写"),
        ],
        0.3,
        0.75,
        12.7,
        4.0,
        [2.0, 2.2, 2.8, 1.6, 1.6, 2.5],
        12,
    )
    add_text(
        s,
        "解读：清洗后节点更少但测试正例更够用，AUC 从 0.685→0.696。仍低于 he6868 的 0.709，也远低于论文约 0.94。",
        0.55,
        5.1,
        12.2,
        0.7,
        15,
        INK,
    )
    add_text(
        s,
        "0.5 阈值下误报仍多，模型只宜作排序信号，不宜直接筛库。",
        0.55,
        5.9,
        12.2,
        0.4,
        15,
        MUTED,
    )
    footer(s, 15)

    # ---- 16 paper 13B ----
    s = prs.slides.add_slide(blank)
    background(s)
    add_text(s, "论文模型（对照上限，非本机主跑）", 0.55, 0.2, 12, 0.4, 24, INK, True)
    put_table(
        s,
        [
            ("项", "论文报告"),
            ("模型", "Llama-2-13B + 8-bit + LoRA"),
            ("微调", "约 1 A100 GPU-hour；lr=5e-4；4 epoch；batch=1"),
            ("全库推理", "约 160 A100 GPU-hours（≈22.1 万篇）"),
            ("折合本项目篇数", "推理 ≈6.5 GPU-h；合计含微调 ≈7.5 GPU-h"),
            ("本机策略", "16GB 不适配舒适 13B；用 3B 对齐口径做闭环"),
        ],
        0.45,
        0.75,
        12.4,
        4.4,
        [3.4, 9.0],
        14,
    )
    add_pic(s, "fig_vram.png", 3.5, 5.3, 6.5)
    footer(s, 16)

    # ---- 17 cost brief with fig ----
    s = prs.slides.add_slide(blank)
    background(s)
    add_text(s, "成本情景（详见计划书）", 0.55, 0.18, 12, 0.35, 22, INK, True)
    add_pic(s, "fig_cost_scenarios.png", 0.55, 0.6, 12.2)
    add_text(
        s,
        "主线 B（3B）建议预留 500–1200 元；论文全库级 13B 重跑约 1600–4500 元不进必做。",
        0.55,
        6.55,
        12.2,
        0.35,
        14,
        MUTED,
    )
    footer(s, 17)

    # ---- 18 roadmap ----
    s = prs.slides.add_slide(blank)
    background(s)
    add_text(s, "下一步", 0.55, 0.25, 12, 0.4, 26, INK, True)
    put_table(
        s,
        [
            ("顺序", "任务", "完成标准"),
            ("1", "3B 标完 8995 + 软清洗", "official_tags 满表"),
            ("2", "抽检 50–100（可选再微调）", "改正集"),
            ("3", "he8995llama 构图+MatSciBERT+MLP", "AUC 写入上表"),
            ("4", "冻结表述：数据集字段 + 模型名", "PPT/计划书同步"),
        ],
        0.45,
        0.9,
        12.4,
        4.0,
        [1.4, 5.8, 5.2],
        14,
    )
    add_text(s, "全表未完成前，不宣称 LLM 链接模型已训完。", 0.55, 5.3, 12, 0.4, 16, RED)
    footer(s, 18)

    # ---- 19 boundaries ----
    s = prs.slides.add_slide(blank)
    background(s)
    add_text(s, "结果边界", 0.55, 0.25, 12, 0.4, 26, INK, True)
    for i, (t, b) in enumerate(
        [
            ("数据集边界", "高熵主题检索语料，不是论文 22.1 万篇全材料科学库。"),
            ("模型边界", "3B≠13B；RAKE≠LLM；列名 llama_concepts 不等于 Llama-2。"),
            ("指标边界", "非论文 0.94 复现；须同时报告测试正例数。"),
            ("应用边界", "概念链接概率，不是配方推荐。"),
        ]
    ):
        y = 1.0 + i * 1.3
        add_text(s, t, 0.55, y, 12, 0.4, 18, INK, True)
        add_text(s, b, 0.55, y + 0.45, 12, 0.45, 16, MUTED)
    footer(s, 19)

    # ---- 20 cite ----
    s = prs.slides.add_slide(blank)
    background(s)
    add_text(s, "方法依据", 0.55, 0.28, 12, 0.4, 26, INK, True)
    add_text(
        s,
        "Marwitz et al.\nPredicting new research directions in materials science\nusing large language models and concept graphs",
        0.55,
        1.3,
        12,
        2.0,
        22,
        INK,
    )
    add_text(
        s,
        "Nat. Mach. Intell. 2026  ·  DOI 10.1038/s42256-026-01206-y\n代码 aimat-lab/materials_concepts\n抽取 aimat-lab/materials_concept_extraction",
        0.55,
        3.7,
        12,
        1.6,
        16,
        MUTED,
    )
    footer(s, 20)

    # ---- 21 quote ----
    s = prs.slides.add_slide(blank)
    background(s)
    add_rect(s, 0, 0, 0.18, H, RED)
    add_text(s, "现在能引用", 0.7, 1.6, 11, 0.4, 16, RED, True)
    add_text(
        s,
        "8995 篇、9 列表已建成并完成年窗设计；\n清洗 RAKE 对照 AUC 0.696；\n官方口径 3B 全表标注与 he8995llama 进行中。",
        0.7,
        2.3,
        11.5,
        2.4,
        24,
        INK,
        True,
    )
    add_text(
        s,
        "详细费用与配图见 he_concept_plan_20261203.pdf",
        0.7,
        5.3,
        11,
        0.4,
        16,
        MUTED,
    )
    footer(s, 21)

    # ---- 22 end ----
    s = prs.slides.add_slide(blank)
    background(s)
    add_rect(s, 0, 0, 0.18, H, TEAL)
    add_text(s, "附录入口", 0.7, 2.6, 11, 0.4, 16, RED, True)
    add_text(
        s,
        "PPT 本文件 · PDF 计划书 · figures/\n数据表 high-entropy.works.csv\n模型目录 data/model/he*",
        0.7,
        3.3,
        11.5,
        1.8,
        24,
        INK,
        True,
    )
    footer(s, 22)

    path = save_prs(prs)
    print(path, "slides", len(prs.slides))


if __name__ == "__main__":
    build()
