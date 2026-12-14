#!/usr/bin/env python3
"""Chinese project-plan PDF with detailed cost research and figures."""

from __future__ import annotations

from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from PIL import Image as PILImage
from reportlab.platypus import (
    Image,
    ListFlowable,
    ListItem,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

OUT = Path(r"F:\cursor_project\cursor_project\Matterchat\output\he_concept_plan.pdf")
FIG = Path(r"F:\cursor_project\cursor_project\Matterchat\output\figures")

INK = HexColor("#1B2421")
MUTED = HexColor("#5C6762")
RED = HexColor("#8E3B32")
TEAL = HexColor("#1E4D52")
LINE = HexColor("#D5CCC2")


def register_fonts() -> tuple[str, str]:
    candidates = [
        (r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\msyhbd.ttc"),
        (r"C:\Windows\Fonts\simhei.ttf", r"C:\Windows\Fonts\simhei.ttf"),
    ]
    for regular, bold in candidates:
        if Path(regular).exists():
            pdfmetrics.registerFont(TTFont("CN", regular, subfontIndex=0))
            try:
                pdfmetrics.registerFont(TTFont("CN-Bold", bold, subfontIndex=0))
            except Exception:
                pdfmetrics.registerFont(TTFont("CN-Bold", regular, subfontIndex=0))
            return "CN", "CN-Bold"
    return "Helvetica", "Helvetica-Bold"


def styles(font: str, font_bold: str):
    base = getSampleStyleSheet()
    return {
        "cover_title": ParagraphStyle(
            "cover_title",
            parent=base["Title"],
            fontName=font_bold,
            fontSize=20,
            leading=28,
            textColor=INK,
            alignment=TA_CENTER,
            spaceAfter=10,
        ),
        "cover_sub": ParagraphStyle(
            "cover_sub",
            parent=base["Normal"],
            fontName=font,
            fontSize=11,
            leading=16,
            textColor=MUTED,
            alignment=TA_CENTER,
            spaceAfter=6,
        ),
        "h1": ParagraphStyle(
            "h1",
            parent=base["Heading1"],
            fontName=font_bold,
            fontSize=13,
            leading=18,
            textColor=TEAL,
            spaceBefore=12,
            spaceAfter=6,
        ),
        "h2": ParagraphStyle(
            "h2",
            parent=base["Heading2"],
            fontName=font_bold,
            fontSize=11,
            leading=15,
            textColor=RED,
            spaceBefore=8,
            spaceAfter=4,
        ),
        "body": ParagraphStyle(
            "body",
            parent=base["Normal"],
            fontName=font,
            fontSize=10,
            leading=15,
            textColor=INK,
            alignment=TA_JUSTIFY,
            spaceAfter=5,
        ),
        "bullet": ParagraphStyle(
            "bullet",
            parent=base["Normal"],
            fontName=font,
            fontSize=10,
            leading=14,
            textColor=INK,
        ),
        "small": ParagraphStyle(
            "small",
            parent=base["Normal"],
            fontName=font,
            fontSize=8.5,
            leading=12,
            textColor=MUTED,
        ),
        "caption": ParagraphStyle(
            "caption",
            parent=base["Normal"],
            fontName=font,
            fontSize=8.5,
            leading=12,
            textColor=MUTED,
            alignment=TA_CENTER,
            spaceBefore=3,
            spaceAfter=8,
        ),
        "cell": ParagraphStyle(
            "cell", parent=base["Normal"], fontName=font, fontSize=8, leading=11, textColor=INK
        ),
        "cell_h": ParagraphStyle(
            "cell_h",
            parent=base["Normal"],
            fontName=font_bold,
            fontSize=8,
            leading=11,
            textColor=HexColor("#FFFFFF"),
        ),
    }


def p(S, key, text):
    return Paragraph(text, S[key])


def bullets(S, items):
    return ListFlowable(
        [ListItem(Paragraph(x, S["bullet"]), leftIndent=10, bulletColor=RED) for x in items],
        bulletType="bullet",
        start="•",
        leftIndent=16,
    )


def table(S, rows, col_widths):
    data = []
    for i, row in enumerate(rows):
        sty = "cell_h" if i == 0 else "cell"
        data.append([Paragraph(str(c), S[sty]) for c in row])
    t = Table(data, colWidths=col_widths, repeatRows=1)
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), TEAL),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [HexColor("#FFFcf8"), HexColor("#EFEAE3")]),
                ("GRID", (0, 0), (-1, -1), 0.4, LINE),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]
        )
    )
    return t


def rl_image(path: Path, width=16 * cm):
    im = PILImage.open(path)
    height = width * (im.height / float(im.width))
    # keep under ~ page content height
    max_h = 18 * cm
    if height > max_h:
        width = width * (max_h / height)
        height = max_h
    return Image(str(path), width=width, height=height)


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFillColor(MUTED)
    canvas.setFont("CN", 8)
    canvas.drawString(2 * cm, 1.2 * cm, "高熵陶瓷文献概念链接预测 · 项目计划书")
    canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"{doc.page}")
    canvas.setStrokeColor(LINE)
    canvas.line(2 * cm, 1.6 * cm, A4[0] - 2 * cm, 1.6 * cm)
    canvas.restoreState()


def build():
    font, font_bold = register_fonts()
    S = styles(font, font_bold)
    story = []

    story.append(Spacer(1, 1.8 * cm))
    story.append(p(S, "cover_title", "高熵陶瓷文献<br/>概念链接预测项目计划书"))
    story.append(p(S, "cover_sub", "版本日期：2026-12-03　·　主线：Qwen2.5-3B 官方口径全表标注"))
    story.append(
        p(
            S,
            "cover_sub",
            "方法依据：Marwitz et al., Nat. Mach. Intell. (2026)<br/>DOI: 10.1038/s42256-026-01206-y",
        )
    )
    story.append(Spacer(1, 0.5 * cm))
    story.append(
        p(
            S,
            "body",
            "本文档与同日 PPT（output/final_presentation_cn.pptx）及配图目录（output/figures/）口径一致。"
            "预测任务为概念共现链接，不生成化学式，不对铪酸盐等配方做能量排序。"
            "概念主标注器为 <b>官方 train_xxl 微调的 Qwen2.5-3B</b>；DeepSeek 仅作备份草稿。",
        )
    )

    story.append(PageBreak())
    story.append(p(S, "h1", "一、目标与非目标"))
    story.append(p(S, "h2", "1.1 目标"))
    story.append(
        bullets(
            S,
            [
                "在高熵陶瓷/气凝胶相关 8995 篇文献上构建概念图并训练链接预测模型。",
                "时间窗：2020→2023 训练，2023→2026 测试。",
                "概念从 RAKE 对照升级为符合 Marwitz 官方标注口径的 3B LLM 概念。",
                "形成 he6868 / he8995 / he8995c / he8995llama 对照。",
            ],
        )
    )
    story.append(p(S, "h2", "1.2 非目标"))
    story.append(
        bullets(
            S,
            [
                "不宣称复现论文约 0.94 AUC。",
                "不做配方推荐。",
                "不以 0.5 阈值混淆矩阵作为可部署筛选器。",
            ],
        )
    )

    story.append(p(S, "h1", "二、数据与已有结果"))
    story.append(
        table(
            S,
            [
                ["Run", "概念", "节点/边", "测试正例", "最佳 AUC"],
                ["he6868", "RAKE", "6125 / 200377", "50", "0.709"],
                ["he8995", "RAKE 未清洗", "6813 / 266034", "63", "0.685"],
                ["he8995c", "统一 RAKE+清洗", "4859 / 268836", "≈161", "0.696"],
                ["he8995llama", "3B LLM", "待重建", "待测", "标注中"],
            ],
            [2.6 * cm, 3.6 * cm, 4.0 * cm, 2.6 * cm, 2.6 * cm],
        )
    )

    story.append(p(S, "h1", "三、LLM 概念主线（3B）"))
    story.append(
        p(
            S,
            "body",
            "对齐论文迭代标注流程：人工/官方标注 → 微调 → 自动抽取 →（可选）改正再训。"
            "本项目直接复用官方 train_xxl.csv（200 条）作为教师数据，在本机 RTX 5080 上对 Qwen2.5-3B-Instruct 做 QLoRA，"
            "再对 8995 篇断点续跑推理。",
        )
    )
    if (FIG / "fig_iterative_labeling.png").exists():
        story.append(rl_image(FIG / "fig_iterative_labeling.png", 16 * cm))
        story.append(p(S, "caption", "图1　概念标注迭代示意（对齐 Marwitz Fig.1 / Methods）"))

    story.append(PageBreak())
    story.append(p(S, "h1", "四、成本调研（详细）"))
    story.append(p(S, "h2", "4.1 论文自报算力（基准）"))
    story.append(
        p(
            S,
            "body",
            "Marwitz et al. 使用 Llama-2-13B（8-bit + LoRA）。微调约 1 个 A100 GPU-小时；"
            "对约 22.1 万篇摘要做概念抽取约 160 个 A100 GPU-小时。"
            "模型规模取舍的明确表述是：在 A100 80GB 上能一次处理约 20 篇摘要的最大模型。",
        )
    )
    story.append(
        table(
            S,
            [
                ["基准量", "数值", "折算到本项目 8995 篇"],
                ["全库推理", "160 GPU-h", "160×(8995/221000)≈6.5 GPU-h"],
                ["微调", "≈1 GPU-h", "同量级保留 ≈1 GPU-h"],
                ["HE 规模 13B 合计", "—", "≈7.5 A100 GPU-h"],
            ],
            [4.5 * cm, 4.5 * cm, 7.0 * cm],
        )
    )

    story.append(p(S, "h2", "4.2 本项目实测（3B 主线）"))
    story.append(
        bullets(
            S,
            [
                "微调：Qwen2.5-3B QLoRA，约数分钟至十几分钟墙钟（本机 5080）。",
                "全表推理：实测约 6–8 秒/篇量级，8995 篇墙钟约 15–20 小时，断点续跑。",
                "下游 MatSciBERT + MLP：此前 he8995c 量级约数分钟至十几分钟，增量费用可忽略。",
            ],
        )
    )
    if (FIG / "fig_gpu_hours.png").exists():
        story.append(rl_image(FIG / "fig_gpu_hours.png", 16 * cm))
        story.append(
            p(
                S,
                "caption",
                "图2　算力对照：论文 A100 GPU-小时 vs 本机 3B 墙钟（硬件不可直接等价）",
            )
        )
    if (FIG / "fig_vram.png").exists():
        story.append(rl_image(FIG / "fig_vram.png", 14 * cm))
        story.append(p(S, "caption", "图3　显存门槛：本机 16GB 不适配 13B FP16，故主路径为 3B QLoRA"))

    story.append(PageBreak())
    story.append(p(S, "h2", "4.3 费用情景（人民币，2026-12 估算）"))
    story.append(
        p(
            S,
            "body",
            "云 A100 按时价粗取 8–15 元/小时中值约 12 元/小时（不同平台/地区会漂）。"
            "本机电费按 0.5–1.5 元/小时量级粗计。OpenAlex 为补字段余量。WoS 学校权限记 0。"
            "不含人员工资与论文版面费。",
        )
    )
    story.append(
        table(
            S,
            [
                ["科目", "假设", "低", "中", "高"],
                ["3B 本机电费/折旧", "全表+微调墙钟", "10", "40", "100"],
                ["OpenAlex API 余量", "补题名/字段", "300", "500", "1000"],
                ["WoS 导出", "学校权限", "0", "0", "0"],
                ["DeepSeek 草稿（可选）", "非主结果", "20", "40", "80"],
                ["云 A100：HE 规模 13B", "≈7.5h + 整备", "100", "200", "400"],
                ["云 A100：论文全库 13B", "≈160h", "1300", "2200", "3500"],
                ["13B 大规模自训（可选）", "非必做", "4000", "8000", "12000"],
            ],
            [4.2 * cm, 3.8 * cm, 2.0 * cm, 2.0 * cm, 2.0 * cm],
        )
    )
    story.append(Spacer(1, 0.2 * cm))
    if (FIG / "fig_cost_scenarios.png").exists():
        story.append(rl_image(FIG / "fig_cost_scenarios.png", 16 * cm))
        story.append(
            p(
                S,
                "caption",
                "图4　费用情景 A–E（中值+高低带）。B=当前 3B 主线；D=论文全库级云端重做。",
            )
        )
    if (FIG / "fig_unit_cost.png").exists():
        story.append(rl_image(FIG / "fig_unit_cost.png", 13 * cm))
        story.append(p(S, "caption", "图5　单篇概念抽取边际成本数量级（元/篇）"))

    story.append(p(S, "h2", "4.4 建议预算口径"))
    story.append(
        bullets(
            S,
            [
                "主线 B（3B 本地全表 + 下游）：建议预留 500–1200 元，主体是 OpenAlex 余量。",
                "不把论文全库 13B 重跑（约 1600–4500 元）写入必做预算。",
                "13B 大规模自训（约 4000–12000 元）列为可选远期，不阻塞 he8995llama。",
                "抽检改正 50–100 篇按人员工时另表，不折进上列现金区间。",
            ],
        )
    )

    story.append(p(S, "h1", "五、实施步骤"))
    story.append(
        table(
            S,
            [
                ["序号", "任务", "完成标准"],
                ["1", "3B 跑完 8995 并软清洗", "official_tags 满表"],
                ["2", "抽检 50–100（可选再微调）", "改正集"],
                ["3", "构图 he8995llama + MLP", "AUC 入对照表"],
                ["4", "更新 PPT/本计划书进度数字", "与磁盘一致"],
            ],
            [1.5 * cm, 7.0 * cm, 7.5 * cm],
        )
    )

    story.append(p(S, "h1", "六、风险与边界"))
    story.append(
        bullets(
            S,
            [
                "3B 弱于论文 13B，但口径经 train_xxl 校准；DeepSeek 更强却易过抽，不作主结果。",
                "云单价与汇率浮动，费用必须以区间汇报。",
                "测试正例偏少时 AUC 波动大，须同时报告正例数。",
                "列名 llama_concepts ≠ 已使用 Llama-2-13B。",
            ],
        )
    )

    story.append(p(S, "h1", "七、可引用表述（当前）"))
    story.append(
        p(
            S,
            "body",
            "已建成 8995 篇高熵相关文献训练表；清洗 RAKE 对照链接分类器最佳测试 AUC 为 0.696。"
            "正在用官方标注数据微调的 Qwen2.5-3B 对全表抽取概念，并计划训练 he8995llama。"
            "主路径现金预留约 500–1200 元（主要为 OpenAlex 余量）；不包含论文全库级 13B 云端重跑。"
            "本工作预测概念链接，不构成配方推荐。",
        )
    )
    story.append(Spacer(1, 0.4 * cm))
    story.append(
        p(
            S,
            "small",
            "参考文献：Marwitz et al., Nat. Mach. Intell. (2026), DOI:10.1038/s42256-026-01206-y。"
            "算力数字来自该文 Methods（约 160 GPU-hours；微调约 1 GPU-hour）。"
            "配图：output/figures/fig_*.png。",
        )
    )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    targets = [
        OUT.with_name("he_concept_plan_20261203.pdf"),
        OUT.with_name("he_concept_plan_cost.pdf"),
        OUT,
    ]
    last_err = None
    for path in targets:
        try:
            doc = SimpleDocTemplate(
                str(path),
                pagesize=A4,
                leftMargin=2 * cm,
                rightMargin=2 * cm,
                topMargin=1.7 * cm,
                bottomMargin=2.2 * cm,
                title="高熵陶瓷文献概念链接预测项目计划书",
                author="Matterchat / materials_concepts",
            )
            doc.build(story, onFirstPage=footer, onLaterPages=footer)
            size = path.stat().st_size
            if size < 10000:
                raise OSError(f"PDF too small ({size} bytes): {path}")
            print(path, size)
            last_err = None
            break
        except OSError as e:
            last_err = e
            continue
    if last_err is not None:
        raise last_err


if __name__ == "__main__":
    build()
