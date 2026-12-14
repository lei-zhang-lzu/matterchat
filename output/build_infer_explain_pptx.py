#!/usr/bin/env python3
"""Explain the currently running Qwen2.5-3B QLoRA full-table inference."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Emu, Inches, Pt

OUT = Path(r"F:\cursor_project\cursor_project\Matterchat\output\inference_explain.pptx")
FIG = Path(r"F:\cursor_project\cursor_project\Matterchat\output\figures")
FIG.mkdir(parents=True, exist_ok=True)

W, H = 13.333, 7.5
INK = "1B2421"
MUTED = "5C6762"
RED = "8E3B32"
PAPER = "F6F3EE"
WHITE = "FFFcf8"
TEAL = "1E4D52"
ACCENT = "C4956A"
TOTAL = 12

# live snapshot (updated when this script is run)
DONE_RESUME = 175  # already on disk when this job started
TODO_AT_START = 8820
PROGRESS_TODO = 677  # from tqdm at build time; override below if available
CSV_ROWS = 850
SEC_PER = 3.5
ETA_H = 8.0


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


def add_text(slide, text, x, y, w, h, size=18, color=INK, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP):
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
        paragraph.space_after = Pt(2)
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


def footer(slide, page):
    add_text(slide, "当前推理详解  ·  Qwen2.5-3B QLoRA 全表标注", 0.55, 7.12, 10, 0.28, 11, MUTED)
    add_text(slide, f"{page} / {TOTAL}", 11.4, 7.12, 1.4, 0.28, 11, MUTED, align=PP_ALIGN.RIGHT)


def put_table(slide, rows, x, y, w, h, widths, size=14):
    shape = slide.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(h))
    table = shape.table
    for index, width in enumerate(widths):
        table.columns[index].width = Inches(width)
    for r, row in enumerate(rows):
        for c, value in enumerate(row):
            cell = table.cell(r, c)
            cell.text = str(value)
            for p in cell.text_frame.paragraphs:
                for run in p.runs:
                    set_run(run, size, INK if r else WHITE, bold=(r == 0))
            cell.fill.solid()
            cell.fill.fore_color.rgb = rgb(TEAL if r == 0 else (WHITE if r % 2 else "EDEAE4"))
    return shape


def font(size, bold=False):
    for path in (
        r"C:\Windows\Fonts\msyhbd.ttc" if bold else r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\msyh.ttc",
    ):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            pass
    return ImageFont.load_default()


def make_figures(pct: float, done: int, total: int = 8995):
    # progress bar
    img = Image.new("RGB", (1500, 420), (246, 243, 238))
    d = ImageDraw.Draw(img)
    d.text((40, 30), "全表推理进度（生成 PPT 时快照）", fill=(27, 36, 33), font=font(28, True))
    d.rounded_rectangle((40, 120, 1460, 200), radius=20, fill=(222, 228, 224))
    fill_w = int(40 + (1460 - 40) * pct)
    d.rounded_rectangle((40, 120, max(60, fill_w), 200), radius=20, fill=(30, 77, 82))
    d.text((40, 230), f"{done} / {total} 篇  ≈ {pct*100:.1f}%", fill=(27, 36, 33), font=font(26, True))
    d.text((40, 290), "输出：he8995.official_tags.csv · 每 25 篇落盘 · 可断点续跑", fill=(92, 103, 98), font=font(20))
    img.save(FIG / "fig_infer_progress.png")

    # io diagram
    img = Image.new("RGB", (1500, 520), (246, 243, 238))
    d = ImageDraw.Draw(img)
    d.text((40, 24), "单篇推理在做什么", fill=(27, 36, 33), font=font(28, True))
    boxes = [
        (40, 100, 320, 280, (30, 77, 82), "输入\n摘要 abstract"),
        (360, 100, 720, 280, (142, 59, 50), "提示\n<s>摘要#KEYWORDS#"),
        (760, 100, 1120, 280, (30, 77, 82), "3B+QLoRA\n4bit 生成"),
        (1160, 100, 1460, 280, (196, 149, 106), "解析\n概念列表"),
    ]
    for x1, y1, x2, y2, c, t in boxes:
        d.rounded_rectangle((x1, y1, x2, y2), radius=18, fill=c)
        d.multiline_text((x1 + 24, y1 + 50), t, fill=(255, 252, 248), font=font(22, True), spacing=8)
        if x1 < 1100:
            d.polygon([(x2 + 8, 180), (x2 + 28, 190), (x2 + 8, 200)], fill=(92, 103, 98))
    d.rounded_rectangle((40, 320, 1460, 480), radius=16, fill=(255, 252, 248))
    d.multiline_text(
        (60, 350),
        "官方口径复现：续写到 Python list，例如 [\"high-entropy carbide\", \"grain boundary\", ...]\n"
        "遇到 ] 就停（StopOnListClose）→ 解析成 tags 字符串写入 CSV。\n"
        "这不是链接预测；只是给每篇文献打「材料概念」标签，供后续构图 / MatSciBERT / MLP 使用。",
        fill=(27, 36, 33),
        font=font(20),
        spacing=8,
    )
    img.save(FIG / "fig_infer_io.png")


def refresh_stats():
    global CSV_ROWS, PROGRESS_TODO, SEC_PER, ETA_H
    import pandas as pd
    import statistics as st

    csv = Path(r"F:\cursor_project\cursor_project\materials_concepts\data\llama_he\he8995.official_tags.csv")
    if csv.exists():
        df = pd.read_csv(csv)
        CSV_ROWS = len(df)
        counts = []
        for s in df.tags:
            if pd.isna(s) or not str(s).strip():
                counts.append(0)
            else:
                counts.append(len([x for x in str(s).split(",") if x.strip()]))
        mean_c = round(st.mean(counts), 2) if counts else 0
        med_c = st.median(counts) if counts else 0
        empty = sum(c == 0 for c in counts)
    else:
        mean_c, med_c, empty = 0, 0, 0
    # approx progress of current job: csv rows - but resume started at 175 done of 8995
    # overall done ≈ CSV_ROWS
    remaining = max(0, 8995 - CSV_ROWS)
    SEC_PER = 3.5
    ETA_H = round(remaining * SEC_PER / 3600, 1)
    return mean_c, med_c, empty


def build():
    mean_c, med_c, empty = refresh_stats()
    done = CSV_ROWS
    pct = done / 8995
    make_figures(pct, done)

    prs = Presentation()
    prs.slide_width = Inches(W)
    prs.slide_height = Inches(H)
    blank = prs.slide_layouts[6]
    page = 0

    def slide():
        nonlocal page
        page += 1
        s = prs.slides.add_slide(blank)
        add_rect(s, 0, 0, W, H, PAPER)
        footer(s, page)
        return s

    # 1
    s = slide()
    add_rect(s, 0, 0, W, 2.3, TEAL)
    add_text(s, "目前的推理在做什么？", 0.7, 0.5, 12, 0.65, 36, WHITE, True)
    add_text(
        s,
        "本地 Qwen2.5-3B + 官方口径 QLoRA 适配器，对 8995 篇高熵摘要逐篇抽概念\n"
        "脚本：llama_he/infer_qlora.py  ·  输出：he8995.official_tags.csv",
        0.7,
        1.35,
        12,
        0.8,
        18,
        WHITE,
    )
    add_text(
        s,
        f"生成本稿时快照：已写入约 {done} / 8995（{pct*100:.1f}%）· 预计剩余约 {ETA_H} 小时",
        0.7,
        3.0,
        12,
        0.5,
        20,
        RED,
        True,
    )
    add_text(
        s,
        "重要区分：这里的「推理」= 大模型概念标注（生成概念列表）\n不是后面的 MatSciBERT 向量编码，也不是 MLP 链接预测。",
        0.7,
        3.8,
        12,
        1.5,
        18,
        INK,
    )

    # 2 goal
    s = slide()
    add_text(s, "目标：给每篇文献打「材料概念」标签", 0.55, 0.25, 12, 0.5, 28, INK, True)
    put_table(
        s,
        [
            ("阶段", "输入", "输出", "是否正在跑"),
            ("概念抽取（当前）", "摘要", "概念列表 tags", "是 · 3B QLoRA"),
            ("构图", "works + 概念", "概念共现图", "等全表完成"),
            ("向量编码", "摘要+概念", "768d 概念向量", "未开始本轮"),
            ("链接 MLP", "概念对 1536d", "连边概率 / AUC", "未开始本轮"),
        ],
        0.55,
        1.0,
        12.2,
        4.5,
        [3.0, 2.8, 3.4, 3.0],
        15,
    )
    add_text(s, "当前只卡在第一格：把官方 Llama 标注口径迁移到我们的 HE 8995 表。", 0.55, 5.9, 12, 0.5, 17, MUTED)

    # 3 model stack
    s = slide()
    add_text(s, "模型栈（当前进程）", 0.55, 0.25, 12, 0.5, 28, INK, True)
    put_table(
        s,
        [
            ("组件", "取值"),
            ("基座", "Qwen2.5-3B-Instruct（本地 ModelScope 快照）"),
            ("适配器", "qlora_out_official（用官方 train_xxl 约 200 条微调）"),
            ("量化", "BitsAndBytes 4bit NF4 + double quant"),
            ("生成", "greedy（do_sample=False），max_new_tokens=128"),
            ("停止条件", "生成文本里出现完整 [...] 即停（StopOnListClose）"),
            ("输入截断", "max_input_tokens=900"),
            ("落盘", "每 25 篇写一次 CSV，支持断点续跑"),
        ],
        0.55,
        0.95,
        12.2,
        5.6,
        [3.0, 9.2],
        15,
    )

    # 4 io figure
    s = slide()
    add_text(s, "单篇推理流程", 0.55, 0.2, 12, 0.4, 28, INK, True)
    add_pic(s, "fig_infer_io.png", 0.4, 0.7, 12.5)

    # 5 prompt
    s = slide()
    add_text(s, "提示词格式（对齐官方 materials_concept_extraction）", 0.55, 0.25, 12, 0.5, 26, INK, True)
    add_rect(s, 0.55, 1.0, 12.2, 2.4, WHITE)
    add_text(
        s,
        "<s>{abstract}#KEYWORDS#\n\n模型续写 → [\"concept a\", \"concept b\", ...]",
        0.85,
        1.3,
        11.6,
        1.8,
        22,
        INK,
        True,
    )
    add_text(
        s,
        "训练时官方样本就是「摘要 + #KEYWORDS# + 概念列表」。\n"
        "所以推理时用同一前缀，让微调后的 3B 按同一口径吐概念，而不是自由聊天。",
        0.55,
        3.7,
        12,
        1.8,
        18,
        INK,
    )
    add_text(s, "解析：优先抽 [...]；失败则按行/逗号启发式清洗、小写去重。", 0.55, 5.7, 12, 0.5, 17, MUTED)

    # 6 progress
    s = slide()
    add_text(s, "当前进度", 0.55, 0.2, 12, 0.4, 28, INK, True)
    add_pic(s, "fig_infer_progress.png", 0.45, 0.7, 12.4)
    add_text(
        s,
        f"速度约 {SEC_PER:.1f} s/篇 · 概念数均值≈{mean_c}（中位 {med_c}）· 空标签 {empty} 条\n"
        f"本进程从 done=175 续跑；终端 tqdm 只计剩余队列进度。",
        0.55,
        5.7,
        12,
        0.9,
        16,
        MUTED,
    )

    # 7 command
    s = slide()
    add_text(s, "实际启动命令（正在跑的这一条）", 0.55, 0.25, 12, 0.5, 26, INK, True)
    add_rect(s, 0.55, 1.0, 12.2, 4.8, WHITE)
    add_text(
        s,
        "python llama_he/infer_qlora.py \\\n"
        "  --works data/table/high-entropy.works.csv \\\n"
        "  --adapter data/llama_he/qlora_out_official \\\n"
        "  --base-model <Qwen2.5-3B 本地路径> \\\n"
        "  --out-csv data/llama_he/he8995.official_tags.csv \\\n"
        "  --max-new-tokens 128 \\\n"
        "  --save-every 25\n\n"
        "PID 185652 · 可中断；再跑同一命令会跳过 CSV 里已有 id。",
        0.85,
        1.25,
        11.6,
        4.3,
        17,
        INK,
    )

    # 8 vs others
    s = slide()
    add_text(s, "和另外两种「抽概念」怎么比", 0.55, 0.25, 12, 0.5, 28, INK, True)
    put_table(
        s,
        [
            ("方法", "口径", "特点", "本项目角色"),
            ("RAKE", "无监督关键词", "快；偏浅层短语", "已有 he8995 / he8995c"),
            ("DeepSeek API 草稿", "通用对话模型", "概念偏多/偏散", "已停；仅备份参考"),
            ("3B QLoRA（当前）", "官方 train_xxl 微调", "更接近论文 Llama 标注", "主路径 · 进行中"),
            ("论文原版 ~13B", "官方完整管线", "算力/显存高", "对照，非本机全表"),
        ],
        0.55,
        1.0,
        12.2,
        5.0,
        [3.0, 2.8, 3.4, 3.0],
        14,
    )

    # 9 why not mlp
    s = slide()
    add_text(s, "别和向量编码 / 链接推理搞混", 0.55, 0.25, 12, 0.5, 28, INK, True)
    cards = [
        ("现在这场推理", "生成文本：概念列表\n模型：因果 LM 3B\n产物：tags CSV"),
        ("MatSciBERT 编码", "把概念变成 768 个数\n不生成文字\n要等 tags 齐了再跑"),
        ("MLP「推理/预测」", "输入 1536 维概念对\n输出连边概率\n评估 AUC"),
    ]
    for i, (h, t) in enumerate(cards):
        x = 0.55 + i * 4.15
        add_rect(s, x, 1.15, 3.95, 4.8, WHITE)
        add_rect(s, x, 1.15, 3.95, 1.1, TEAL if i == 0 else ("5C6762" if i == 1 else RED))
        add_text(s, h, x + 0.2, 1.35, 3.55, 0.7, 20, WHITE, True)
        add_text(s, t, x + 0.2, 2.6, 3.55, 3.0, 18, INK)

    # 10 next
    s = slide()
    add_text(s, "跑完之后做什么", 0.55, 0.25, 12, 0.5, 28, INK, True)
    steps = [
        "1. soft-clean / 抽检 he8995.official_tags.csv（去明显噪声、空标签）",
        "2. apply_to_works → 写回 high-entropy works 的 llama_concepts 列",
        "3. 构图 → MatSciBERT generate → average_embs（2020/2023）",
        "4. 训练 he8995llama MLP，对比 he6868 / he8995 / he8995c 的 AUC",
        "5. 需要时再补少量人工校正集、二次 LoRA（可选）",
    ]
    add_text(s, "\n".join(steps), 0.7, 1.2, 12, 4.5, 20, INK)
    add_text(s, "一键脚本草稿：llama_he/run_he8995_llama.ps1（等全表完成再执行）", 0.7, 5.9, 12, 0.5, 16, MUTED)

    # 11 boundaries
    s = slide()
    add_text(s, "边界与注意", 0.55, 0.25, 12, 0.5, 28, INK, True)
    put_table(
        s,
        [
            ("点", "说明"),
            ("不是论文原 13B", "用 3B+官方 200 条 QLoRA 逼近口径，显存友好"),
            ("速度波动", "摘要长短不同，约 3–6 s/篇；ETA 会变"),
            ("勿开多进程写同一 CSV", "曾出现重复 infer，已只保留一个 PID"),
            ("GPU 占用", "4bit 推理，显存通常数 GB 级；可与其它轻任务共存但勿再开第二份 infer"),
            ("质量", "需抽检；概念数均值应接近官方风格（约十几），不是越长越好"),
        ],
        0.55,
        1.0,
        12.2,
        5.3,
        [3.5, 8.7],
        15,
    )

    # 12 summary
    s = slide()
    add_text(s, "一句话", 0.55, 0.3, 12, 0.5, 28, INK, True)
    add_rect(s, 0.55, 1.15, 12.2, 2.4, TEAL)
    add_text(
        s,
        f"当前推理 = 用「官方标注口径微调过的 Qwen2.5-3B」给 HE 全表逐篇抽概念；\n"
        f"已约 {done}/8995，写入 he8995.official_tags.csv，供下一步构图与链接模型。",
        0.85,
        1.55,
        11.6,
        1.7,
        20,
        WHITE,
        True,
    )
    add_text(
        s,
        "· 它解决的是「概念从哪来」\n"
        "· 向量编码解决「概念怎么变成 768 个数」\n"
        "· MLP 解决「两个概念会不会连边」",
        0.7,
        4.0,
        12,
        2.2,
        20,
        INK,
    )

    try:
        prs.save(str(OUT))
        print("saved", OUT, "slides", TOTAL, "done", done)
    except PermissionError:
        alt = OUT.with_name(OUT.stem + "_v2.pptx")
        prs.save(str(alt))
        print("saved", alt, "slides", TOTAL, "done", done)


if __name__ == "__main__":
    build()
