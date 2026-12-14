"""Chinese group-meeting deck for the completed 8,995-paper SI."""

from __future__ import annotations

import shutil
from pathlib import Path

from lxml import etree
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

ROOT = Path(r"F:\cursor_project\cursor_project\Matterchat")
SI = ROOT / "output" / "si"
OUT = ROOT / "output" / "ppt"
ASSETS = OUT / "assets" / "figures"

SW, SH = 12192000, 6858000
L = Inches(0.52)
RIGHT = SW - Inches(0.52)
W = RIGHT - L

INK = "1A1A1A"
MUTED = "5C6770"
BLUE = "1F4E79"
PALE = "E8EEF4"
GOLD = "8A5A12"
LINE = "D0D5DD"
WHITE = "FFFFFF"

A_NS = "http://schemas.openxmlformats.org/drawingml/2006/main"


def rgb(value: str) -> RGBColor:
    return RGBColor.from_string(value)


def style_run(run, size: float, bold: bool = False, color: str = INK) -> None:
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = rgb(color)
    run.font.name = "Arial"
    rpr = run._r.get_or_add_rPr()
    rfonts = rpr.find(qn("a:rFonts"))
    if rfonts is None:
        rfonts = etree.SubElement(rpr, qn("a:rFonts"))
    rfonts.set("ascii", "Arial")
    rfonts.set("hAnsi", "Arial")
    rfonts.set("cs", "Arial")
    rfonts.set("ea", "Microsoft YaHei")


def add_text(slide, left, top, width, height, paragraphs, align="left", anchor="top"):
    box = slide.shapes.add_textbox(left, top, width, height)
    tf = box.text_frame
    tf.word_wrap = True
    tf.auto_size = None
    tf.margin_left = Emu(0)
    tf.margin_right = Emu(0)
    tf.margin_top = Emu(0)
    tf.margin_bottom = Emu(0)
    tf._txBody.bodyPr.set("anchor", {"top": "t", "middle": "ctr", "bottom": "b"}[anchor])
    align_map = {"left": PP_ALIGN.LEFT, "center": PP_ALIGN.CENTER, "right": PP_ALIGN.RIGHT}
    for index, item in enumerate(paragraphs):
        para = tf.paragraphs[0] if index == 0 else tf.add_paragraph()
        para.alignment = align_map[item.get("align", align)]
        para.space_before = Pt(item.get("before", 0))
        para.space_after = Pt(item.get("after", 0))
        run = para.add_run()
        run.text = item["text"]
        style_run(run, item.get("size", 16), item.get("bold", False), item.get("color", INK))
    return box


def add_notes(slide, text: str) -> None:
    slide.notes_slide.notes_text_frame.text = text


def blank(prs):
    return prs.slides.add_slide(prs.slide_layouts[6])


def rule(slide, left, top, width, color=LINE):
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, left, top, width, Emu(9525))
    shape.fill.solid()
    shape.fill.fore_color.rgb = rgb(color)
    shape.line.fill.background()
    return shape


def vrule(slide, left, top, height, color=LINE):
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, left, top, Emu(9525), height)
    shape.fill.solid()
    shape.fill.fore_color.rgb = rgb(color)
    shape.line.fill.background()
    return shape


def hline(slide, x1, y, x2, color=BLUE, width_pt=1.25):
    line = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, x1, y, x2, y)
    line.line.color.rgb = rgb(color)
    line.line.width = Pt(width_pt)
    return line


def title(slide, text: str):
    add_text(
        slide,
        L,
        Inches(0.28),
        W,
        Inches(0.58),
        [{"text": text, "size": 26, "bold": True}],
        anchor="middle",
    )
    rule(slide, L, Inches(0.96), W, BLUE)


def footer(slide, source: str):
    add_text(
        slide,
        L,
        Inches(7.12),
        Inches(7.4),
        Inches(0.28),
        [{"text": "补充信息 · 8,995 篇已完成实验", "size": 11, "color": MUTED}],
        anchor="middle",
    )
    add_text(
        slide,
        Inches(8.1),
        Inches(7.12),
        Inches(4.71),
        Inches(0.28),
        [{"text": source, "size": 11, "color": MUTED, "align": "right"}],
        anchor="middle",
    )


def set_cell_border(cell, color="D0D5DD"):
    tc = cell._tc
    tcpr = tc.get_or_add_tcPr()
    for edge in ("lnL", "lnR", "lnT", "lnB"):
        for old in tcpr.findall(qn(f"a:{edge}")):
            tcpr.remove(old)
        node = etree.fromstring(
            f'<a:{edge} xmlns:a="{A_NS}" w="6350" cap="flat" cmpd="sng" algn="ctr">'
            f'<a:solidFill><a:srgbClr val="{color}"/></a:solidFill>'
            f'<a:prstDash val="solid"/></a:{edge}>'
        )
        tcpr.append(node)


def write_cell(cell, text, size=13, bold=False, color=INK, fill=WHITE, align="left"):
    cell.text = ""
    cell.fill.solid()
    cell.fill.fore_color.rgb = rgb(fill)
    cell.vertical_anchor = MSO_ANCHOR.MIDDLE
    cell.margin_left = Inches(0.08)
    cell.margin_right = Inches(0.06)
    cell.margin_top = Inches(0.02)
    cell.margin_bottom = Inches(0.02)
    para = cell.text_frame.paragraphs[0]
    para.alignment = {"left": PP_ALIGN.LEFT, "center": PP_ALIGN.CENTER, "right": PP_ALIGN.RIGHT}[align]
    run = para.add_run()
    run.text = text
    style_run(run, size, bold, color)
    cell.text_frame.word_wrap = True
    set_cell_border(cell)


def copy_assets() -> dict[str, Path]:
    ASSETS.mkdir(parents=True, exist_ok=True)
    mapping = {
        "fig5_dataset.png": "fig_si_dataset.png",
        "fig6_qlora.png": "fig_si_qlora.png",
        "fig1_graph.png": "fig_si_graph.png",
        "fig2_test_auc.png": "fig_si_test_auc.png",
    }
    out = {}
    for dest, src in mapping.items():
        target = ASSETS / dest
        shutil.copyfile(SI / src, target)
        out[dest] = target
    return out


def slide_cover(prs):
    slide = blank(prs)
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(0.16), SH)
    bar.fill.solid()
    bar.fill.fore_color.rgb = rgb(BLUE)
    bar.line.fill.background()
    add_text(
        slide,
        Inches(0.72),
        Inches(1.55),
        Inches(11.5),
        Inches(0.36),
        [{"text": "补充信息  ·  组会汇报", "size": 14, "color": BLUE}],
    )
    add_text(
        slide,
        Inches(0.72),
        Inches(2.05),
        Inches(11.8),
        Inches(1.35),
        [{"text": "用大语言模型和概念图\n预测高熵材料中的新概念组合", "size": 34, "bold": True}],
    )
    add_text(
        slide,
        Inches(0.72),
        Inches(3.65),
        Inches(11.2),
        Inches(0.85),
        [{"text": "Qwen2.5-3B 在官方 200 条上做一次 QLoRA，抽出 8,995 篇高熵摘要的概念，再按三年时间窗做链路预测。", "size": 18, "color": MUTED}],
    )
    rule(slide, Inches(0.72), Inches(4.75), Inches(2.4), BLUE)
    add_text(
        slide,
        Inches(0.72),
        Inches(5.05),
        Inches(11.2),
        Inches(0.9),
        [
            {"text": "已完成运行：he8995llama（修订前清洗）与 he8995clean（修订后清洗）", "size": 15},
            {"text": "普通陶瓷库和普通气凝胶库的标注不在这组图、表和 AUC 里", "size": 15, "before": 6, "color": MUTED},
        ],
    )
    add_notes(
        slide,
        "今天只讲已经做完的 8,995 篇高熵文献。概念来自本地 Qwen2.5-3B-Instruct 的一次 QLoRA，清洗后建成概念图，用 MatSciBERT 编码，再用多层感知机做时间链路预测。"
        "he8995llama 是修订前标签，he8995clean 是修订后标签。后来补进的普通陶瓷和普通气凝胶还没进这些模型。",
    )


def slide_scope(prs):
    slide = blank(prs)
    title(slide, "8,995 篇摘要不能再逐篇人工标注")
    add_text(
        slide,
        L,
        Inches(1.25),
        W,
        Inches(1.15),
        [{"text": "8,995", "size": 60, "bold": True, "color": BLUE}],
    )
    add_text(
        slide,
        L,
        Inches(2.45),
        W,
        Inches(0.4),
        [{"text": "这是链路预测实际使用的高熵文献数，与标签文件一一对应。", "size": 16, "color": MUTED}],
    )
    rule(slide, L, Inches(3.05), Inches(2.2), LINE)
    add_text(
        slide,
        L,
        Inches(3.35),
        W,
        Inches(3.3),
        [
            {"text": "官方训练集 train_xxl 只有 200 条已标注摘要。", "size": 20},
            {"text": "同一篇里的近重复概念会互相连边，链路预测会因此变容易。", "size": 20, "before": 14},
            {"text": "本组结果只覆盖这 8,995 篇。后来补入的库不在第 2–3 节的模型里。", "size": 20, "before": 14},
        ],
    )
    footer(slide, "补充信息第 1、4 节")
    add_notes(
        slide,
        "人工标注停在官方的 200 条。8,995 篇是模型抽的，再经清洗进入图。近重复主要是 spectrum 和 spectra 这一类写法，它们会在同一篇摘要里连边。"
        "年份构成：2020 年及以前 1,820 篇，2021–2023 年 2,232 篇，2024 年及以后 4,943 篇。8,898 篇有 DOI。",
    )


def slide_flow(prs):
    slide = blank(prs)
    title(slide, "一次微调之后，建图并做时间链路预测")
    stages = [
        ("1", "官方 200 条", "QLoRA 微调 Qwen2.5-3B"),
        ("2", "8,995 篇摘要", "抽取概念，再修订清洗"),
        ("3", "概念两两连边", "MatSciBERT 编成 768 维"),
        ("4", "三年时间窗", "MLP 预测新出现的共现"),
    ]
    top = Inches(2.35)
    centers = [Inches(1.87), Inches(4.94), Inches(8.02), Inches(11.09)]
    hline(slide, centers[0], top + Inches(0.21), centers[-1], BLUE, 1.5)
    for (num, head, body), center in zip(stages, centers):
        x = center - Inches(0.21)
        circ = slide.shapes.add_shape(MSO_SHAPE.OVAL, x, top, Inches(0.42), Inches(0.42))
        circ.fill.solid()
        circ.fill.fore_color.rgb = rgb(BLUE)
        circ.line.fill.background()
        add_text(
            slide,
            x,
            top,
            Inches(0.42),
            Inches(0.42),
            [{"text": num, "size": 14, "bold": True, "color": WHITE, "align": "center"}],
            align="center",
            anchor="middle",
        )
        add_text(
            slide,
            center - Inches(1.35),
            Inches(3.05),
            Inches(2.7),
            Inches(1.15),
            [
                {"text": head, "size": 18, "bold": True, "align": "center"},
                {"text": body, "size": 14, "color": MUTED, "align": "center", "before": 6},
            ],
            align="center",
        )
    add_text(
        slide,
        L,
        Inches(5.15),
        W,
        Inches(1.45),
        [
            {"text": "高熵文献没有用来重新训练这个 3B。修订清洗只改已经生成的标签。", "size": 16},
            {"text": "两个 3B 运行共用同一个多层感知机，差别只在标签和由此建成的图。", "size": 16, "before": 8},
        ],
    )
    footer(slide, "补充信息第 1、5、6 节")
    add_notes(
        slide,
        "训练文本是 <s> 加摘要，加 #KEYWORDS#，加概念列表，再加 </s>。因果语言模型的标签等于输入 token。"
        "QLoRA：4-bit NF4，双重量化，秩 16，lora_alpha 32，dropout 0.05，适配器在 q_proj、k_proj、v_proj、o_proj。"
        "4 个 epoch，学习率 5×10⁻⁴，最大长度 1,024，批大小 1，梯度累积 8，种子 42。推理贪心解码，最多 128 个新 token。"
        "MLP 输入是两个 768 维向量拼接。层宽 [1536, 1024, 819, 10, 1]，ReLU，dropout 0.1，Adam 学习率 1×10⁻³，每 40 轮乘 0.95，批大小 1,000，批内正样本比例 0.3，200 轮，种子 42。",
    )


def slide_dataset(prs, path: Path):
    slide = blank(prs)
    title(slide, "建模只用合并后的这 8,995 篇")
    pic_h = Inches(5.05)
    pic_w = int(pic_h * 1245 / 626)
    left = int((SW - pic_w) / 2)
    slide.shapes.add_picture(str(path), left, Inches(1.15), pic_w, pic_h)
    add_text(
        slide,
        L,
        Inches(6.38),
        W,
        Inches(0.52),
        [{"text": "≤2020 年 1,820 篇  ·  2021–2023 年 2,232 篇  ·  ≥2024 年 4,943 篇  ·  有 DOI 的 8,898 篇", "size": 15, "align": "center"}],
        align="center",
    )
    footer(slide, "整理自补充图 5")
    add_notes(
        slide,
        "快照文件是 high-entropy.works.he8995clean.csv。OpenAlex 的 W 标识 6,791 篇，Web of Science 2,102 篇，其余 102 篇。"
        "每个标识保留一行，而且这一行已经有概念标签。后来补的 2020 年以前缺摘要论文、高熵陶瓷和气凝胶，以及普通陶瓷和普通气凝胶，有的还没有 3B 标签，不在这张表里。",
    )


def slide_qlora(prs, path: Path):
    slide = blank(prs)
    title(slide, "3B 只在官方 200 条上微调一次")
    pic_h = Inches(4.35)
    pic_w = int(pic_h * 1453 / 572)
    left = int((SW - pic_w) / 2)
    slide.shapes.add_picture(str(path), left, Inches(1.22), pic_w, pic_h)
    add_text(
        slide,
        L,
        Inches(5.75),
        W,
        Inches(0.95),
        [
            {"text": "适配器只加载这份 QLoRA。对 8,995 篇高熵摘要生成概念时不更新权重。", "size": 16},
            {"text": "修订清洗改的是标签字符串。它没有形成新的人工纠错集，也没有再微调 3B。", "size": 16, "before": 6},
        ],
    )
    footer(slide, "整理自补充图 6")
    add_notes(
        slide,
        "左列是官方 train_xxl，不是我们自己新标的 200 篇。基座是 Qwen2.5-3B-Instruct 的本地快照。"
        "原文 Fig. 1 有人工纠错后再用扩充集重新微调基座的回路。我们的修订清洗没有走那一圈。"
        "原始输出平均每篇 15.62 个概念，没有空标签。清洗后平均 13.09 个，仍然没有空标签。",
    )


def slide_clean(prs):
    slide = blank(prs)
    title(slide, "修订清洗去掉近重复后，边少了 40,625 条")
    add_text(slide, L, Inches(1.25), Inches(5.3), Inches(0.36), [{"text": "he8995llama  ·  修订前", "size": 14, "color": MUTED}])
    add_text(slide, Inches(7.15), Inches(1.25), Inches(5.4), Inches(0.36), [{"text": "he8995clean  ·  修订后", "size": 14, "color": MUTED}])
    add_text(slide, L, Inches(1.7), Inches(5.3), Inches(2.5), [
        {"text": "15.62", "size": 40, "bold": True, "color": BLUE},
        {"text": "平均概念 / 篇", "size": 14, "color": MUTED, "before": 2},
        {"text": "3,395 个节点    202,054 条边", "size": 16, "before": 12},
    ])
    add_text(slide, Inches(7.15), Inches(1.7), Inches(5.4), Inches(2.5), [
        {"text": "13.09", "size": 40, "bold": True, "color": GOLD},
        {"text": "平均概念 / 篇", "size": 14, "color": MUTED, "before": 2},
        {"text": "3,107 个节点    161,429 条边", "size": 16, "before": 12},
    ])
    vrule(slide, Inches(6.62), Inches(1.35), Inches(2.85))
    add_text(
        slide,
        L,
        Inches(4.55),
        W,
        Inches(2.2),
        [
            {"text": "40 篇抽检描述的是修订前的清洗，不能当作现行标签的质量。", "size": 16, "bold": True},
            {"text": "A 21 篇（52.5%）  ·  B 16 篇（40%）  ·  C 3 篇（7.5%）  ·  A 与 B 合计 92.5%", "size": 16, "before": 8},
            {"text": "旧规则会把 analysis、synthesis 切成残片，也会留下近义重复。修订规则针对的是这两类输出。", "size": 15, "color": MUTED, "before": 8},
        ],
    )
    footer(slide, "补充信息第 1–2 节")
    add_notes(
        slide,
        "清洗规则：小写，连字符改空格，去标点。只有末词落在明确的复数表里才改单数，不删任意词尾 s。"
        "丢掉单独的泛词，也丢掉 ate、bia、mechan、analysi、synthesi 这类残片。短词只保留元素、缩写、化学式、长度至少 4 的词，以及 x、ray、ion、gas、sol、gel、arc。"
        "同一篇里，较短标签如果按词序包含在较长标签里，或只有一个词差在 s、es、ed、ing、ly、er、al 或相似度达到 0.80，就保留较长的那条。合并后每篇最多 20 条。"
        "抽检种子 40，按年分层：2020 年及以前 14 篇，2021–2023 年 14 篇，2024 年及以后 12 篇。三个 C 档是 W2022476018、W2999252725、W3016987347。2021 年及以后的抽中论文没有 C 档。"
        "节点少 288 个。单词 aerogel 不能进图。修订后图里，概念名包含 aerogel 的节点只有 high entropy alloy aerogel。",
    )


def slide_graph(prs, path: Path):
    slide = blank(prs)
    title(slide, "高度数节点约占一半边端点，2023 年后持平")
    pic_h = Inches(5.05)
    pic_w = int(pic_h * 2158 / 945)
    left = int((SW - pic_w) / 2)
    slide.shapes.add_picture(str(path), left, Inches(1.18), pic_w, pic_h)
    add_text(
        slide,
        L,
        Inches(6.40),
        W,
        Inches(0.5),
        [{"text": "前 10% 节点所占边端点：2016 年 38.5%，2020 年 48.4%，2023 年 52.2%，2025 年 52.1%。", "size": 14}],
    )
    footer(slide, "整理自补充图 1")
    add_notes(
        slide,
        "同一篇摘要里、通过词频和词数过滤的概念两两相连，边的时间是发表日。概念最低出现 5 次，词数 2 到 8，去掉独立数字和非 ASCII，字符串短于 5 的不进图。"
        "最常见的度数是 28，有 62 个节点。最低度数是 2，例如 SrFeO3。最高度数是 high entropy alloy 的 6,176。出现次数最多的是 high entropy oxide，1,078 次，度数 6,158。"
        "2018 年的前 10% 是 41.9%。集中度升到 2023 年之后，和 2025 年的曲线基本重合。度数是多重图的关联边数。",
    )


def slide_neighbors(prs):
    slide = blank(prs)
    title(slide, "氧化物的近邻很宽，涂层和衍射的近邻具体")
    add_text(
        slide,
        L,
        Inches(1.25),
        Inches(4.7),
        Inches(4.6),
        [
            {"text": "0.636", "size": 48, "bold": True, "color": BLUE},
            {"text": "在图概念能在摘要里按子串找到", "size": 15, "color": MUTED, "before": 4},
            {"text": "28,106 / 44,181 次", "size": 18, "bold": True, "before": 16},
            {"text": "481 篇的在图概念全部对不上，这些概念用的是摘要平均向量。", "size": 15, "before": 10},
            {"text": "这张近邻表描述向量空间，不是材料推荐排序。", "size": 15, "color": MUTED, "before": 14},
        ],
    )
    rows = [
        ("查询概念", "最近邻", "距离"),
        ("high entropy oxide", "high entropy material", "1.355"),
        ("thermal barrier coating", "thermal barrier coating material", "2.383"),
        ("spark plasma sintering", "reactive spark plasma sintering", "4.933"),
        ("x ray diffraction", "energy dispersive x ray spectroscopy", "0.864"),
    ]
    table_w = Inches(7.35)
    table = slide.shapes.add_table(5, 3, Inches(5.45), Inches(1.85), table_w, Inches(3.15)).table
    table.columns[0].width = Inches(2.55)
    table.columns[1].width = Inches(3.85)
    table.columns[2].width = Inches(0.95)
    for r, row in enumerate(rows):
        for c, value in enumerate(row):
            header = r == 0
            write_cell(
                table.cell(r, c),
                value,
                size=12 if not header else 12,
                bold=header or c == 2,
                color=WHITE if header else INK,
                fill=BLUE if header else (PALE if r % 2 == 0 else WHITE),
                align="right" if c == 2 and r else "left",
            )
        table.rows[r].height = Inches(0.63)
    footer(slide, "整理自补充表 2")
    add_notes(
        slide,
        "向量是 MatSciBERT，模型名 m3rg-iitd/matscibert，768 维。摘要按 510 个 token 切段，去掉 CLS 和 SEP。概念字符串能在小写摘要里找到时，取对应 token 的平均，否则取整段摘要 token 的平均。"
        "high entropy oxide 的后四个近邻是 electrochemical property 1.407、density functional theory calculation 1.418、metal element 1.422、physicochemical property 1.448。"
        "spark plasma sintering 的下一个近邻已经跳到 pressureless sintering 8.767。thermal barrier coating 和 x ray diffraction 的近邻是各自的具体变体。"
        "pyrochlore、fluorite 和单独的 aerogel 不是图中的节点，所以没有近邻。AUC 从 0.728 降到 0.661，不能归到子串更对不上摘要。",
    )


def slide_split(prs):
    slide = blank(prs)
    title(slide, "正样本是三年窗口里新出现的概念对")
    add_text(
        slide,
        L,
        Inches(1.2),
        W,
        Inches(0.4),
        [{"text": "负样本是两个时间点都还没有边的概念对。测试集不对正样本过采样。", "size": 16, "color": MUTED}],
    )
    y = Inches(2.35)
    hline(slide, Inches(1.15), y, Inches(12.15), BLUE, 1.75)
    ticks = [
        (Inches(1.15), "2020 年底", "训练窗起点"),
        (Inches(6.65), "2023 年底", "训练窗终点"),
        (Inches(12.15), "2026 年底", "测试标签"),
    ]
    for x, year, role in ticks:
        dot = slide.shapes.add_shape(MSO_SHAPE.OVAL, x - Inches(0.09), y - Inches(0.09), Inches(0.18), Inches(0.18))
        dot.fill.solid()
        dot.fill.fore_color.rgb = rgb(BLUE)
        dot.line.fill.background()
        add_text(slide, x - Inches(1.15), Inches(2.65), Inches(2.3), Inches(0.7), [
            {"text": year, "size": 16, "bold": True, "align": "center"},
            {"text": role, "size": 12, "color": MUTED, "align": "center", "before": 2},
        ], align="center")
    add_text(slide, Inches(1.7), Inches(1.75), Inches(3.6), Inches(0.4), [{"text": "训练正样本在此出现", "size": 14, "color": BLUE, "align": "center"}], align="center")
    add_text(slide, Inches(7.5), Inches(1.75), Inches(3.6), Inches(0.4), [{"text": "测试看此间是否相连", "size": 14, "color": BLUE, "align": "center"}], align="center")
    add_text(
        slide,
        L,
        Inches(3.7),
        W,
        Inches(2.9),
        [
            {"text": "he8995clean", "size": 14, "color": MUTED},
            {"text": "训练加验证先放入全部正样本，再补负样本到 45,000 对，然后 80/20 切开。", "size": 16, "before": 4},
            {"text": "正样本 19,006 / 45,000（42.2%）。测试 75 / 5,000（1.50%）。", "size": 18, "bold": True, "before": 8},
            {"text": "修订前 he8995llama 的正样本是 22,887 / 45,000（50.9%），测试 59 / 5,000（1.18%）。", "size": 15, "color": MUTED, "before": 8},
        ],
    )
    footer(slide, "补充信息第 3、6 节")
    add_notes(
        slide,
        "get_until_year 含当年 12 月 31 日。训练集 year_start 是 2020，跨度 3 年，所以正样本是 2020 年底未连接、2023 年底已连接。"
        "测试集 year_start 是 2023，从当时度数至少为 1 的节点里随机抽 5,000 对，标签是 2026 年底是否相连。"
        "he8995clean 的切分：训练 36,000 对、其中正样本 15,256；验证 9,000 对、其中正样本 3,750。二者之和就是 19,006 / 45,000。"
        "五个运行的时间窗相同，测试对数量和正样本比例不同。AUC 可以并列看，阈值之后的真正例个数不能直接比。",
    )


def slide_table(prs):
    slide = blank(prs)
    title(slide, "五个运行各自的测试 ROC-AUC")
    rows = [
        ("运行", "概念来源", "训练正样本", "测试正样本", "测试 ROC-AUC"),
        ("he6868", "较早的 RAKE 子集", "27,820 / 70,000", "50 / 10,000", "0.675"),
        ("he8995", "RAKE", "35,244 / 90,000", "63 / 15,000", "0.685"),
        ("he8995c", "清洗后的 RAKE", "37,086 / 90,000", "161 / 15,000", "0.696"),
        ("he8995llama", "3B，修订前清洗", "22,887 / 45,000", "59 / 5,000", "0.728"),
        ("he8995clean", "3B，修订后清洗", "19,006 / 45,000", "75 / 5,000", "0.661"),
    ]
    table = slide.shapes.add_table(6, 5, L, Inches(1.28), W, Inches(4.2)).table
    widths = [Inches(2.15), Inches(2.7), Inches(2.7), Inches(2.55), Inches(2.13)]
    for index, width in enumerate(widths):
        table.columns[index].width = width
    for r, row in enumerate(rows):
        last = r == 5
        for c, value in enumerate(row):
            write_cell(
                table.cell(r, c),
                value,
                size=13,
                bold=r == 0 or last or c == 4,
                color=WHITE if r == 0 else INK,
                fill=BLUE if r == 0 else ("F4E6D4" if last else WHITE),
                align="right" if c >= 2 and r else "left",
            )
        table.rows[r].height = Inches(0.7)
    add_text(
        slide,
        L,
        Inches(5.7),
        W,
        Inches(1.15),
        [
            {"text": "RAKE 三行不是 3B。各行的测试对数量不同，只把 AUC 并列，不把阈值后的真正例个数并列。", "size": 14},
            {"text": "原文全库 mixture 的测试 AUC 约 0.94。本表是高熵子集上的另一套概念和另一套测试对。", "size": 14, "before": 6},
        ],
    )
    footer(slide, "整理自补充表 3")
    add_notes(
        slide,
        "前四行的 AUC 是已保存最优检查点在各自测试对上重新计算的 ROC-AUC。he8995clean 的 0.661 是训练日志里同一测试函数给出的 0.6608，表里保留三位小数。"
        "训练正样本是训练集与验证集中的正样本之和。RAKE 三行的分母是该运行实际生成的训练加验证样本数。"
        "不要把 0.728 或 0.661 说成复现或超过了原文约 0.94 的全库 mixture。",
    )


def slide_auc(prs, path: Path):
    slide = blank(prs)
    title(slide, "修订后的测试峰值是 0.661，在第 120 轮")
    pic_h = Inches(5.15)
    pic_w = int(pic_h * 1047 / 945)
    slide.shapes.add_picture(str(path), L, Inches(1.2), pic_w, pic_h)
    rail = L + pic_w + Inches(0.32)
    rail_w = RIGHT - rail
    add_text(slide, rail, Inches(1.35), rail_w, Inches(1.7), [
        {"text": "0.728", "size": 36, "bold": True, "color": BLUE},
        {"text": "修订前  ·  第 130 轮", "size": 14, "color": MUTED, "before": 2},
    ])
    add_text(slide, rail, Inches(3.2), rail_w, Inches(1.7), [
        {"text": "0.661", "size": 36, "bold": True, "color": GOLD},
        {"text": "修订后  ·  第 120 轮", "size": 14, "color": MUTED, "before": 2},
    ])
    add_text(slide, rail, Inches(5.05), rail_w, Inches(1.7), [
        {"text": "阈值 0.5 时，修订后精确率 0.0229，召回率 0.560。", "size": 14},
        {"text": "检查点是 20 次测试观察里的最大值。", "size": 14, "before": 6},
    ])
    footer(slide, "整理自补充图 2")
    add_notes(
        slide,
        "训练脚本每 10 个 epoch 在这 5,000 个测试对上计算 ROC-AUC，并按最高值保留 model.pt。所以 0.728 和 0.661 比只做一次锁定评估乐观。"
        "修订前第 200 轮是 0.7091。修订后第 60 轮是 0.6603，峰值附近较平，第 200 轮降到 0.6254。继续训练没有抬高峰值。"
        "修订前第 130 轮、阈值 0.5：TP 34，FP 1,202，FN 25，TN 3,739，精确率 0.0275，召回率 0.576。"
        "修订后第 120 轮：TP 42，FP 1,789，FN 33，TN 3,136，精确率 0.0229，召回率 0.560。"
        "测试正样本大约只占 1% 到 1.5%，所以 0.5 阈值下的精确率停在 0.03 附近。75 个正样本下，大约 0.02 的 AUC 起伏可以来自抽样。"
        "0.067 的下降与图变小、近重复边被去掉同时发生。子串命中率是 0.636，下降不能归到概念更对不上摘要字面。",
    )


def slide_bounds(prs):
    slide = blank(prs)
    title(slide, "0.661 只属于这 8,995 篇上的修订后模型")
    items = [
        ("01", "和原文全库约 0.94 不是同一任务", "高熵子集、另一套概念、另一套测试对。不能写成复现或超越。"),
        ("02", "40 篇 A/B/C 是修订前的抽检", "现行 he8995clean 标签没有这组人工比例。"),
        ("03", "普通陶瓷库和普通气凝胶库还没进模型", "那些行里有的还没有 3B 标签。"),
        ("04", "化学式切分会失败", "W4409048836 里的 PtRuRhPdIr 被拆成 pt ruth rh pd ir。"),
    ]
    tops = [Inches(1.22), Inches(2.62), Inches(4.02), Inches(5.42)]
    for (num, head, body), top in zip(items, tops):
        add_text(slide, L, top, Inches(0.7), Inches(0.4), [{"text": num, "size": 16, "bold": True, "color": BLUE}])
        add_text(slide, Inches(1.35), top, Inches(11.2), Inches(1.15), [
            {"text": head, "size": 18, "bold": True},
            {"text": body, "size": 15, "color": MUTED, "before": 3},
        ])
    footer(slide, "补充信息开篇与第 1、4 节")
    add_notes(
        slide,
        "原文补充信息里的专家访谈、报告生成和 Science4Cast 对照，这份材料里没有。"
        "保存的检查点在测试集上看了 20 次，取最大值，比锁定一次评估乐观。"
        "W4416663409 的陶瓷气凝胶保留了热导率和烧蚀相关概念，但单独的 aerogel 不是图节点，这篇里的陶瓷气凝胶短语也没达到 5 次出现。",
    )


def slide_close(prs):
    slide = blank(prs)
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(0.16), SH)
    bar.fill.solid()
    bar.fill.fore_color.rgb = rgb(BLUE)
    bar.line.fill.background()
    add_text(
        slide,
        Inches(0.72),
        Inches(1.85),
        Inches(11.8),
        Inches(0.4),
        [{"text": "已完成的 8,995 篇", "size": 16, "color": BLUE}],
    )
    add_text(
        slide,
        Inches(0.72),
        Inches(2.4),
        Inches(11.8),
        Inches(1.8),
        [{"text": "修订清洗后的测试\nROC-AUC 是 0.661", "size": 36, "bold": True}],
    )
    rule(slide, Inches(0.72), Inches(4.55), Inches(2.4), BLUE)
    add_text(
        slide,
        Inches(0.72),
        Inches(4.85),
        Inches(11.5),
        Inches(1.4),
        [
            {"text": "官方 200 条，一次 QLoRA。", "size": 18},
            {"text": "修订后的图有 3,107 个节点、161,429 条边。", "size": 18, "before": 6},
            {"text": "测试正样本 75 / 5,000。检查点取了 20 次测试观察的最大值。", "size": 18, "before": 6},
        ],
    )
    add_notes(
        slide,
        "收束时把三件事说全：数据是这 8,995 篇，模型是一次微调的 3B 加修订后的清洗，分数是测试 ROC-AUC 0.661，而且这个检查点在测试集上选过。"
        "如果被问到为什么比修订前的 0.728 低，就说近重复边被去掉了，图更小，正样本也更少。",
    )


def main():
    assets = copy_assets()
    prs = Presentation()
    prs.slide_width = SW
    prs.slide_height = SH
    prs.core_properties.title = "用大语言模型和概念图预测高熵材料中的新概念组合"
    prs.core_properties.subject = "8,995 篇高熵文献补充信息汇报"
    slide_cover(prs)
    slide_scope(prs)
    slide_flow(prs)
    slide_dataset(prs, assets["fig5_dataset.png"])
    slide_qlora(prs, assets["fig6_qlora.png"])
    slide_clean(prs)
    slide_graph(prs, assets["fig1_graph.png"])
    slide_neighbors(prs, )
    slide_split(prs)
    slide_table(prs)
    slide_auc(prs, assets["fig2_test_auc.png"])
    slide_bounds(prs)
    slide_close(prs)
    target = OUT / "final_presentation_cn.pptx"
    prs.save(target)
    check = Presentation(str(target))
    notes = sum(1 for slide in check.slides if slide.has_notes_slide and slide.notes_slide.notes_text_frame.text.strip())
    print(f"slides {len(check.slides)} notes {notes} file {target}")


if __name__ == "__main__":
    main()
