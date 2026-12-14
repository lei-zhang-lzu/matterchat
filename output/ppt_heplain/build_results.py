"""Chinese results deck for the completed heplain run."""
from __future__ import annotations

import shutil
from pathlib import Path

from lxml import etree
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

ROOT = Path(r"F:\cursor_project\cursor_project\Matterchat")
FIG = ROOT / "output" / "figures" / "paper_style"
SI = ROOT / "output" / "si"
OUT = ROOT / "output" / "ppt_heplain"
ASSETS = OUT / "assets" / "figures"

SW, SH = 12192000, 6858000
L = Inches(0.48)
RIGHT = SW - Inches(0.48)
W = RIGHT - L

INK = "1A1A1A"
MUTED = "5C6770"
BLUE = "1F4E79"
PALE = "E8EEF4"
LINE = "D0D5DD"
WHITE = "FFFFFF"
A_NS = "http://schemas.openxmlformats.org/drawingml/2006/main"


def rgb(value: str) -> RGBColor:
    return RGBColor.from_string(value)


def style_run(run, size, bold=False, color=INK):
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = rgb(color)
    run.font.name = "Arial"
    rpr = run._r.get_or_add_rPr()
    rfonts = rpr.find(qn("a:rFonts"))
    if rfonts is None:
        rfonts = etree.SubElement(rpr, qn("a:rFonts"))
    for attr in ("ascii", "hAnsi", "cs"):
        rfonts.set(attr, "Arial")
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
        style_run(run, item.get("size", 15), item.get("bold", False), item.get("color", INK))
    return box


def notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text


def blank(prs):
    return prs.slides.add_slide(prs.slide_layouts[6])


def rule(slide, left, top, width):
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, left, top, width, Emu(9525))
    shape.fill.solid()
    shape.fill.fore_color.rgb = rgb(BLUE)
    shape.line.fill.background()


def title(slide, text):
    add_text(slide, L, Inches(0.22), W, Inches(0.62), [{"text": text, "size": 24, "bold": True}], anchor="middle")
    rule(slide, L, Inches(0.90), W)


def footer(slide, source):
    add_text(
        slide, L, Inches(7.14), Inches(6.2), Inches(0.26),
        [{"text": "heplain  ·  58,186 篇", "size": 11, "color": MUTED}], anchor="middle",
    )
    add_text(
        slide, Inches(6.8), Inches(7.14), Inches(5.9), Inches(0.26),
        [{"text": source, "size": 11, "color": MUTED, "align": "right"}], anchor="middle",
    )


def set_cell_border(cell):
    tcpr = cell._tc.get_or_add_tcPr()
    for edge in ("lnL", "lnR", "lnT", "lnB"):
        for old in tcpr.findall(qn(f"a:{edge}")):
            tcpr.remove(old)
        node = etree.fromstring(
            f'<a:{edge} xmlns:a="{A_NS}" w="6350" cap="flat" cmpd="sng" algn="ctr">'
            f'<a:solidFill><a:srgbClr val="D0D5DD"/></a:solidFill>'
            f'<a:prstDash val="solid"/></a:{edge}>'
        )
        tcpr.append(node)


def write_cell(cell, text, size=13, bold=False, fill=WHITE, align="left"):
    cell.text = ""
    cell.fill.solid()
    cell.fill.fore_color.rgb = rgb(fill)
    cell.vertical_anchor = MSO_ANCHOR.MIDDLE
    cell.margin_left = Inches(0.08)
    cell.margin_right = Inches(0.06)
    para = cell.text_frame.paragraphs[0]
    para.alignment = {"left": PP_ALIGN.LEFT, "center": PP_ALIGN.CENTER, "right": PP_ALIGN.RIGHT}[align]
    run = para.add_run()
    run.text = text
    style_run(run, size, bold, INK)
    cell.text_frame.word_wrap = True
    set_cell_border(cell)


def add_table(slide, left, top, width, height, rows, font=13):
    table = slide.shapes.add_table(len(rows), len(rows[0]), left, top, width, height).table
    for r, row in enumerate(rows):
        for c, value in enumerate(row):
            write_cell(
                table.cell(r, c),
                value,
                size=font,
                bold=(r == 0),
                fill=PALE if r == 0 else WHITE,
                align="left" if c == 0 else "right",
            )
    return table


def picture(slide, path, left, top, box_w, box_h):
    with Image.open(path) as im:
        iw, ih = im.size
    scale = min(box_w / iw, box_h / ih)
    w, h = int(iw * scale), int(ih * scale)
    slide.shapes.add_picture(str(path), left + (box_w - w) // 2, top + (box_h - h) // 2, w, h)


def copy_assets():
    ASSETS.mkdir(parents=True, exist_ok=True)
    names = {
        "roc": FIG / "fig_heplain_roc.png",
        "auc": SI / "fig_heplain_auc.png",
        "graph": SI / "fig_heplain_graph.png",
        "map": FIG / "fig_heplain_map.png",
        "hubs": FIG / "fig_heplain_hubs.png",
        "growth": FIG / "fig_heplain_growth.png",
        "clique": FIG / "fig_heplain_clique.png",
    }
    out = {}
    for key, src in names.items():
        dest = ASSETS / src.name
        shutil.copyfile(src, dest)
        out[key] = dest
    return out


def slide_cover(prs):
    slide = blank(prs)
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(0.14), SH)
    bar.fill.solid()
    bar.fill.fore_color.rgb = rgb(BLUE)
    bar.line.fill.background()
    add_text(slide, Inches(0.55), Inches(1.35), Inches(11.5), Inches(0.36),
             [{"text": "结果分析  ·  heplain", "size": 16, "color": BLUE, "bold": True}])
    add_text(slide, Inches(0.55), Inches(1.9), Inches(11.8), Inches(1.5),
             [{"text": "58,186 篇上的链路预测", "size": 36, "bold": True},
              {"text": "测试 ROC-AUC  0.720", "size": 36, "bold": True, "before": 6}])
    add_text(slide, Inches(0.55), Inches(4.0), Inches(11), Inches(1.1),
             [{"text": "17,269 个概念，1,146,497 条边。", "size": 18, "color": MUTED},
              {"text": "阈值 0.5 在 10 个正样本里找回 4 个。", "size": 18, "color": MUTED, "before": 4}])
    add_text(slide, Inches(0.55), Inches(6.5), Inches(11), Inches(0.4),
             [{"text": "Qwen2.5-3B-Instruct 的 QLoRA 没有用这批文献重新训练。", "size": 14, "color": MUTED}])
    notes(slide, "开场只报这一次运行。0.720 是第 70 轮、5,000 个测试对上的 ROC-AUC。不要把它说成超过 8,995 篇子集或原文全库。")


def slide_design(prs):
    slide = blank(prs)
    title(slide, "测试看的是三年后会不会连上")
    add_text(slide, L, Inches(1.15), W, Inches(0.7),
             [{"text": "正样本在起始年末还没有边，三年后的年末已经有边。测试不对正样本过采样。", "size": 16}])
    add_table(
        slide, L, Inches(2.15), W, Inches(2.3),
        [
            ["切分", "时间", "正样本", "样本数"],
            ["训练", "2020 年底未连接，2023 年底已连接", "153,616", "360,000"],
            ["验证", "同一批边，80/20 划出", "38,508", "90,000"],
            ["测试", "2023 年底未连接，2026 年底是否连接", "10", "5,000"],
        ],
        font=14,
    )
    add_text(slide, L, Inches(4.8), W, Inches(1.6),
             [{"text": "训练先放入全部 192,124 个正样本，再补负样本到 450,000。正样本占 42.7%。", "size": 16},
              {"text": "每个 epoch 只抽 1,000 对，不是把 36 万对都过一遍。", "size": 16, "before": 8}])
    footer(slide, "切分来自 create_data 与重建后的 data.pkl")
    notes(slide, "45,000 的旧上限装不下 192,124 个正样本，训练标签会变成全正，所以上限改成 450,000。测试集保持原来抽到的 5,000 对，正样本 10 个。")


def slide_roc(prs, fig):
    slide = blank(prs)
    title(slide, "阈值 0.5 只找回 4 条新边")
    picture(slide, fig, L, Inches(1.05), W, Inches(5.55))
    footer(slide, "改绘自原文 Fig. 3 的版式  ·  数据是 heplain")
    notes(slide, "a 是全部 5,000 对，AUC 0.720。小图是假阳性率 0.05 以内，曲线在 0.012 时真阳性率已经到 0.3。圆点是阈值 0.5：TP 4，FP 796，FN 6，TN 4,194。精确率 0.005，召回率 0.400。b 是先前距离 2，c 是先前距离 3。")


def slide_distance(prs):
    slide = blank(prs)
    title(slide, "找回的 4 条边，先前距离都是 2")
    add_text(slide, L, Inches(1.15), W, Inches(0.7),
             [{"text": "先前距离是 2023 年底图上的最短路。测试对当时都还没有直接边，所以距离至少为 2。", "size": 16}])
    add_table(
        slide, L, Inches(2.15), W, Inches(2.4),
        [
            ["先前距离", "测试对", "正样本", "ROC-AUC", "阈值 0.5 找回"],
            ["2", "2,288", "8", "0.723", "4 / 8"],
            ["3", "2,645", "2", "0.555", "0 / 2"],
            ["≥ 4", "67", "0", "—", "—"],
        ],
        font=15,
    )
    add_text(slide, L, Inches(5.0), W, Inches(1.4),
             [{"text": "距离为 3 时曲线接近随机，阈值 0.5 一个正样本都没留下。", "size": 16},
              {"text": "距离至少为 4 的 67 对里没有正样本，所以没有单独的 ROC。", "size": 16, "before": 8}])
    footer(slide, "同一检查点，按 2023 年底最短路拆开")
    notes(slide, "先前距离用 2023 年 12 月 31 日及以前的边计算。8 个距离为 2 的正样本贡献了阈值 0.5 的全部 4 个真阳性。距离为 3 只有 2 个正样本，AUC 0.555 很不稳。")


def slide_epoch(prs, fig):
    slide = blank(prs)
    title(slide, "0.720 是 20 次观察里的最大值")
    picture(slide, fig, L, Inches(1.35), Inches(6.3), Inches(5.3))
    add_text(slide, Inches(7.15), Inches(1.8), Inches(5.5), Inches(4.2),
             [{"text": "每 10 个 epoch 在同一批测试对上记一次 ROC-AUC。", "size": 16},
              {"text": "第 70 轮 0.720，检查点留在这里。", "size": 16, "before": 12},
              {"text": "第 100 轮降到 0.615。", "size": 16, "before": 12},
              {"text": "第 200 轮是 0.716。", "size": 16, "before": 12}])
    footer(slide, "train-heplain.log  ·  成功的那一次训练")
    notes(slide, "日志里前面有两次没有跑完的启动，曲线只用 20:03 之后那 20 个点。因为每个 epoch 只抽一个批，而且每 10 轮才看一次测试集，0.720 比锁死的一次评估乐观一点。10 个正样本下，0.05 的起伏可以是几对边。")


def slide_map(prs, fig):
    slide = blank(prs)
    title(slide, "力学性能词和高熵氧化物分开")
    picture(slide, fig, L, Inches(1.05), W, Inches(5.7))
    footer(slide, "改绘自原文 Fig. 2 的格子标注  ·  这里是 t-SNE，不是 UMAP")
    notes(slide, "17,269 个在图概念的 2026 年 MatSciBERT 向量，先 PCA 到 50 维再 t-SNE。每个格子留度数最高、且不与已有标签挤在一起的概念。本机没有 UMAP，所以图上写的是 t-SNE。点的大小随度数增加。")


def slide_graph(prs, fig):
    slide = blank(prs)
    title(slide, "前 10% 的概念约占六成边端点")
    picture(slide, fig, L, Inches(1.08), W, Inches(5.55))
    footer(slide, "到 2025 年底，这一比例是 57.8%")
    notes(slide, "左图是度数分布，两轴都是对数。最常见的度数是 36。右图按年累积。度数最高的 10% 节点所占边端点：2016 年 52.3%，2018 年 55.3%，2020 年 57.9%，2023 年 58.3%，2025 年 57.8%。升到 2020 年附近后持平。")


def slide_hubs(prs, fig):
    slide = blank(prs)
    title(slide, "出现最多的是 mechanical property")
    picture(slide, fig, Inches(0.7), Inches(1.1), Inches(12.0), Inches(5.6))
    footer(slide, "出现次数是文献数，不是度数")
    notes(slide, "mechanical property 出现 3,616 次，度数也最高，26,173。后面是扫描电镜、Al2O3、X 射线衍射、SiC 和热导。high entropy alloy 是 1,108 次，high entropy oxide 是 1,091 次。单独的 aerogel 不是节点。")


def slide_growth(prs, fig):
    slide = blank(prs)
    title(slide, "2020 年后新文献多，新概念变慢")
    picture(slide, fig, Inches(1.3), Inches(1.15), Inches(10.6), Inches(5.5))
    footer(slide, "累计到 58,186 篇、17,269 个在图概念")
    notes(slide, "蓝线是文献表里发表年到该年为止的篇数。橙线是图里已经出现过的概念数，一条边的两个端点在该年及以前就算出现。2018 年之后文献陡增，概念数上升变缓，说明后来的摘要更多是在重复已经进图的概念。")


def slide_clique(prs, fig):
    slide = blank(prs)
    title(slide, "两篇摘要只共享 x ray diffraction")
    picture(slide, fig, Inches(1.6), Inches(1.05), Inches(10.0), Inches(5.65))
    footer(slide, "1987 与 2026 的记录  ·  虚线不是已有共现")
    notes(slide, "这是文献表里一对例子：1987 年记录 2f94712e… 和 2026 年记录 2a88d6bc…。进图概念的交集只有 x ray diffraction。实线是同一篇摘要里的共现。虚线连接两篇各自独有的概念，表示它们在这两篇里没有一起出现。这不是模型打分最高的推荐。")


def slide_bound(prs):
    slide = blank(prs)
    title(slide, "10 个正样本能支持的就到这里")
    add_text(slide, L, Inches(1.25), Inches(6.0), Inches(0.4),
             [{"text": "可以说", "size": 18, "bold": True, "color": BLUE}])
    add_text(slide, L, Inches(1.8), Inches(6.0), Inches(4.4),
             [{"text": "这 5,000 对上，第 70 轮的 ROC-AUC 是 0.720。", "size": 16},
              {"text": "阈值 0.5 找回的正样本都来自先前距离 2。", "size": 16, "before": 12},
              {"text": "图是枢纽结构，2020 年后集中度不再上升。", "size": 16, "before": 12}])
    add_text(slide, Inches(7.0), Inches(1.25), Inches(5.6), Inches(0.4),
             [{"text": "先分开说", "size": 18, "bold": True, "color": BLUE}])
    add_text(slide, Inches(7.0), Inches(1.8), Inches(5.6), Inches(4.6),
             [{"text": "8,995 篇子集另有 0.728 和 0.661。", "size": 16},
              {"text": "原文全库 mixture 约为 0.94。", "size": 16, "before": 12},
              {"text": "三次不是同一批测试对。", "size": 16, "before": 12},
              {"text": "这次没有训练 GNN。", "size": 16, "before": 12}])
    footer(slide, "检查点按测试集上 20 次观察的最大值保存")
    notes(slide, "结束时把三次评估分开。heplain 的 0.720 不能说成高于 0.661，也不能说成接近原文 0.94。正样本只有 10 个，第 100 轮曾到 0.615。")


def main():
    assets = copy_assets()
    prs = Presentation()
    prs.slide_width = SW
    prs.slide_height = SH
    prs.core_properties.title = "heplain 结果分析"
    slide_cover(prs)
    slide_design(prs)
    slide_roc(prs, assets["roc"])
    slide_distance(prs)
    slide_epoch(prs, assets["auc"])
    slide_map(prs, assets["map"])
    slide_graph(prs, assets["graph"])
    slide_hubs(prs, assets["hubs"])
    slide_growth(prs, assets["growth"])
    slide_clique(prs, assets["clique"])
    slide_bound(prs)
    dest = OUT / "heplain_results_cn.pptx"
    prs.save(dest)
    print(dest, len(prs.slides))


if __name__ == "__main__":
    main()
