"""Render the Chinese supplementary information to PDF."""
from __future__ import annotations

import html
import re
import sys
from pathlib import Path

from reportlab.lib.colors import Color, HexColor, white
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image,
    KeepTogether,
    ListFlowable,
    ListItem,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

HERE = Path(__file__).resolve().parent
SRC = HERE / "SI_he_concept_graph.md"
OUT = HERE / "SI_he_concept_graph.pdf"

pdfmetrics.registerFont(TTFont("YaHei", r"C:\Windows\Fonts\msyh.ttc", subfontIndex=0))
pdfmetrics.registerFont(TTFont("YaHei-Bold", r"C:\Windows\Fonts\msyhbd.ttc", subfontIndex=0))
pdfmetrics.registerFontFamily(
    "YaHei",
    normal="YaHei",
    bold="YaHei-Bold",
    italic="YaHei",
    boldItalic="YaHei-Bold",
)

INK = HexColor("#1A1A1A")
MUTED = HexColor("#333333")
RULE = HexColor("#D0D5DD")
HEAD_BG = HexColor("#F4F6F8")
CODE_BG = HexColor("#F3F4F6")


def S(name, **kwargs):
    base = dict(
        fontName="YaHei",
        textColor=INK,
        leading=15,
        alignment=TA_LEFT,
        wordWrap="CJK",
    )
    base.update(kwargs)
    return ParagraphStyle(name, **base)


STYLES = {
    "h1": S("h1", fontName="YaHei-Bold", fontSize=16, leading=22, alignment=TA_CENTER, spaceAfter=4),
    "h2": S("h2", fontName="YaHei-Bold", fontSize=13, leading=18, alignment=TA_CENTER, spaceBefore=2, spaceAfter=10),
    "h3": S("h3", fontName="YaHei-Bold", fontSize=11.5, leading=16, alignment=TA_LEFT, spaceBefore=12, spaceAfter=6),
    "h4": S("h4", fontName="YaHei-Bold", fontSize=10.5, leading=15, alignment=TA_LEFT, spaceBefore=9, spaceAfter=4),
    "body": S("body", fontSize=9.5, leading=14.5, spaceAfter=5),
    "caption": S("caption", fontSize=9, leading=13.5, spaceBefore=2, spaceAfter=4),
    "label": S("label", fontName="YaHei-Bold", fontSize=9, leading=13, spaceBefore=8, spaceAfter=2),
    "abstract": S("abstract", fontSize=9, leading=13, spaceAfter=4),
    "concepts": S("concepts", fontSize=9, leading=13, spaceAfter=8),
    "cell": S("cell", fontSize=7.5, leading=10, alignment=TA_LEFT),
    "cell_head": S("cell_head", fontName="YaHei-Bold", fontSize=7.5, leading=10, alignment=TA_LEFT),
    "footer": S("footer", fontSize=8, leading=10, alignment=TA_CENTER, textColor=HexColor("#666666")),
}


def inline(text: str, latin: bool = False) -> str:
    del latin
    text = text.strip().replace("℃", "°C")
    text = text.replace("⁻⁴", "@@SUP4@@").replace("⁻³", "@@SUP3@@")
    text = html.escape(text).replace("`", "")
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = text.replace("@@SUP4@@", "<super>-4</super>").replace("@@SUP3@@", "<super>-3</super>")
    return text


def is_table_line(line: str) -> bool:
    return line.startswith("|") and line.endswith("|")


def parse_table(lines: list[str]) -> tuple[list[list[str]], list[str]]:
    rows = []
    aligns = []
    for i, line in enumerate(lines):
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if i == 1 and all(re.fullmatch(r":?-{3,}:?", c.replace(" ", "")) or set(c) <= set("-: ") for c in cells):
            for cell in cells:
                if cell.startswith(":") and cell.endswith(":"):
                    aligns.append("CENTER")
                elif cell.endswith(":"):
                    aligns.append("RIGHT")
                else:
                    aligns.append("LEFT")
            continue
        rows.append(cells)
    return rows, aligns


def table_flowable(rows: list[list[str]], aligns: list[str], width: float):
    ncol = max(len(r) for r in rows)
    # Weight columns by the longest cell, then cap so numbers stay readable.
    weights = []
    for j in range(ncol):
        longest = max((len(r[j]) if j < len(r) else 0) for r in rows)
        weights.append(max(longest, 4))
    total = sum(weights)
    col_widths = [width * w / total for w in weights]
    # Keep numeric columns from collapsing.
    for j, align in enumerate(aligns):
        if align == "RIGHT":
            col_widths[j] = max(col_widths[j], 16 * mm)
    scale = width / sum(col_widths)
    col_widths = [w * scale for w in col_widths]

    data = []
    for r_i, row in enumerate(rows):
        style = STYLES["cell_head"] if r_i == 0 else STYLES["cell"]
        data.append([Paragraph(inline(cell) if cell else "", style) for cell in row])
    table = Table(data, colWidths=col_widths, repeatRows=1)
    commands = [
        ("FONTNAME", (0, 0), (-1, 0), "YaHei-Bold"),
        ("BACKGROUND", (0, 0), (-1, 0), HEAD_BG),
        ("TEXTCOLOR", (0, 0), (-1, -1), INK),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 3),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3),
        ("TOPPADDING", (0, 0), (-1, -1), 2.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
        ("LINEBELOW", (0, 0), (-1, 0), 0.6, HexColor("#1F4E79")),
        ("LINEBELOW", (0, 1), (-1, -2), 0.2, RULE),
        ("LINEBELOW", (0, -1), (-1, -1), 0.4, RULE),
    ]
    for j, align in enumerate(aligns):
        commands.append(("ALIGN", (j, 0), (j, -1), align))
    table.setStyle(TableStyle(commands))
    return table


def build_story(width: float, source: Path = SRC):
    lines = source.read_text(encoding="utf-8").splitlines()
    story = []
    i = 0
    latin_block = False
    while i < len(lines):
        line = lines[i].rstrip()
        if not line.strip():
            i += 1
            continue
        if line.startswith("```"):
            i += 1
            continue
        if line.strip() in {"Abstract", "Cleaned concepts"}:
            latin_block = True
            story.append(Paragraph(line.strip(), STYLES["label"]))
            i += 1
            continue
        if line.startswith("#"):
            latin_block = False
            level = len(line) - len(line.lstrip("#"))
            text = line[level:].strip()
            style = {1: "h1", 2: "h2", 3: "h3"}.get(level, "h4")
            story.append(Paragraph(inline(text), STYLES[style]))
            i += 1
            continue
        if line.startswith("![") and "](" in line:
            latin_block = False
            match = re.search(r"\(([^)]+)\)", line)
            path = HERE / match.group(1)
            img = Image(str(path))
            wide = any(token in path.name for token in ("graph", "dataset", "qlora"))
            max_w = width if wide else min(width * 0.62, 95 * mm)
            scale = max_w / img.imageWidth
            img.drawWidth = img.imageWidth * scale
            img.drawHeight = img.imageHeight * scale
            img.hAlign = "CENTER"
            block = []
            if story and getattr(getattr(story[-1], "style", None), "name", "") == "caption":
                block.append(story.pop())
            block.extend([Spacer(1, 2 * mm), img, Spacer(1, 2 * mm)])
            story.append(KeepTogether(block))
            i += 1
            continue
        if is_table_line(line):
            latin_block = False
            block = []
            while i < len(lines) and is_table_line(lines[i].rstrip()):
                block.append(lines[i].rstrip())
                i += 1
            rows, aligns = parse_table(block)
            story.append(Spacer(1, 1.5 * mm))
            story.append(table_flowable(rows, aligns, width))
            story.append(Spacer(1, 2 * mm))
            continue
        if line.startswith("- "):
            latin_block = False
            items = []
            while i < len(lines) and lines[i].startswith("- "):
                items.append(
                    ListItem(Paragraph(inline(lines[i][2:].strip()), STYLES["body"]), leftIndent=8)
                )
                i += 1
            story.append(
                ListFlowable(
                    items,
                    bulletType="bullet",
                    start="•",
                    leftIndent=12,
                    bulletFontName="YaHei",
                    bulletFontSize=8,
                    spaceBefore=1,
                    spaceAfter=4,
                )
            )
            continue
        # Paragraph, including wrapped English abstracts.
        chunk = [line.strip()]
        i += 1
        while i < len(lines):
            nxt = lines[i].rstrip()
            if (
                not nxt.strip()
                or nxt.startswith("#")
                or nxt.startswith("- ")
                or nxt.startswith("![")
                or is_table_line(nxt)
                or nxt.strip() in {"Abstract", "Cleaned concepts"}
            ):
                break
            chunk.append(nxt.strip())
            i += 1
        text = " ".join(chunk)
        if text.startswith("**补充图") or text.startswith("**补充表"):
            style = STYLES["caption"]
            latin_block = False
        elif latin_block:
            style = STYLES["concepts"] if "concept" in STYLES else STYLES["abstract"]
            # Abstracts are the long English paragraphs; concept lists are one line.
            style = STYLES["concepts"] if ";" in text and len(text) < 900 else STYLES["abstract"]
        else:
            style = STYLES["body"]
            latin_block = False
        story.append(Paragraph(inline(text, latin=latin_block), style))
    return story


def add_page_number(canvas, doc):
    canvas.saveState()
    canvas.setFont("YaHei", 8)
    canvas.setFillColor(HexColor("#666666"))
    canvas.drawCentredString(A4[0] / 2, 12 * mm, f"{doc.page}")
    canvas.restoreState()


def main():
    source = Path(sys.argv[1]) if len(sys.argv) > 1 else SRC
    dest = Path(sys.argv[2]) if len(sys.argv) > 2 else OUT
    candidates = [dest, dest.with_name(dest.stem + "_new.pdf")]
    target = candidates[-1]
    for path in candidates:
        try:
            if path.exists():
                path.write_bytes(path.read_bytes())
            target = path
            break
        except OSError:
            continue
    doc = SimpleDocTemplate(
        str(target),
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
        title="补充信息：heplain 概念图",
        author="",
    )
    width = A4[0] - 36 * mm
    doc.build(build_story(width, source), onFirstPage=add_page_number, onLaterPages=add_page_number)
    print(target, target.stat().st_size)


if __name__ == "__main__":
    main()
