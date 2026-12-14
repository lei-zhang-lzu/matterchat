from pathlib import Path
import subprocess
import sys

from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.graphics import renderPM, renderPDF
from svglib.svglib import svg2rlg

svg = Path(r"f:\cursor_project\cursor_project\Matterchat\output\figures\paper_style\fig_he_pipeline_schematic.svg")
text = svg.read_text(encoding="utf-8")
text = text.replace(
    'font-family="Arial, Helvetica, sans-serif"',
    'font-family="Microsoft YaHei, Arial, Helvetica, sans-serif"',
)
svg.write_text(text, encoding="utf-8")

pdfmetrics.registerFont(TTFont("Microsoft YaHei", r"C:\Windows\Fonts\msyh.ttc", subfontIndex=0))
pdfmetrics.registerFont(TTFont("MicrosoftYaHei", r"C:\Windows\Fonts\msyh.ttc", subfontIndex=0))

drawing = svg2rlg(str(svg))
out_png = svg.with_name(svg.stem + "_print.png")
out_pdf = svg.with_name(svg.stem + "_vector.pdf")
renderPM.drawToFile(drawing, str(out_png), fmt="PNG", dpi=300)
renderPDF.drawToFile(drawing, str(out_pdf))
print("wrote", out_png, out_png.stat().st_size)
print("wrote", out_pdf, out_pdf.stat().st_size)

r = subprocess.run(
    [
        sys.executable,
        r"c:\Users\lzu\.agents\skills\nature-figure\scripts\audit_svg_schematic.py",
        str(svg),
    ]
)
raise SystemExit(r.returncode)
