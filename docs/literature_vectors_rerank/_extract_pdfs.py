import glob
import os

import pymupdf

pdf_dir = r"F:\cursor_project\cursor_project\Matterchat\docs\literature_vectors_rerank\PDFs"
txt_dir = r"F:\cursor_project\cursor_project\Matterchat\docs\literature_vectors_rerank\texts"
os.makedirs(txt_dir, exist_ok=True)

for path in glob.glob(os.path.join(pdf_dir, "*.pdf")):
    name = os.path.splitext(os.path.basename(path))[0]
    out = os.path.join(txt_dir, name + ".txt")
    try:
        doc = pymupdf.open(path)
        parts = []
        for i, page in enumerate(doc, 1):
            parts.append(f"\n\n===== PAGE {i}/{doc.page_count} =====\n")
            parts.append(page.get_text("text"))
        text = "".join(parts)
        with open(out, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"OK {name}: {doc.page_count} pages, {len(text)} chars")
        doc.close()
    except Exception as e:
        print(f"FAIL {name}: {e}")
