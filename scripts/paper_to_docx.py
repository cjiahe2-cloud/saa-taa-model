"""Word version of a paper: converts docs/<name>-paper.md (headings, paragraphs, lists, tables, **bold**,
*italic*, `code`) to docs/<name>-paper.docx (name: saa, the default, or taa).

Usage:  pip install -e ".[paper]";  python scripts/paper_to_docx.py [saa|taa]   (after make_saa_paper.py /
        make_taa_paper.py)
"""
from __future__ import annotations

import re
import sys

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

from saataa.config import ROOT

NAME = sys.argv[1] if len(sys.argv) > 1 else "saa"
SRC, OUT = ROOT / "docs" / f"{NAME}-paper.md", ROOT / "docs" / f"{NAME}-paper.docx"
FONT, ACCENT, HEADER_FILL, RULE = "Calibri", RGBColor(0x1F, 0x3A, 0x5F), "DCE3EC", "A0A8B4"
INLINE = re.compile(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)")


def runs(par, text: str, size: float | None = None, bold: bool = False) -> None:
    for part in INLINE.split(text):
        if not part:
            continue
        if part.startswith("**"):
            r = par.add_run(part[2:-2]); r.bold = True
        elif part.startswith("`"):
            r = par.add_run(part[1:-1]); r.font.name = "Consolas"; r.font.size = Pt(9)
        elif part.startswith("*"):
            r = par.add_run(part[1:-1]); r.italic = True
        else:
            r = par.add_run(part)
        if bold:
            r.bold = True
        if size and not part.startswith("`"):
            r.font.size = Pt(size)


def shade(cell, fill: str) -> None:
    tc = cell._tc.get_or_add_tcPr()
    s = OxmlElement("w:shd")
    s.set(qn("w:val"), "clear"); s.set(qn("w:color"), "auto"); s.set(qn("w:fill"), fill)
    tc.append(s)


def borders(table) -> None:
    """Thin horizontal rules only (top, under header via cell shading, bottom, between rows)."""
    tbl = table._tbl.tblPr
    b = OxmlElement("w:tblBorders")
    for edge, val in [("top", "single"), ("bottom", "single"), ("insideH", "single"), ("left", "nil"),
                      ("right", "nil"), ("insideV", "nil")]:
        e = OxmlElement(f"w:{edge}")
        e.set(qn("w:val"), val)
        if val == "single":
            e.set(qn("w:sz"), "4"); e.set(qn("w:color"), RULE)
        b.append(e)
    tbl.append(b)


def add_table(doc, lines: list[str]) -> None:
    rows = [[c.strip() for c in ln.strip().strip("|").split("|")] for ln in lines]
    align = rows[1]
    body = [rows[0]] + rows[2:]
    t = doc.add_table(rows=len(body), cols=len(body[0]))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    borders(t)
    for i, row in enumerate(body):
        for j, val in enumerate(row):
            cell = t.cell(i, j)
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            if align[j].endswith(":") and j > 0:
                p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
            runs(p, val, size=9, bold=i == 0)
            if i == 0:
                shade(cell, HEADER_FILL)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def main() -> None:
    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
    for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(sec, side, Cm(2.2))
    st = doc.styles["Normal"]
    st.font.name, st.font.size = FONT, Pt(10.5)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
    st.paragraph_format.space_after = Pt(6)
    for name, size in [("Title", 20), ("Heading 1", 14), ("Heading 2", 12)]:
        s = doc.styles[name]
        s.font.name, s.font.size, s.font.color.rgb, s.font.bold = FONT, Pt(size), ACCENT, True
        s.paragraph_format.space_before = Pt(14 if name != "Title" else 0)
        s.paragraph_format.space_after = Pt(6)
        s.paragraph_format.keep_with_next = True
    footer = sec.footer.paragraphs[0]
    footer.text = "Hypothetical model for educational purposes · public data only · not investment advice"
    footer.runs[0].font.size = Pt(8)

    lines = SRC.read_text(encoding="utf-8").splitlines()
    i = 0
    while i < len(lines):
        ln = lines[i]
        if ln.startswith("| "):
            j = i
            while j < len(lines) and lines[j].startswith("|"):
                j += 1
            add_table(doc, lines[i:j])
            i = j
            continue
        if ln.startswith("# "):
            doc.add_paragraph(ln[2:], style="Title")
        elif ln.startswith("## "):
            doc.add_paragraph(ln[3:], style="Heading 1")
        elif ln.startswith("### "):
            doc.add_paragraph(ln[4:], style="Heading 2")
        elif ln.startswith("- "):
            runs(doc.add_paragraph(style="List Bullet"), ln[2:])
        elif re.match(r"^\d+\. ", ln):
            runs(doc.add_paragraph(style="List Number"), re.sub(r"^\d+\. ", "", ln))
        elif ln.strip():
            runs(doc.add_paragraph(), ln)
        i += 1
    doc.save(OUT)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
