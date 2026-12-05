"""Pembangun dokumen .docx laporan Proyek 1 dengan struktur mengikuti
LAPORAN-UTS-GENERATIVE-AI.docx.

Dipakai oleh tools/build_docx.py. Berisi helper tata letak saja; isi laporan
ada di tools/docx_content.py.
"""

from __future__ import annotations

import os
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

FONT = "Times New Roman"
TEXT_WIDTH_CM = 15.5


# --------------------------------------------------------------------------
# dokumen dasar
# --------------------------------------------------------------------------

def new_document() -> Document:
    doc = Document()

    normal = doc.styles["Normal"]
    normal.font.name = FONT
    normal.font.size = Pt(12)
    rpr = normal.element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    for attr in ("w:ascii", "w:eastAsia", "w:hAnsi", "w:cs"):
        rfonts.set(qn(attr), FONT)
    pf = normal.paragraph_format
    pf.line_spacing = 1.5
    pf.space_before = Pt(0)
    pf.space_after = Pt(0)

    sec = doc.sections[0]
    sec.page_width = Cm(21.0)
    sec.page_height = Cm(29.7)
    sec.left_margin = Cm(3.0)
    sec.top_margin = Cm(3.0)
    sec.right_margin = Cm(2.5)
    sec.bottom_margin = Cm(2.5)
    return doc


def add_page_number_footer(doc: Document) -> None:
    """Nomor halaman di tengah footer, Times New Roman 11 pt."""
    for section in doc.sections:
        footer = section.footer
        para = footer.paragraphs[0] if footer.paragraphs else footer.add_paragraph()
        para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        para.paragraph_format.line_spacing = 1.0
        run = para.add_run()
        run.font.name = FONT
        run.font.size = Pt(11)
        fld_begin = OxmlElement("w:fldChar")
        fld_begin.set(qn("w:fldCharType"), "begin")
        instr = OxmlElement("w:instrText")
        instr.set(qn("xml:space"), "preserve")
        instr.text = "PAGE"
        fld_sep = OxmlElement("w:fldChar")
        fld_sep.set(qn("w:fldCharType"), "separate")
        text = OxmlElement("w:t")
        text.text = "1"
        fld_end = OxmlElement("w:fldChar")
        fld_end.set(qn("w:fldCharType"), "end")
        for node in (fld_begin, instr, fld_sep, text, fld_end):
            run._r.append(node)


# --------------------------------------------------------------------------
# blok teks
# --------------------------------------------------------------------------

def blank(doc: Document, count: int = 1) -> None:
    for _ in range(count):
        doc.add_paragraph()


def title_line(doc: Document, text: str, size: float = 14, bold: bool = True,
               space_after: float = 0, space_before: float = 0) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.space_before = Pt(space_before)
    r = p.add_run(text)
    r.bold = bold
    r.font.size = Pt(size)
    r.font.name = FONT


def bab(doc: Document, nomor: str, judul: str, page_break: bool = True) -> None:
    if page_break:
        doc.add_page_break()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(f"BAB {nomor} ")
    r.bold = True
    r.font.name = FONT
    r.font.size = Pt(12)
    p2 = doc.add_paragraph()
    p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p2.paragraph_format.space_after = Pt(12)
    r2 = p2.add_run(judul.upper())
    r2.bold = True
    r2.font.name = FONT
    r2.font.size = Pt(12)


def subbab(doc: Document, nomor: str, judul: str) -> None:
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_before = Pt(10)
    pf.space_after = Pt(4)
    pf.first_line_indent = Pt(-21.25)
    pf.left_indent = Pt(21.25)
    pf.keep_with_next = True
    r = p.add_run(f"{nomor}\t")
    r.bold = True
    r.font.name = FONT
    r.font.size = Pt(12)
    r2 = p.add_run(judul)
    r2.bold = True
    r2.font.name = FONT
    r2.font.size = Pt(12)


def _has_long_token(text: str, limit: int = 26) -> bool:
    """Token tak terpenggal (kode/URL) yang panjang membuat justify meregang."""
    import re

    for tok in re.findall(r"`([^`]+)`", text):
        if len(tok) >= limit:
            return True
    for tok in text.split():
        if len(tok) >= 46:
            return True
    return False


def para(doc: Document, text: str, indent: bool = True, justify: bool = True,
         size: float = 12, italic: bool = False, space_after: float = 0) -> None:
    if _has_long_token(text):
        justify = False
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY if justify else WD_ALIGN_PARAGRAPH.LEFT
    pf = p.paragraph_format
    if indent:
        pf.first_line_indent = Cm(1.25)
    pf.space_after = Pt(space_after)
    _rich(p, text, size=size, italic=italic)


def _rich(p, text: str, size: float = 12, italic: bool = False) -> None:
    """Dukung penanda **tebal** dan `kode` sederhana di dalam paragraf."""
    import re

    tokens = re.split(r"(\*\*[^*]+\*\*|`[^`]+`)", text)
    for tok in tokens:
        if not tok:
            continue
        if tok.startswith("**") and tok.endswith("**") and len(tok) > 4:
            r = p.add_run(tok[2:-2])
            r.bold = True
        elif tok.startswith("`") and tok.endswith("`") and len(tok) > 2:
            r = p.add_run(tok[1:-1])
            r.font.name = "Consolas"
            r.font.size = Pt(size - 1.5)
            continue
        else:
            r = p.add_run(tok)
        r.font.name = FONT
        r.font.size = Pt(size)
        if italic:
            r.italic = True


def numbered(doc: Document, items: list[str]) -> None:
    for i, item in enumerate(items, 1):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        pf = p.paragraph_format
        pf.left_indent = Cm(1.9)
        pf.first_line_indent = Cm(-0.65)
        pf.space_after = Pt(2)
        _rich(p, f"{i}. {item}")


def bullets(doc: Document, items: list[str]) -> None:
    for item in items:
        p = doc.add_paragraph(style="List Bullet")
        # rata kiri, bukan justify: butir berisi URL panjang akan meregang
        # dengan celah lebar bila dipaksa rata kanan-kiri.
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        pf = p.paragraph_format
        pf.space_after = Pt(2)
        pf.left_indent = Cm(0.9)
        pf.first_line_indent = Cm(-0.5)
        _rich(p, item)


def formula(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pf = p.paragraph_format
    pf.space_before = Pt(6)
    pf.space_after = Pt(6)
    r = p.add_run(text)
    r.italic = True
    r.font.name = FONT
    r.font.size = Pt(12)


def quote(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    pf = p.paragraph_format
    pf.left_indent = Cm(1.0)
    pf.right_indent = Cm(0.5)
    pf.space_before = Pt(4)
    pf.space_after = Pt(6)
    r = p.add_run(text)
    r.italic = True
    r.font.name = FONT
    r.font.size = Pt(11)


def code_block(doc: Document, text: str, size: float = 8.5) -> None:
    for line in text.rstrip("\n").split("\n"):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        pf = p.paragraph_format
        pf.line_spacing = 1.0
        pf.space_after = Pt(0)
        pf.left_indent = Cm(0.4)
        r = p.add_run(line if line else " ")
        r.font.name = "Consolas"
        r.font.size = Pt(size)
        rpr = r._element.get_or_add_rPr()
        rfonts = OxmlElement("w:rFonts")
        for attr in ("w:ascii", "w:hAnsi", "w:cs"):
            rfonts.set(qn(attr), "Consolas")
        rpr.append(rfonts)


# --------------------------------------------------------------------------
# tabel dan gambar
# --------------------------------------------------------------------------

def _shade(cell, hex_fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_fill)
    tc_pr.append(shd)


def table_caption(doc: Document, nomor: str, text: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    pf = p.paragraph_format
    pf.space_before = Pt(8)
    pf.space_after = Pt(4)
    pf.keep_with_next = True
    r = p.add_run(f"{nomor} ")
    r.bold = True
    r.font.name = FONT
    r.font.size = Pt(11)
    r2 = p.add_run(text)
    r2.bold = True
    r2.font.name = FONT
    r2.font.size = Pt(11)


def table(doc: Document, header: list[str], rows: list[list[str]],
          widths: list[float] | None = None, size: float = 10.5) -> None:
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False

    hdr = t.rows[0]
    for i, text in enumerate(header):
        cell = hdr.cells[i]
        cell.text = ""
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.line_spacing = 1.0
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.space_before = Pt(2)
        r = p.add_run(text)
        r.bold = True
        r.font.name = FONT
        r.font.size = Pt(size)
        _shade(cell, "E7E6E6")
    _repeat_header(hdr)

    for row in rows:
        cells = t.add_row().cells
        for i, text in enumerate(row):
            cell = cells[i]
            cell.text = ""
            p = cell.paragraphs[0]
            p.paragraph_format.line_spacing = 1.0
            p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.space_before = Pt(2)
            p.alignment = (WD_ALIGN_PARAGRAPH.CENTER
                           if i > 0 and len(str(text)) <= 12
                           else WD_ALIGN_PARAGRAPH.LEFT)
            _rich(p, str(text), size=size)

    if widths:
        _fixed_layout(t, widths)
    doc.add_paragraph().paragraph_format.space_after = Pt(0)
    return t


def _fixed_layout(t, widths: list[float]) -> None:
    """Kunci lebar kolom: tblLayout fixed + tblGrid + lebar tiap sel."""
    tbl = t._tbl
    tbl_pr = tbl.tblPr
    layout = OxmlElement("w:tblLayout")
    layout.set(qn("w:type"), "fixed")
    tbl_pr.append(layout)

    tbl_w = tbl_pr.find(qn("w:tblW"))
    if tbl_w is None:
        tbl_w = OxmlElement("w:tblW")
        tbl_pr.append(tbl_w)
    tbl_w.set(qn("w:type"), "dxa")
    tbl_w.set(qn("w:w"), str(int(sum(widths) * 567)))

    grid = tbl.find(qn("w:tblGrid"))
    if grid is not None:
        tbl.remove(grid)
    grid = OxmlElement("w:tblGrid")
    for w in widths:
        gc = OxmlElement("w:gridCol")
        gc.set(qn("w:w"), str(int(w * 567)))
        grid.append(gc)
    tbl.insert(list(tbl).index(tbl_pr) + 1, grid)

    for row in t.rows:
        for i, w in enumerate(widths):
            if i < len(row.cells):
                row.cells[i].width = Cm(w)


def _repeat_header(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    flag = OxmlElement("w:tblHeader")
    flag.set(qn("w:val"), "true")
    tr_pr.append(flag)


def figure(doc: Document, path: str, nomor: str, caption: str,
           width_cm: float = 14.0) -> None:
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(path, width=Cm(width_cm))

    c = doc.add_paragraph()
    c.alignment = WD_ALIGN_PARAGRAPH.CENTER
    c.paragraph_format.space_after = Pt(10)
    r = c.add_run(f"{nomor} ")
    r.bold = True
    r.font.name = FONT
    r.font.size = Pt(11)
    r2 = c.add_run(caption)
    r2.font.name = FONT
    r2.font.size = Pt(11)


def heading_block(doc: Document, text: str, size: float = 12,
                  space_before: float = 10, space_after: float = 4,
                  center: bool = False, upper: bool = False) -> None:
    p = doc.add_paragraph()
    p.alignment = (WD_ALIGN_PARAGRAPH.CENTER if center
                   else WD_ALIGN_PARAGRAPH.LEFT)
    pf = p.paragraph_format
    pf.space_before = Pt(space_before)
    pf.space_after = Pt(space_after)
    pf.keep_with_next = True
    r = p.add_run(text.upper() if upper else text)
    r.bold = True
    r.font.name = FONT
    r.font.size = Pt(size)


def label_line(doc: Document, label: str, text: str, size: float = 12) -> None:
    """Baris metadata: label tebal, isi normal."""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.space_after = Pt(2)
    r = p.add_run(f"{label}: ")
    r.bold = True
    r.font.name = FONT
    r.font.size = Pt(size)
    _rich(p, text, size=size)


def step_label(doc: Document, text: str, size: float = 12) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    pf = p.paragraph_format
    pf.space_before = Pt(6)
    pf.space_after = Pt(2)
    pf.keep_with_next = True
    r = p.add_run(text)
    r.bold = True
    r.font.name = FONT
    r.font.size = Pt(size)
