"""Konversi potongan Markdown menjadi blok dokumen Word.

Dipakai untuk memasukkan LOG-INTERAKSI.md, LAMPIRAN-KODE.md, dan
LAMPIRAN-COMMIT.md ke dalam laporan tanpa menulis ulang isinya.
"""

from __future__ import annotations

import re
from pathlib import Path

from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Cm, Pt

from docx_layout import (
    _has_long_token, _rich, bullets, code_block, figure, heading_block, label_line,
    para, step_label, table,
)


BASE_DIR = Path(__file__).resolve().parents[1]


def _is_table_row(line: str) -> bool:
    s = line.strip()
    return s.startswith("|") and s.endswith("|") and s.count("|") >= 2


def _split_row(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def _is_separator(cells: list[str]) -> bool:
    joined = "|".join(cells)
    return bool(re.fullmatch(r"[\s:\-|]+", joined)) and "-" in joined


def _indented_para(doc, text: str, size: float, indent_cm: float = 0.9,
                   italic: bool = False) -> None:
    p = doc.add_paragraph()
    p.alignment = (WD_ALIGN_PARAGRAPH.LEFT if _has_long_token(text)
                   else WD_ALIGN_PARAGRAPH.JUSTIFY)
    pf = p.paragraph_format
    pf.left_indent = Cm(indent_cm)
    pf.space_after = Pt(2)
    _rich(p, text, size=size, italic=italic)


def quote_md(doc, block: list[str], size: float = 10.5,
             code_size: float = 7.6) -> None:
    """Kutipan Markdown; blok kode di dalam kutipan tetap dirender monospace.

    Baris-baris berurutan digabung menjadi satu paragraf agar tidak muncul
    satu paragraf per baris (yang membuat teks justify melebar).
    """
    in_code = False
    code_buf: list[str] = []
    text_buf: list[str] = []

    def flush_text() -> None:
        if text_buf:
            _indented_para(doc, " ".join(text_buf), size, italic=True)
            text_buf.clear()

    for raw in block:
        if raw.strip().startswith("```"):
            if in_code:
                code_block(doc, "\n".join(code_buf), size=code_size)
                code_buf = []
                in_code = False
            else:
                flush_text()
                in_code = True
            continue
        if in_code:
            code_buf.append(raw)
            continue
        if not raw.strip():
            flush_text()
            continue
        text_buf.append(raw.strip())
    flush_text()
    if in_code and code_buf:
        code_block(doc, "\n".join(code_buf), size=code_size)


def _column_widths(cells: list[list[str]], total: float = 15.5) -> list[float]:
    """Bagi lebar tabel sesuai volume isi, dengan batas minimum per kolom."""
    ncol = len(cells[0])
    weights = []
    for c in range(ncol):
        longest = max(len(row[c]) for row in cells)
        volume = sum(len(row[c]) for row in cells[1:]) / max(len(cells) - 1, 1)
        weights.append(max(0.55 * longest + 0.45 * volume, 5))
    raw = [total * w / sum(weights) for w in weights]
    floor = min(2.9, total / ncol)
    widths = [max(r, floor) for r in raw]
    scale = total / sum(widths)
    return [w * scale for w in widths]


def render_markdown(doc, text: str, base_size: float = 11.0,
                    code_size: float = 8.0) -> None:
    lines = text.replace("\r\n", "\n").split("\n")
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        stripped = line.strip()

        # ---- blok kode ----
        if stripped.startswith("```"):
            i += 1
            buf = []
            while i < n and not lines[i].strip().startswith("```"):
                buf.append(lines[i])
                i += 1
            i += 1
            if buf:
                code_block(doc, "\n".join(buf), size=code_size)
            continue

        # ---- gambar ----
        m = re.match(r"^!\[(.*?)\]\((.*?)\)$", stripped)
        if m:
            caption, rel = m.group(1).strip(), m.group(2).strip()
            path = rel if Path(rel).is_absolute() else str(BASE_DIR / rel)
            num = ""
            cm = re.match(r"^Gambar\s+([0-9]+[A-Za-z]*)\.?\s*(.*)$", caption)
            if cm:
                num, caption = f"Gambar {cm.group(1)}.", cm.group(2).strip()
            figure(doc, path, num, caption, width_cm=13.5)
            i += 1
            continue

        # ---- tabel ----
        if _is_table_row(line):
            rows = []
            while i < n and _is_table_row(lines[i]):
                rows.append(lines[i])
                i += 1
            cells = [_split_row(r) for r in rows]
            cells = [c for c in cells if not _is_separator(c)]
            if len(cells) >= 2:
                width = max(len(c) for c in cells)
                norm = [c + [""] * (width - len(c)) for c in cells]
                table(doc, norm[0], norm[1:], size=base_size - 1.5,
                      widths=_column_widths(norm))
            elif cells:
                for row in cells:
                    para(doc, " | ".join(row), indent=False, size=base_size)
            continue

        # ---- judul ----
        m = re.match(r"^(#{1,6})\s+(.*)$", stripped)
        if m:
            level = len(m.group(1))
            title = re.sub(r"\*\*(.+?)\*\*", r"\1", m.group(2).strip())
            if level <= 2:
                heading_block(doc, title, size=base_size + 1.5,
                              space_before=14, space_after=6)
            elif level == 3:
                heading_block(doc, title, size=base_size + 0.5,
                              space_before=10, space_after=4)
            else:
                heading_block(doc, title, size=base_size,
                              space_before=8, space_after=3)
            i += 1
            continue

        # ---- kutipan ----
        if stripped.startswith(">"):
            buf = []
            while i < n and lines[i].strip().startswith(">"):
                buf.append(re.sub(r"^\s*>\s?", "", lines[i]))
                i += 1
            quote_md(doc, buf, size=base_size - 0.5, code_size=code_size - 0.4)
            continue

        # ---- daftar butir ----
        if re.match(r"^[-*]\s+", stripped):
            items = []
            while i < n and re.match(r"^[-*]\s+", lines[i].strip()):
                items.append(re.sub(r"^[-*]\s+", "", lines[i].strip()))
                i += 1
            bullets(doc, items)
            continue

        # ---- daftar bernomor ----
        if re.match(r"^\d+[.)]\s+", stripped):
            items = []
            while i < n and re.match(r"^\d+[.)]\s+", lines[i].strip()):
                items.append(re.sub(r"^\d+[.)]\s+", "", lines[i].strip()))
                i += 1
            for k, item in enumerate(items, 1):
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                p.paragraph_format.left_indent = Cm(1.9)
                p.paragraph_format.first_line_indent = Cm(-0.65)
                p.paragraph_format.space_after = Pt(2)
                _rich(p, f"{k}. {item}", size=base_size)
            continue

        # ---- baris kosong / garis pemisah ----
        if not stripped or re.fullmatch(r"-{3,}|\*{3,}|_{3,}", stripped):
            i += 1
            continue

        # ---- label tebal ----
        m = re.match(r"^\*\*(.+?):\*\*\s*(.*)$", stripped)
        if m:
            label, rest = m.group(1), m.group(2).strip()
            if rest:
                label_line(doc, label, rest, size=base_size)
            else:
                step_label(doc, f"{label}:", size=base_size)
            i += 1
            continue

        # ---- paragraf biasa ----
        buf = [stripped]
        i += 1
        while i < n:
            nxt = lines[i].strip()
            if (not nxt or nxt.startswith(("```", ">", "#", "|", "!["))
                    or re.match(r"^[-*]\s+", nxt)
                    or re.match(r"^\d+[.)]\s+", nxt)
                    or re.match(r"^\*\*(.+?):\*\*", nxt)):
                break
            buf.append(nxt)
            i += 1
        para(doc, " ".join(buf), indent=True, size=base_size)
