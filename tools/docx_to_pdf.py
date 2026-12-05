"""Konversi .docx menjadi .pdf memakai Microsoft Word (COM).

Jalankan dari root proyek:
    python tools/docx_to_pdf.py deliverable/LAPORAN-PROYEK1-UTS.docx
"""

from __future__ import annotations

import sys
from pathlib import Path

import win32com.client as win32

WD_FORMAT_PDF = 17


def convert(docx_path: Path) -> Path:
    docx_path = docx_path.resolve()
    pdf_path = docx_path.with_suffix(".pdf")

    word = win32.DispatchEx("Word.Application")
    word.Visible = False
    word.DisplayAlerts = 0
    try:
        doc = word.Documents.Open(str(docx_path), ReadOnly=True,
                                  AddToRecentFiles=False)
        doc.Repaginate()
        pages = doc.ComputeStatistics(2)  # wdStatisticPages
        words = doc.ComputeStatistics(0)  # wdStatisticWords
        doc.SaveAs(str(pdf_path), FileFormat=WD_FORMAT_PDF)
        doc.Close(False)
    finally:
        word.Quit()

    print(f"halaman: {pages}, kata: {words}")
    print(f"tersimpan: {pdf_path} ({pdf_path.stat().st_size:,} byte)")
    return pdf_path


if __name__ == "__main__":
    target = Path(sys.argv[1] if len(sys.argv) > 1
                  else "deliverable/LAPORAN-PROYEK1-UTS.docx")
    convert(target)
