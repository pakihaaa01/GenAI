"""Konversi .docx menjadi .pdf memakai Microsoft Word (COM).

Jalankan dari root proyek:
    python tools/docx_to_pdf.py deliverable/LAPORAN-MIDTERN-UTS.docx
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import win32com.client as win32

WD_FORMAT_PDF = 17


def convert(docx_path: Path) -> Path:
    docx_path = docx_path.resolve()
    pdf_path = docx_path.with_suffix(".pdf")
    # tulis ke berkas sementara lalu ganti: Word gagal SaveAs bila berkas
    # tujuan sedang dipegang proses lain (penampil PDF, antivirus).
    tmp_path = pdf_path.with_name(pdf_path.stem + ".tmp.pdf")

    word = win32.DispatchEx("Word.Application")
    word.Visible = False
    word.DisplayAlerts = 0
    try:
        doc = word.Documents.Open(str(docx_path), ReadOnly=True,
                                  AddToRecentFiles=False)
        doc.Repaginate()
        pages = doc.ComputeStatistics(2)  # wdStatisticPages
        words = doc.ComputeStatistics(0)  # wdStatisticWords
        doc.SaveAs(str(tmp_path), FileFormat=WD_FORMAT_PDF)
        doc.Close(False)
    finally:
        word.Quit()

    os.replace(tmp_path, pdf_path)
    print(f"halaman: {pages}, kata: {words}")
    print(f"tersimpan: {pdf_path} ({pdf_path.stat().st_size:,} byte)")
    return pdf_path


if __name__ == "__main__":
    target = Path(sys.argv[1] if len(sys.argv) > 1
                  else "deliverable/LAPORAN-MIDTERN-UTS.docx")
    convert(target)
