"""Bangun deliverable/LAPORAN-PROYEK1-UTS.docx dari bahan repositori.

Struktur mengikuti LAPORAN-UTS-GENERATIVE-AI.docx: halaman judul, BAB I-V,
bagian LOG INTERAKSI LLM, lalu Lampiran A (commit), B (kode), C (screenshot).

Jalankan dari root proyek:
    python tools/build_docx.py
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import docx_bab as bab_mod  # noqa: E402
from docx.enum.text import WD_ALIGN_PARAGRAPH  # noqa: E402
from docx.shared import Pt  # noqa: E402
from docx_layout import (  # noqa: E402
    add_page_number_footer, blank, bullets, figure, heading_block, new_document,
    numbered, para, step_label, subbab, table, table_caption, title_line,
)
from docx_md import render_markdown  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "deliverable" / "LAPORAN-PROYEK1-UTS.docx"
BUKTI = ROOT / "deliverable" / "bukti"
FIG = ROOT / "report" / "figures"


def read(name: str) -> str:
    return (ROOT / name).read_text(encoding="utf-8")


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True,
                          text=True, check=True).stdout


# --------------------------------------------------------------------------
# bagian log interaksi
# --------------------------------------------------------------------------

LOG_META = [
    ("Nama Kelompok", "Kelompok 2 (CAK4KBB3 — Generative AI)"),
    ("Anggota", "Faqih Abdullah (2311102048) dan Mia Rosiana Santoso (2311102204)"),
    ("Tanggal Sesi", "23/11/2026 – 26/11/2026"),
    ("Target Modul", "Implementasi DDPM mini dari nol (pipeline data, proses difusi, "
                     "U-Net, training loop, sampling, evaluasi kuantitatif, ablasi noise "
                     "schedule, figur laporan, dan verifikasi determinisme) pada dataset "
                     "Fashion-MNIST menggunakan PyTorch."),
    ("Platform", "Laptop Windows 11, eksekusi CPU (notebook Google Colab tersedia di "
                 "repositori, tetapi seluruh hasil laporan berasal dari eksekusi CPU lokal)."),
    ("Bahasa Pemrograman", "Python 3.13"),
    ("Framework", "PyTorch 2.15.0+cpu, Torchvision 0.29.2+cpu, Matplotlib 3.11.2"),
    ("Repositori", "https://github.com/pakihaaa01/GenAI"),
    ("Akun LLM", "Google Gemini (akun masing-masing anggota)"),
]

LOG_LINKS = [
    ("Sesi #1–#3", "https://share.gemini.google/dlPvjwM0Z1KQ"),
    ("Sesi #4", "https://share.gemini.google/x6krWUrccnLp"),
    ("Sesi #5 (permintaan awal)", "https://share.gemini.google/EnVN44jYNafs"),
    ("Sesi #5 (perbaikan error, kasus #1)", "https://share.gemini.google/6VbG50aT86E9"),
    ("Sesi #5 (perbaikan error, kasus #2)", "https://share.gemini.google/YtTIJQBwQ0gY"),
    ("Sesi #5 (perbaikan error, kasus #3)", "https://share.gemini.google/miBXTd38leD3"),
    ("Sesi #5 (perbaikan error, kasus #4)", "https://share.gemini.google/GjBM4PxUxflz"),
    ("Sesi #6", "https://share.gemini.google/QMM0U3W3ZDe0"),
    ("Sesi #7", "https://share.gemini.google/mvsNfSQKek01"),
    ("Sesi #8", "https://share.gemini.google/cKH8zn52Mdc6"),
    ("Sesi #9", "https://share.gemini.google/gKj1cVhSwtWU"),
    ("Sesi #10", "tidak ada tautan; sesi dijalankan tanpa percakapan LLM "
                 "(lihat keterangan pada entri Sesi #10)"),
]


def bagian_log(doc) -> None:
    doc.add_page_break()
    heading_block(doc, "LOG INTERAKSI LLM", size=12, center=True,
                  space_before=0, space_after=12)

    for label, value in LOG_META:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        r = p.add_run(f"{label}: ")
        r.bold = True
        r.font.name = "Times New Roman"
        r.font.size = Pt(11)
        r2 = p.add_run(value)
        r2.font.name = "Times New Roman"
        r2.font.size = Pt(11)

    step_label(doc, "Link Sesi Chat:", size=11)
    bullets(doc, [f"{label}: {value}" for label, value in LOG_LINKS])

    heading_block(doc, "KRONOLOGI SESI & TANGKAPAN LAYAR", size=12, space_before=14)
    para(doc,
         "Setiap sesi didokumentasikan dalam bentuk tangkapan layar percakapan beserta "
         "deskripsinya. Prompt verbatim yang panjang tidak disalin ulang pada bagian ini "
         "agar dokumen tetap terbaca; isi lengkap setiap prompt dan jawaban dapat dilihat "
         "pada tangkapan layar di bawah dan pada tautan percakapan yang dicantumkan. "
         "Isi bagian ini disalin langsung dari berkas LOG-INTERAKSI.md di repositori.")

    log_md = read("LOG-INTERAKSI.md")
    # buang header berkas (judul, kutipan aturan, metadata) yang sudah digantikan
    # LOG_META di atas; pertahankan tabel daftar sesi dan seluruh entri.
    idx = log_md.find("| # | Tanggal")
    body = log_md[idx:] if idx >= 0 else log_md
    render_markdown(doc, body, base_size=10.5, code_size=7.8)

    bagian_hasil(doc)


def bagian_hasil(doc) -> None:
    heading_block(doc, "HASIL AKHIR INTERAKSI LLM", size=12, space_before=16,
                  space_after=6)
    para(doc,
         "Berdasarkan seluruh tahapan interaksi, diperoleh program DDPM mini yang utuh "
         "dan dapat dijalankan dari satu repositori. Komponen utama program:")
    numbered(doc, [
        "Pipeline data: pemuatan Fashion-MNIST, subset deterministik 15.000 citra, "
        "normalisasi ke rentang [−1, 1], dan DataLoader dengan batch 128.",
        "Kelas DDPM: buffer noise schedule linear (T = 1000, β dari 1e-4 sampai 0,02), "
        "q_sample berbasis rumus tertutup, dan p_losses dengan target noise ε.",
        "Arsitektur DDPMUNet: embedding waktu sinusoidal, blok residual, self-attention "
        "pada resolusi 14 × 14, dan 793.953 parameter.",
        "Training loop: AdamW dengan weight decay 1e-4, gradient clipping 1,0, "
        "pencatatan loss latih dan validasi, serta checkpoint terbaik per epoch.",
        "Sampling deterministik dengan seed tetap dan penyimpanan grid gambar, termasuk "
        "grid progres antar-epoch dengan noise awal identik.",
        "Evaluasi kuantitatif: RBF-MMD, Wasserstein-1 intensitas piksel, Wasserstein-1 "
        "magnitudo gradien Sobel, beserta lantai Real vs Real sebagai pembanding.",
        "Ablasi noise schedule dengan subclass CosineDDPM dan penyimpanan history per "
        "varian, ditambah figur perbandingan sampel kedua varian.",
        "Pembuatan figur laporan: kurva loss, progres epoch, perbandingan asli versus "
        "sampel, dan grid ablasi.",
    ])
    para(doc,
         "Berkas program akhir: src/config.py, src/data.py, src/diffusion.py, "
         "src/model.py, src/train.py, src/sample.py, src/evaluate.py, src/ablation.py, "
         "src/figures.py, src/figures_ablation.py, src/plot_loss.py, "
         "src/verify_seed_n128.py, dan colab/jalankan_di_colab.ipynb.")

    heading_block(doc, "KESIMPULAN INTERAKSI", size=12, space_before=16,
                  space_after=6)
    para(doc,
         "LLM dipakai sebagai asisten pada seluruh tahap pengembangan: perancangan "
         "model, penyusunan pipeline data, implementasi proses difusi, arsitektur U-Net, "
         "training loop, evaluasi kuantitatif, ablasi noise schedule, hingga pembuatan "
         "figur laporan. Pola yang muncul dari sepuluh sesi cukup jelas: jawaban pertama "
         "sering tidak cocok dengan repositori, khususnya pada nama kelas, nama field "
         "konfigurasi, dan signature fungsi. Karena itu setiap prompt berikutnya "
         "menyertakan signature verbatim dari kode yang sudah ada, dan setiap jawaban "
         "diuji sebelum dipakai.")
    para(doc,
         "Tercatat tujuh error nyata sepanjang proyek: satu pada Sesi #1 (nama field "
         "konfigurasi dan path relatif), empat pada Sesi #5 (nama kelas U-Net, nama "
         "direktori checkpoint, jalur impor, dan modul src tidak ditemukan), dan dua "
         "pada Sesi #9 (signature fungsi dan pembacaan metadata checkpoint). Sesi #2, "
         "#3, #4, #6, #7, #8, dan #10 berjalan tanpa error kode; kendala yang muncul "
         "pada sesi-sesi itu bersifat prasyarat dan keputusan operator, bukan kesalahan "
         "program.")
    para(doc,
         "Pembagian tanggung jawab tetap berada pada anggota. LLM tidak diminta "
         "menjalankan pelatihan, membaca hasil visualisasi, atau menentukan konfigurasi "
         "akhir. Keputusan seperti membatasi subset 15.000 citra, menolak FID karena "
         "tidak dapat dihitung di CPU tanpa bobot eksternal, memakai subclass untuk "
         "schedule cosine, dan menyusun figur tanpa pasangan kolom diambil oleh anggota "
         "berdasarkan kendala nyata proyek, lalu dituangkan ke prompt agar jawaban model "
         "dapat langsung dipakai.")
    para(doc,
         "Pelajaran utamanya bukan pada kemampuan model menulis kode, melainkan pada "
         "disiplin menyiapkan konteks. Setiap kali signature verbatim dan isi berkas "
         "yang relevan ditempel ke prompt, jawaban pertama langsung dapat dipakai. "
         "Setiap kali konteks itu diringkas, jawaban pertama hampir selalu perlu "
         "diperbaiki.")


# --------------------------------------------------------------------------
# lampiran
# --------------------------------------------------------------------------

def lampiran_a(doc) -> None:
    doc.add_page_break()
    heading_block(doc, "LAMPIRAN A", size=12, center=True, space_before=0,
                  space_after=4)
    heading_block(doc, "RIWAYAT COMMIT (BUKTI KOLABORASI)", size=12, center=True,
                  space_before=0, space_after=10)

    total = int(git("rev-list", "--count", "HEAD").strip())
    log_lines = [ln for ln in git("log", "--pretty=format:%h|%an|%ad|%s",
                                  "--date=short").split("\n") if ln.strip()]
    listed = len(log_lines)
    names = git("shortlog", "-sn", "--all")
    m_mia = re.search(r"(\d+)\s+Mia Rosiana Santoso", names)
    m_faq = re.search(r"(\d+)\s+pakihaaa01", names)
    n_mia = m_mia.group(1) if m_mia else "?"
    n_faq = m_faq.group(1) if m_faq else "?"

    para(doc,
         f"Bagian ini memuat keluaran perintah git log pada commit terakhir "
         f"(total {listed} commit tercantum dari {total} commit pada riwayat; "
         f"{n_mia} oleh Mia Rosiana Santoso, {n_faq} oleh pakihaaa01). Riwayat ini "
         f"menjadi bukti bahwa pekerjaan dilakukan bersama, bukan oleh satu orang.")
    para(doc,
         "Commit dokumentasi yang memuat lampiran ini sendiri tidak dicantumkan, "
         "karena SHA-nya berubah setiap kali lampiran diperbarui.")

    from docx_layout import code_block
    code_block(doc, git("log", "--pretty=format:%h | %an | %ad | %s", "--date=short"),
               size=7.2)
    blank(doc)
    para(doc,
         "Berkas lengkap riwayat ini juga tersedia di repositori sebagai "
         "LAMPIRAN-COMMIT.md.")


def lampiran_b(doc) -> None:
    doc.add_page_break()
    heading_block(doc, "LAMPIRAN B", size=12, center=True, space_before=0,
                  space_after=4)
    heading_block(doc, "KODE SUMBER LENGKAP", size=12, center=True,
                  space_before=0, space_after=10)
    para(doc,
         "Seluruh kode sumber yang dihasilkan dari interaksi dengan LLM dicantumkan "
         "utuh pada lampiran ini. Kode yang sama tersedia di direktori src/ pada "
         "repositori, sehingga pembaca dapat membandingkan isi lampiran dengan berkas "
         "yang benar-benar dijalankan.")
    render_markdown(doc, read("LAMPIRAN-KODE.md"), base_size=10.0, code_size=7.2)


BUKTI_CAPTIONS = [
    ("02-commits.png", "Halaman riwayat commit pada repositori publik, memperlihatkan "
                       "commit dari kedua anggota."),
    ("03-files-root.png", "Struktur berkas pada halaman utama repositori."),
    ("04-src.png", "Direktori src/ berisi tiga belas berkas kode sumber."),
    ("05-log-top.png", "Bagian awal LOG-INTERAKSI.md dengan tabel daftar sesi."),
    ("06-laporan-top.png", "Bagian awal LAPORAN-PROYEK1.md di repositori."),
    ("14-gemini-sesi1-3.png", "Percakapan Gemini untuk Sesi #1 sampai #3."),
    ("15-gemini-sesi4.png", "Percakapan Gemini untuk Sesi #4."),
    ("16-gemini-sesi5.png", "Percakapan Gemini untuk Sesi #5 beserta penanganan eror."),
    ("17-gemini-sesi6.png", "Percakapan Gemini untuk Sesi #6."),
    ("18-gemini-sesi7.png", "Percakapan Gemini untuk Sesi #7."),
    ("19-gemini-sesi8.png", "Percakapan Gemini untuk Sesi #8."),
    ("20-gemini-sesi9.png", "Percakapan Gemini untuk Sesi #9."),
    ("10-figures-dir.png", "Direktori report/figures/ berisi figur hasil eksperimen."),
    ("11-colab-notebook.png", "Notebook Google Colab yang disertakan di repositori."),
    ("12-lampiran-commit.png", "Berkas LAMPIRAN-COMMIT.md di repositori."),
    ("13-lampiran-a.png", "Lampiran A pada laporan yang memuat riwayat commit."),
]


def lampiran_c(doc) -> None:
    doc.add_page_break()
    heading_block(doc, "LAMPIRAN C", size=12, center=True, space_before=0,
                  space_after=4)
    heading_block(doc, "BUKTI SCREENSHOT PENGERJAAN", size=12, center=True,
                  space_before=0, space_after=10)
    para(doc,
         "Sesuai perintah pengerjaan soal, bagian ini memuat tangkapan layar sebagai "
         "bukti bahwa proyek benar-benar dikerjakan: repositori publik, riwayat commit "
         "dari kedua anggota, struktur kode sumber, log interaksi, percakapan LLM, "
         "luaran model, dan lampiran laporan. Seluruh tangkapan layar diambil dari "
         "halaman repositori https://github.com/pakihaaa01/GenAI dan dari akun Gemini "
         "yang dipakai anggota kelompok.")

    n = 0
    for i, (fname, caption) in enumerate(BUKTI_CAPTIONS, 1):
        path = BUKTI / fname
        if not path.exists():
            print(f"  ! bukti hilang: {fname}")
            continue
        n += 1
        width = 12.0 if fname.startswith(("05", "06", "12", "13")) else 14.0
        figure(doc, str(path), f"Gambar C.{n}", caption, width)
    print(f"  Lampiran C: {n} gambar")


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------

def main() -> None:
    doc = new_document()
    add_page_number_footer(doc)

    bab_mod.halaman_judul(doc)
    bab_mod.bab_satu(doc)
    bab_mod.bab_dua(doc)
    bab_mod.bab_tiga(doc)
    bab_mod.bab_empat(doc)
    bab_mod.bab_lima(doc)

    bagian_log(doc)
    lampiran_a(doc)
    lampiran_b(doc)
    lampiran_c(doc)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUT)
    print(f"tersimpan: {OUT} ({OUT.stat().st_size:,} byte)")
    print(f"paragraf: {len(doc.paragraphs)}, tabel: {len(doc.tables)}")


if __name__ == "__main__":
    main()
