"""Isi Bab I sampai Bab V laporan Proyek 1 (format UTS).

Setiap fungsi menerima objek Document dan menambahkan isi bab terkait.
"""

from __future__ import annotations

import os

from docx import Document
from docx.shared import Pt

from docx_layout import (
    FONT, bab, blank, bullets, code_block, figure, formula, heading_block,
    numbered, para, subbab, table, table_caption, title_line,
)

FIG = "report/figures/"


# --------------------------------------------------------------------------
# halaman judul
# --------------------------------------------------------------------------

def halaman_judul(doc: Document) -> None:
    """Halaman judul, disusun mengikuti tata letak dokumen acuan UTS."""
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Cm

    blank(doc, 1)
    title_line(doc, "LAPORAN", size=14, space_before=7)
    title_line(doc, "TUGAS GENERATIVE AI", size=14)
    blank(doc, 1)
    title_line(doc, "IMPLEMENTASI DENOISING DIFFUSION", size=14,
               space_before=7)
    title_line(doc, "PROBABILISTIC MODEL (DDPM) MINI DARI NOL", size=14)
    title_line(doc, "PADA DATASET FASHION-MNIST", size=14)
    blank(doc, 1)

    logo = os.path.join("report", "figures", "logo-telkom.png")
    if os.path.exists(logo):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(7)
        p.add_run().add_picture(logo, width=Cm(6.05))

    blank(doc, 1)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("Anggota Kelompok :")
    r.font.name = FONT
    r.font.size = Pt(12)

    # tabel tanpa garis: nama dan NIM, bukan tabel bergaris dengan header
    t = doc.add_table(rows=2, cols=2)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    for row, (nama, nim) in zip(t.rows, [
        ("Faqih Abdullah", "2311102048"),
        ("Mia Rosiana Santoso", "2311102204"),
    ]):
        for cell, text in zip(row.cells, (nama, nim)):
            cell.width = Cm(6.4 if text == nama else 3.2)
            par = cell.paragraphs[0]
            par.paragraph_format.line_spacing = 1.5
            run = par.add_run(text)
            run.font.name = FONT
            run.font.size = Pt(12)

    blank(doc, 2)
    for i, line in enumerate((
        "Program Studi Sarjana Teknik Informatika",
        "Direktorat Kampus Purwokerto",
        "Universitas Telkom",
        "Purwokerto",
        "2026",
    )):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        if i == 0:
            p.paragraph_format.space_before = Pt(6)
        r = p.add_run(line)
        r.bold = True
        r.font.name = FONT
        r.font.size = Pt(12)


# --------------------------------------------------------------------------
# BAB I
# --------------------------------------------------------------------------

def bab_satu(doc: Document) -> None:
    bab(doc, "I", "Pendahuluan")

    subbab(doc, "1. 1", "Latar Belakang")
    para(doc,
         "Model generatif adalah kelas model deep learning yang dilatih untuk "
         "mempelajari distribusi suatu data, lalu membangkitkan sampel baru dari "
         "distribusi tersebut. Berbeda dengan model klasifikasi yang memetakan "
         "masukan ke label, model generatif memetakan noise acak menjadi objek yang "
         "menyerupai data latih. Salah satu bentuk yang paling banyak dipakai saat "
         "ini adalah Denoising Diffusion Probabilistic Model (DDPM), yang bekerja "
         "dengan merusak data secara bertahap memakai noise Gaussian lalu melatih "
         "jaringan untuk membalik proses tersebut.")
    para(doc,
         "Pada proyek ini, DDPM dibangun dari nol menggunakan Python dan PyTorch "
         "pada dataset Fashion-MNIST. Dataset tersebut berisi 70.000 citra grayscale "
         "28 x 28 piksel dalam sepuluh kelas pakaian. Citra sekecil itu dipilih agar "
         "seluruh rangkaian eksperimen dapat diselesaikan pada CPU laptop tanpa GPU, "
         "sehingga keputusan arsitektur, nilai hyperparameter, dan hasil evaluasi "
         "dapat diamati langsung oleh anggota kelompok, bukan diserahkan pada "
         "perangkat keras yang tidak dimiliki.")
    para(doc,
         "Seluruh kode, keputusan arsitektur, dan proses debugging dibangun dengan "
         "metode vibe coding, yaitu berkolaborasi aktif dengan model bahasa besar "
         "(LLM) tanpa menyalin blok kode utuh dari repositori, blog, atau tutorial "
         "pihak lain. Dokumentasi resmi PyTorch hanya dipakai sebagai rujukan fungsi "
         "dasar. Setiap sesi percakapan dicatat pada LOG INTERAKSI LLM, termasuk "
         "prompt yang dikirim, alasan pemilihan prompt, keluaran model, pesan eror "
         "yang muncul, dan analisis kelompok terhadap solusi yang diberikan.")
    para(doc,
         "Selain menghasilkan model yang dapat membangkitkan citra, proyek ini juga "
         "menguji dua hal yang sering diklaim tanpa bukti pada laporan serupa. "
         "Pertama, apakah nilai loss pelatihan yang rendah dapat dipakai sebagai "
         "ukuran kualitas sampel. Kedua, apakah pilihan noise schedule benar-benar "
         "berpengaruh pada anggaran pelatihan yang terbatas. Keduanya dijawab dengan "
         "pengukuran, bukan dengan kutipan literatur.")

    subbab(doc, "1. 2", "Rumusan Masalah")
    numbered(doc, [
        "Bagaimana merancang DDPM mini dari nol, mencakup proses maju, proses balik, "
        "arsitektur U-Net, training loop, dan sampling, tanpa memakai pustaka "
        "diffusion siap pakai?",
        "Bagaimana pengaruh pilihan noise schedule (linear dan cosine) terhadap nilai "
        "loss pada anggaran pelatihan yang terbatas?",
        "Seberapa jauh distribusi sampel model mendekati distribusi data asli bila "
        "diukur dengan RBF-MMD dan Wasserstein-1, dan bagaimana angka itu ditafsirkan "
        "tanpa pembanding dari literatur?",
    ])

    subbab(doc, "1. 3", "Tujuan")
    numbered(doc, [
        "Mengimplementasikan DDPM mini dari nol pada dataset Fashion-MNIST, mulai "
        "dari pipeline data, proses difusi, U-Net, pelatihan, sampai sampling.",
        "Membandingkan noise schedule linear dan cosine melalui eksperimen ablasi "
        "dengan seed dan konfigurasi yang sama.",
        "Mengevaluasi kualitas sampel secara kuantitatif menggunakan RBF-MMD, "
        "Wasserstein-1 intensitas piksel, dan Wasserstein-1 magnitudo gradien Sobel, "
        "dengan lantai pembanding Real vs Real.",
    ])

    subbab(doc, "1. 4", "Batasan Masalah")
    bullets(doc, [
        "Dataset dibatasi pada Fashion-MNIST dengan subset 15.000 citra latih yang "
        "diambil secara deterministik (seed 42); evaluasi memakai test set bawaan.",
        "Model bersifat unconditional, yaitu tidak menerima label kelas sebagai "
        "kondisi, dan hanya menghasilkan citra 28 x 28 x 1 kanal.",
        "Arsitektur dibatasi pada U-Net mini 793.953 parameter dengan basis kanal 32 "
        "dan jumlah langkah difusi T = 1000.",
        "Pelatihan utama dibatasi 25 epoch dengan optimizer AdamW, learning rate "
        "2 x 10^-4, dan batch size 128 pada CPU 8 core/16 thread tanpa GPU.",
        "Ablasi noise schedule dijalankan hanya 2 epoch per varian dan hanya "
        "melaporkan loss, bukan metrik jarak distribusi.",
        "Metrik kualitas dibatasi pada metrik yang dapat dihitung sendiri di CPU; FID "
        "tidak dipakai karena memerlukan feature extractor InceptionV3 pada citra "
        "berwarna 299 x 299.",
    ])


# --------------------------------------------------------------------------
# BAB II
# --------------------------------------------------------------------------

def bab_dua(doc: Document) -> None:
    bab(doc, "II", "Tinjauan Teori")

    subbab(doc, "2. 1", "Denoising Diffusion Probabilistic Model (DDPM)")
    para(doc,
         "DDPM terdiri atas dua proses. Proses maju (forward) adalah rantai Markov "
         "yang menambahkan noise Gaussian kecil sebanyak T langkah, sehingga citra "
         "asli perlahan berubah menjadi noise murni. Proses balik (reverse) adalah "
         "kebalikannya, yaitu jaringan saraf belajar memulihkan citra dari noise "
         "tersebut satu langkah demi satu langkah.")
    para(doc, "Distribusi proses maju dari citra bersih x0 menuju langkah t ditulis "
              "sebagai:")
    formula(doc, "q(x_t | x_0) = N(x_t ; akar(alpha_bar_t) x_0, (1 - alpha_bar_t) I)")
    para(doc,
         "dengan beta_t sebagai varians noise pada langkah t, alpha_t = 1 - beta_t, "
         "dan alpha_bar_t sebagai hasil kali seluruh alpha sampai langkah t. Bentuk "
         "tertutup inilah yang membuat pelatihan menjadi murah: satu sampel x_t dapat "
         "dibangkitkan langsung tanpa mensimulasikan t langkah satu per satu, sehingga "
         "satu batch dapat memakai nilai t yang berbeda-beda secara serentak.")
    para(doc,
         "Proses balik diasumsikan berbentuk Gaussian juga, dengan rata-rata yang "
         "dipelajari oleh jaringan. Ho dkk. (2020) menyederhanakan objektif variasional "
         "dari model ini menjadi regresi noise:")
    formula(doc, "L_simple(theta) = E_{t, x0, epsilon} [ || epsilon - epsilon_theta(x_t, t) ||^2 ]")
    para(doc,
         "Artinya, jaringan tidak diminta memprediksi citra bersih, melainkan "
         "memprediksi noise epsilon yang ditambahkan. Pada proses sampling, prediksi "
         "noise itu dipakai untuk menghitung estimasi citra bersih, lalu citra langkah "
         "sebelumnya dibangkitkan dari distribusi posterior q(x_{t-1} | x_t, x_0).")
    para(doc,
         "Target regresi noise dipilih, bukan target citra bersih, karena pada "
         "langkah t yang besar citra x_t hampir seluruhnya berupa noise. Meminta "
         "jaringan menebak citra bersih dari kondisi itu menghasilkan gradien yang "
         "besar dan tidak stabil, sedangkan target noise memberi skala loss yang "
         "setara di semua langkah t.")

    subbab(doc, "2. 2", "Arsitektur U-Net untuk Prediksi Noise")
    para(doc,
         "Jaringan yang memprediksi noise menerima dua masukan, yaitu citra ber-noise "
         "x_t dan informasi waktu t. Informasi waktu diubah menjadi vektor melalui "
         "encoding sinusoidal, lalu disuntikkan ke setiap blok residual. Encoding "
         "sinusoidal dipilih karena t adalah nilai kontinu yang bermakna ordinal, "
         "berbeda dari nn.Embedding yang memperlakukan t sebagai 1000 kategori "
         "diskret tanpa hubungan kedekatan antar nilai.")
    para(doc,
         "Pada implementasi ini, citra 28 x 28 diproses pada resolusi penuh "
         "(28 x 28 x 32), lalu diturunkan dua kali menjadi 14 x 14 dan 7 x 7. "
         "Penurunan berhenti di 7 x 7 karena 7 tidak dapat dibagi dua tanpa padding, "
         "sedangkan padding ke 32 x 32 akan mengubah domain data dan memboroskan "
         "komputasi pada piksel yang tidak informatif. Self-attention dipasang hanya "
         "pada resolusi terendah, karena matriks atensi 784 x 784 per head pada "
         "resolusi penuh memakan memori dan waktu CPU tanpa manfaat yang sepadan.")
    para(doc,
         "Normalisasi memakai GroupNorm, bukan BatchNorm. Statistik GroupNorm tidak "
         "bergantung pada isi batch lain, sehingga perilaku jaringan saat pelatihan "
         "(batch 128) dan saat sampling (batch kecil) tetap konsisten. Jalur decoder "
         "memakai nearest-neighbor upsampling yang diikuti konvolusi, bukan "
         "ConvTranspose2d, untuk menghindari artefak kotak-kotak pada citra hasil "
         "sampling. Setiap tahap encoder disambungkan ke decoder melalui skip "
         "connection agar detail spasial halus tidak hilang di bottleneck.")

    subbab(doc, "2. 3", "Dataset Fashion-MNIST")
    para(doc,
         "Fashion-MNIST diperkenalkan oleh Xiao dkk. (2017) sebagai pengganti MNIST "
         "yang dianggap terlalu mudah. Dataset ini berisi 70.000 citra grayscale "
         "28 x 28 piksel, terbagi menjadi 60.000 citra latih dan 10.000 citra uji, "
         "dengan sepuluh kelas pakaian: T-shirt/top, Trouser, Pullover, Dress, Coat, "
         "Sandal, Shirt, Sneaker, Bag, dan Ankle boot. Setiap kelas memiliki jumlah "
         "sampel yang seimbang.")
    para(doc,
         "Dataset dipilih karena tiga alasan. Ukurannya kecil sehingga pelatihan "
         "lengkap dapat diselesaikan di CPU, strukturnya cukup beragam untuk "
         "menunjukkan apakah model benar-benar belajar bentuk (siluet celana berbeda "
         "jelas dari siluet tas), dan seluruh kelasnya seimbang sehingga tidak "
         "diperlukan penanganan ketidakseimbangan khusus. Kelemahannya adalah "
         "resolusi rendah, sehingga detail halus seperti tekstur kain tidak mungkin "
         "direproduksi oleh model sekecil apa pun pada dataset ini.")

    subbab(doc, "2. 4", "Noise Schedule: Linear dan Cosine")
    para(doc,
         "Noise schedule menentukan seberapa cepat informasi citra hilang seiring "
         "bertambahnya t. Pada schedule linear, beta naik secara linear dari 10^-4 "
         "sampai 0,02 dalam 1000 langkah. Schedule ini dipakai pada makalah DDPM asli "
         "dan menghasilkan alpha_bar pada langkah terakhir sekitar 4 x 10^-5, artinya "
         "sinyal asli praktis hilang total dan x_T benar-benar mendekati noise "
         "Gaussian murni.")
    para(doc,
         "Nichol dan Dhariwal (2021) mengusulkan schedule cosine karena schedule "
         "linear menghancurkan terlalu banyak informasi di awal proses. Pada langkah "
         "awal schedule linear, noise sudah cukup besar sehingga sebagian informasi "
         "hilang sebelum model sempat mempelajarinya. Schedule cosine menjaga "
         "alpha_bar tetap tinggi lebih lama, sehingga kerusakan citra tersebar lebih "
         "merata di sepanjang rentang t.")
    para(doc,
         "Konsekuensi yang perlu dipahami saat membandingkan keduanya: karena "
         "distribusi tingkat noise berbeda, nilai MSE prediksi noise juga bergerak "
         "pada skala yang berbeda. Perbandingan loss antar schedule pada jumlah epoch "
         "yang sama tidak otomatis berarti satu schedule lebih baik, kecuali "
         "perbandingan itu disertai pemeriksaan kualitas sampel.")

    subbab(doc, "2. 5", "Metrik Evaluasi Kualitas Sampel")
    para(doc,
         "Loss pelatihan tidak dapat dipakai sebagai ukuran kualitas sampel, karena "
         "loss hanya mengukur kemampuan model menebak noise, bukan kemiripan "
         "distribusi hasil sampling dengan distribusi data asli. Diperlukan metrik "
         "yang membandingkan dua himpunan citra secara langsung. Tiga metrik dipakai "
         "pada proyek ini, seluruhnya dapat dihitung di CPU tanpa bobot eksternal:")
    bullets(doc, [
        "RBF-MMD^2 (Maximum Mean Discrepancy dengan kernel Gaussian): mengukur "
        "selisih distribusi melalui statistik kernel; makin kecil makin mirip.",
        "Wasserstein-1 intensitas piksel: mengukur jarak distribusi kecerahan piksel; "
        "peka terhadap kontras dan tingkat kegelapan gambar.",
        "Wasserstein-1 magnitudo gradien Sobel: mengukur jarak distribusi kekuatan "
        "tepi; peka terhadap ketajaman struktur.",
    ])
    para(doc,
         "Agar angkanya dapat ditafsirkan, setiap metrik dilaporkan bersama pembanding "
         "internal berupa jarak antara dua paruhan test set asli (Real vs Real). "
         "Pembanding ini berfungsi sebagai lantai praktis: jarak yang lebih kecil dari "
         "lantai berarti dua himpunan citra asli pun tidak dapat dibedakan oleh "
         "metrik tersebut, sehingga selisih di bawah angka itu tidak bermakna.")
    para(doc,
         "FID tidak dipakai. FID memerlukan feature extractor InceptionV3 yang "
         "dilatih pada citra 299 x 299 berwarna; menerapkannya pada citra 28 x 28 "
         "grayscale menuntut proses resize dan replikasi kanal yang mendistorsi "
         "distribusi data, sehingga angka yang dihasilkan terlihat ilmiah tetapi "
         "mengukur artefak interpolasi, bukan kualitas sampel.")


# --------------------------------------------------------------------------
# BAB III
# --------------------------------------------------------------------------

def bab_tiga(doc: Document) -> None:
    bab(doc, "III", "Metodologi")

    subbab(doc, "3. 1", "Lingkungan dan Konfigurasi")
    para(doc,
         "Seluruh eksperimen dijalankan pada satu laptop dengan Windows 11, prosesor "
         "AMD Ryzen 7 8845HS (8 core, 16 thread), dan RAM 16 GB. Tidak ada GPU yang "
         "dipakai; seluruh pelatihan dan sampling berjalan di CPU. Notebook Google "
         "Colab disertakan di repositori agar eksperimen dapat dilanjutkan pada GPU "
         "T4, tetapi seluruh angka pada laporan ini berasal dari eksekusi CPU lokal.")
    table_caption(doc, "Tabel 3.1", "Konfigurasi eksperimen")
    table(doc, ["Parameter", "Nilai"], [
        ["Dataset", "Fashion-MNIST (subset 15.000 citra latih)"],
        ["Ukuran citra", "28 x 28 x 1 kanal (grayscale)"],
        ["Jumlah langkah difusi (T)", "1000"],
        ["Noise schedule", "linear, beta dari 10^-4 sampai 0,02"],
        ["Basis kanal U-Net", "32"],
        ["Dimensi embedding waktu", "128"],
        ["Jumlah parameter", "793.953"],
        ["Batch size", "128"],
        ["Jumlah epoch", "25"],
        ["Optimizer", "AdamW (lr 2 x 10^-4, weight decay 10^-4)"],
        ["Gradient clipping", "norm 1,0"],
    ], widths=[7.0, 8.5])

    table_caption(doc, "Tabel 3.2", "Versi perangkat lunak")
    table(doc, ["Komponen", "Versi"], [
        ["Python", "3.13.2"],
        ["PyTorch", "2.15.0+cpu"],
        ["Torchvision", "0.29.2+cpu"],
        ["Matplotlib", "3.11.2"],
        ["Pillow", "13.0.0"],
        ["Sistem operasi", "Windows 11"],
    ], widths=[7.0, 8.5])

    subbab(doc, "3. 2", "Dataset dan Praproses")
    para(doc,
         "Data diunduh melalui torchvision.datasets.FashionMNIST. Dari 60.000 citra "
         "latih diambil subset 15.000 citra secara deterministik menggunakan "
         "torch.randperm dengan generator ber-seed 42, bukan random.sample yang "
         "bergantung pada state global. Pemilihan subset dilakukan agar satu epoch "
         "selesai dalam hitungan menit di CPU, sehingga siklus percobaan dapat "
         "diulang berkali-kali dalam satu sesi kerja.")
    para(doc,
         "Praproses yang dilakukan hanya dua: konversi citra ke tensor (ToTensor) dan "
         "normalisasi ke rentang [-1, 1] dengan mean 0,5 dan standar deviasi 0,5. "
         "Normalisasi ini diperlukan karena noise Gaussian yang ditambahkan pada "
         "proses maju berpusat di nol; bila data dibiarkan pada rentang [0, 1], model "
         "harus mempelajari bias konstan besar di samping tugas utamanya. Augmentasi "
         "tidak dipakai sama sekali, karena model difusi mempelajari distribusi data "
         "dan pencerminan horizontal pada Fashion-MNIST menciptakan distribusi yang "
         "tidak ada di data uji.")
    para(doc,
         "Data dimuat dengan DataLoader berukuran batch 128 dan drop_last=True, "
         "sehingga satu epoch berisi 117 batch (15.000 dibagi 128 menghasilkan 117 "
         "batch penuh). Nilai num_workers diset 0 karena pada Windows DataLoader "
         "dengan worker proses memakai spawn, dan untuk dataset 21 MB yang sudah "
         "tersimpan lokal overhead spawn lebih besar daripada keuntungan "
         "paralelisasi.")

    subbab(doc, "3. 3", "Arsitektur Model")
    para(doc,
         "Model dibangun dari tiga komponen: embedding waktu sinusoidal, blok "
         "residual, dan modul attention. Komponen dan fungsinya ditunjukkan pada "
         "Tabel 3.3.")
    table_caption(doc, "Tabel 3.3", "Komponen arsitektur DDPM mini")
    table(doc, ["Komponen", "Fungsi", "Keterangan"], [
        ["Sinusoidal embedding", "Mengubah skalar t menjadi vektor", "Dimensi 128"],
        ["Residual block", "Konvolusi + GroupNorm + proyeksi waktu", "8 grup, aktivasi SiLU"],
        ["Downsample", "Menurunkan resolusi spasial", "28 -> 14 -> 7"],
        ["Self-attention", "Menghubungkan bagian citra berjauhan", "Dipasang pada 7 x 7"],
        ["Upsample + skip", "Mengembalikan resolusi", "Konkatenasi dengan jalur turun"],
        ["Output conv", "Prediksi noise epsilon", "1 kanal, 28 x 28"],
    ], widths=[4.2, 7.3, 4.0], size=10)

    para(doc,
         "Alur forward: citra ber-noise x_t berukuran 1 x 28 x 28 masuk ke konvolusi "
         "awal, dinaikkan ke 32 kanal, lalu melewati dua tahap downsample. Pada setiap "
         "blok residual, vektor waktu ditambahkan secara broadcast ke seluruh posisi "
         "spasial. Di bottleneck 7 x 7 dipasang self-attention empat head, lalu jalur "
         "decoder mengembalikan resolusi ke 28 x 28 dengan konkatenasi skip connection "
         "dari jalur encoder. Konvolusi terakhir memetakan 32 kanal kembali ke satu "
         "kanal, menghasilkan prediksi noise dengan bentuk yang sama dengan masukan. "
         "Jumlah parameter yang terverifikasi adalah 793.953.")
    para(doc,
         "Keputusan memakai basis kanal 32, bukan 48 atau 64, diambil setelah "
         "mempertimbangkan biaya komputasi: jumlah operasi konvolusi tumbuh kuadratik "
         "terhadap jumlah kanal, sehingga menaikkan basis dari 32 ke 48 berarti "
         "menambah biaya sekitar 2,25 kali. Pada resolusi 28 x 28 grayscale dengan "
         "subset 15.000 citra, kapasitas 32 kanal sudah cukup menangkap siluet kelas "
         "pakaian, dan kenaikan kapasitas baru bermanfaat bila hasil 25 epoch masih "
         "blur.")

    subbab(doc, "3. 4", "Fungsi Loss dan Proses Pelatihan")
    para(doc,
         "Fungsi loss yang dipakai adalah mean squared error antara noise asli dan "
         "noise prediksi, sesuai bentuk L_simple pada Bab II. Pada setiap iterasi, "
         "satu batch citra bersih diambil, nilai t disampel seragam dari 1 sampai "
         "1000 untuk setiap anggota batch, noise epsilon dibangkitkan, citra ber-noise "
         "dihitung dengan rumus tertutup, lalu jaringan diminta memprediksi epsilon "
         "tersebut dari citra ber-noise dan nilai t.")
    para(doc,
         "Optimizer yang dipakai AdamW dengan learning rate 2 x 10^-4 dan weight decay "
         "10^-4. Gradient clipping pada norma 1,0 diterapkan untuk menjaga kestabilan "
         "pada langkah t kecil, tempat target noise mendominasi sinyal. Mixed "
         "precision hanya diaktifkan bila perangkat adalah CUDA, karena pada CPU "
         "automatic mixed precision tidak memberi percepatan dan justru menambah "
         "risiko nilai NaN.")
    para(doc,
         "Setiap epoch dicatat loss latih rata-rata dan loss validasi pada subset "
         "tetap dengan seed yang sama, sehingga perbandingan antar-epoch tidak "
         "dipengaruhi undian noise yang berbeda. Checkpoint disimpan setiap epoch, "
         "dan checkpoint terbaik dipilih berdasarkan loss validasi terendah. Bobot "
         "EMA dan learning rate scheduler tidak dipakai; keduanya menambah state dan "
         "kompleksitas tanpa jaminan perbaikan pada anggaran 25 epoch di CPU, dan "
         "keputusan itu dicatat sebagai bagian dari batasan, bukan disembunyikan.")

    subbab(doc, "3. 5", "Ablasi Noise Schedule")
    para(doc,
         "Sebagai pengganti tuning hyperparameter, dilakukan ablasi pada noise "
         "schedule karena schedule adalah keputusan desain yang paling sering dibahas "
         "pada literatur DDPM. Dua varian dibandingkan: schedule linear yang dipakai "
         "model utama, dan schedule cosine sebagaimana diusulkan Nichol dan Dhariwal "
         "(2021) dengan parameter s = 0,008.")
    para(doc,
         "Varian cosine diimplementasikan sebagai subclass CosineDDPM yang mewarisi "
         "kelas DDPM dan menghitung ulang seluruh buffer turunan (beta, alpha, "
         "alpha_bar, akar-akar, koefisien posterior, dan koefisien rata-rata "
         "posterior) tanpa mengubah berkas diffusion.py milik rekan tim. Setiap varian "
         "dilatih dengan seed dan urutan data yang identik, lalu checkpoint dan log "
         "disimpan pada direktori terpisah agar checkpoint model utama tidak tertimpa.")
    para(doc,
         "Rencana awal adalah 3 epoch per varian. Run pertama terukur 915,48 detik per "
         "epoch, sehingga 3 epoch untuk dua varian memproyeksikan waktu lebih dari 90 "
         "menit dan melewati batas sesi. Run itu dihentikan secara manual dan "
         "anggaran diturunkan menjadi 2 epoch per varian. Penghentian ini dicatat pada "
         "log sebagai keputusan operator, bukan sebagai kegagalan model, dan angka "
         "yang dilaporkan hanya berasal dari run yang selesai.")

    subbab(doc, "3. 6", "Metode Vibe Coding")
    para(doc,
         "Sesuai panduan tugas, seluruh kode, arsitektur, dan proses debugging "
         "dibangun dengan vibe coding, yaitu berkolaborasi aktif dengan LLM tanpa "
         "menyalin blok kode utuh dari sumber pihak ketiga. LLM berperan sebagai "
         "penyusun draf kode dan penjelas konsep, sedangkan anggota kelompok berperan "
         "sebagai navigator yang menentukan arsitektur, menempelkan konteks kode yang "
         "relevan, menjalankan kode, membaca traceback, dan memutuskan apakah saran "
         "LLM diterima atau ditolak.")
    para(doc,
         "Kolaborasi dilakukan dalam sepuluh sesi bersama Google Gemini. Setiap sesi "
         "menghasilkan satu modul, dan setiap sesi dicatat sebagai satu entri di LOG "
         "INTERAKSI LLM yang diisi langsung setelah sesi selesai, bukan direkonstruksi "
         "di akhir proyek. Setiap entri memuat prompt yang dikirim, alasan pemilihan "
         "prompt, keluaran model, pesan eror bila ada, prompt perbaikan, dan analisis "
         "kelompok.")
    para(doc,
         "Pembagian peran mengikuti modul yang dikerjakan. Sesi 1 sampai 5 (pipeline "
         "data, proses difusi, U-Net, training loop, dan sampling) dikerjakan Faqih "
         "Abdullah. Sesi 6 sampai 10 (evaluasi kuantitatif, ablasi noise schedule, "
         "figur perbandingan, grid schedule, dan verifikasi determinisme) dikerjakan "
         "Mia Rosiana Santoso. Pembagian ini tercermin pada kolom operator di LOG "
         "INTERAKSI LLM dan pada nama penulis setiap commit di repositori.")
    para(doc,
         "Satu sesi, yaitu Sesi #10, tidak memakai percakapan LLM sama sekali. Skrip "
         "verifikasi determinisme ditulis operator untuk menguji klaim yang "
         "disampaikan Gemini pada Sesi #8. Sesi itu tetap dicantumkan di log agar "
         "setiap berkas pada Lampiran B memiliki jejak asal-usul yang jelas, termasuk "
         "ketika asal-usulnya adalah tanpa LLM.")


# --------------------------------------------------------------------------
# BAB IV
# --------------------------------------------------------------------------

def bab_empat(doc: Document) -> None:
    bab(doc, "IV", "Hasil dan Pembahasan")

    subbab(doc, "4. 1", "Hasil Ablasi Noise Schedule")
    para(doc,
         "Kedua varian schedule dilatih dua epoch dengan konfigurasi identik. Hasilnya "
         "ditunjukkan pada Tabel 4.1. Kolom loss berisi rata-rata MSE prediksi noise "
         "pada satu epoch, dan kolom waktu berisi durasi epoch tersebut.")
    table_caption(doc, "Tabel 4.1", "Hasil ablasi noise schedule (2 epoch per varian)")
    table(doc, ["Varian", "Loss epoch 1", "Loss epoch 2", "Waktu epoch 1 (s)",
                "Waktu epoch 2 (s)", "Total (s)"], [
        ["Linear", "0,18872", "0,08593", "911,23", "868,07", "1.779,29"],
        ["Cosine", "0,25580", "0,13699", "854,90", "836,77", "1.691,67"],
    ], widths=[2.4, 2.6, 2.6, 2.7, 2.7, 2.5], size=10)

    figure(doc, FIG + "ablation_noise_schedule.png", "Gambar 4.1",
           "Kurva loss dua varian noise schedule selama dua epoch.", 13.5)

    para(doc,
         "Pola yang terlihat: pada dua epoch pertama, loss varian cosine lebih tinggi "
         "daripada linear, yaitu 0,25580 berbanding 0,18872 pada epoch pertama dan "
         "0,13699 berbanding 0,08593 pada epoch kedua. Laju penurunan relatif kedua "
         "varian sebanding, sekitar 46 persen untuk linear dan 46 persen untuk cosine, "
         "sehingga yang berbeda adalah level loss, bukan kecepatan konvergensi.")
    para(doc,
         "Penjelasan yang paling masuk akal adalah perbedaan distribusi tingkat noise. "
         "Pada schedule cosine, nilai alpha_bar pada langkah-langkah besar lebih kecil "
         "daripada schedule linear, sehingga proporsi piksel yang sudah menjadi noise "
         "pada langkah yang sama berbeda. Karena target regresi adalah noise dengan "
         "skala yang bergantung pada alpha_bar, MSE yang dihasilkan juga bergerak pada "
         "skala berbeda. Perbandingan ini karena itu tidak dapat dibaca sebagai "
         "pernyataan bahwa cosine lebih buruk.")
    para(doc,
         "Waktu per epoch kedua varian setara, yaitu 911 dan 868 detik untuk linear "
         "serta 855 dan 837 detik untuk cosine. Perbedaan sekitar 3 sampai 5 persen "
         "ini bukan efek schedule, karena jumlah parameter kedua varian identik "
         "793.953; selisih itu berasal dari variasi beban CPU antar-run. Yang dapat "
         "diklaim dari sisi rekayasa justru bagian non-angka: subclass CosineDDPM "
         "berhasil menimpa dua belas buffer tanpa menyentuh diffusion.py, dan "
         "checkpoint model utama tidak berubah setelah ablasi dijalankan.")

    subbab(doc, "4. 2", "Hasil Pelatihan Akhir (25 Epoch)")
    para(doc,
         "Model dengan schedule linear dilatih 25 epoch. Loss turun dari 0,16831 pada "
         "epoch pertama menjadi 0,04297 pada epoch ke-24, yaitu penurunan sebesar 74,4 "
         "persen, lalu sedikit naik menjadi 0,04307 pada epoch ke-25. Sebagian nilai "
         "loss ditunjukkan pada Tabel 4.2.")
    table_caption(doc, "Tabel 4.2", "Loss pelatihan pada beberapa epoch")
    table(doc, ["Epoch", "Loss"], [
        ["1", "0,16831"],
        ["5", "0,05708"],
        ["10", "0,04809"],
        ["17", "0,04332"],
        ["24 (terbaik)", "0,04297"],
        ["25", "0,04307"],
    ], widths=[5.0, 5.0])

    figure(doc, FIG + "loss_curve.png", "Gambar 4.2",
           "Kurva loss pelatihan 25 epoch pada CPU.", 13.0)

    para(doc,
         "Penurunan terbesar terjadi pada lima epoch pertama, dari 0,16831 ke 0,05708 "
         "atau sekitar 66 persen. Setelah epoch ke-17, loss mulai mendatar di kisaran "
         "0,043. Pola ini menunjukkan dua hal: model menangkap struktur kasar noise "
         "dengan cepat, dan penambahan epoch pada konfigurasi ini memberi perbaikan "
         "yang makin kecil. Total waktu pelatihan sekitar 35 menit pada CPU.")
    para(doc,
         "Perlu ditegaskan bahwa loss 0,04297 bukan ukuran kualitas gambar. Angka itu "
         "berarti model mampu menebak noise dengan sisa error kuadrat rata-rata "
         "sebesar 0,04297 pada data latih, bukan bahwa citra hasil sampling menyerupai "
         "citra asli. Klaim kualitas harus merujuk pada Subbab 4.3.")
    para(doc,
         "Perkembangan hasil sampling ditunjukkan pada Gambar 4.3. Seluruh baris "
         "dibangkitkan dari noise awal yang sama, karena torch.manual_seed(1234) "
         "di-reset tepat sebelum setiap proses sampling, sehingga perbedaan antar "
         "baris hanya berasal dari perubahan bobot model.")
    figure(doc, FIG + "progression_epochs_1_to_25.png", "Gambar 4.3",
           "Perkembangan sampel dari epoch 1 sampai 25 dengan noise awal yang dikunci.",
           13.0)
    para(doc,
         "Pada epoch pertama hasilnya masih berupa gumpalan abu-abu tanpa struktur. "
         "Pada epoch kelima sampai kesepuluh siluet mulai terbaca, berupa bentuk "
         "memanjang yang menyerupai celana dan blok persegi yang menyerupai tas. Pada "
         "epoch kelima belas sampai kedua puluh lima, item pakaian sudah dapat "
         "dikenali, meskipun tepinya masih lembek dan kontrasnya rendah. Kesan ini "
         "bersifat kualitatif; ukuran kuantitatifnya ada pada subbab berikut.")

    subbab(doc, "4. 3", "Evaluasi Kualitas Gambar")
    para(doc,
         "Evaluasi dijalankan dengan checkpoint terbaik pada 10.000 citra test set. "
         "Tiga metrik dihitung untuk pasangan Real vs Generated, dan masing-masing "
         "dibandingkan dengan lantai Real vs Real yang berasal dari dua paruhan test "
         "set. Hasilnya ditunjukkan pada Tabel 4.3.")
    table_caption(doc, "Tabel 4.3", "Metrik jarak distribusi sampel model terhadap data asli")
    table(doc, ["Metrik", "Real vs Generated", "Real vs Real (lantai)", "Rasio"], [
        ["RBF-MMD^2", "0,038898", "0,007159", "5,4 x"],
        ["Wasserstein-1 intensitas piksel", "0,101793", "0,008048", "12,6 x"],
        ["Wasserstein-1 magnitudo gradien Sobel", "0,042321", "0,004876", "8,7 x"],
    ], widths=[6.6, 3.4, 3.4, 2.0], size=10)

    figure(doc, FIG + "evaluation_metrics.png", "Gambar 4.4",
           "Panel evaluasi kuantitatif: grid sampel 4 x 4, histogram intensitas "
           "piksel, dan histogram magnitudo gradien Sobel, masing-masing dengan "
           "lantai Real vs Real.", 14.0)

    para(doc,
         "Pembacaan angka pada Tabel 4.3: dua paruhan data asli hampir tidak dapat "
         "dibedakan oleh ketiga metrik (MMD 0,007159; W1 piksel 0,008048; W1 Sobel "
         "0,004876), sehingga lantainya rendah dan layak dipakai sebagai pembanding. "
         "Sampel model berada 5,4 kali di atas lantai pada MMD, 12,6 kali pada "
         "intensitas piksel, dan 8,7 kali pada gradien Sobel.")
    para(doc,
         "Histogram pada Gambar 4.4 menjelaskan sumber jarak itu. Sampel generated "
         "menumpuk sangat tajam di intensitas mendekati nol, jauh lebih tajam daripada "
         "data asli, artinya model cenderung menghasilkan citra berkontras rendah "
         "dengan area gelap berlebih. Gradien Sobel relatif lebih dekat karena kedua "
         "distribusi sama-sama didominasi tepi lemah. Pengamatan ini konsisten dengan "
         "tampilan visual sampel yang blur dibandingkan citra asli.")
    para(doc,
         "Selain evaluasi distribusi, dilakukan uji determinisme untuk memastikan "
         "hasil dapat diulang. Grid sampel yang dihasilkan ulang dari checkpoint yang "
         "sama dengan seed dan jumlah sampel yang sama identik secara bit-exact, "
         "dibuktikan dengan perbandingan hash berkas PNG. Namun grid dengan jumlah "
         "sampel berbeda tidak identik, meskipun seed awal sama, karena forward pass "
         "U-Net pada CPU tidak bit-exact antar-ukuran batch. Selisih sekecil 1,31 x "
         "10^-6 pada satu forward pass teramplifikasi oleh 1000 langkah sampling yang "
         "autoregresif. Konsekuensinya, angka metrik pada batch besar dan gambar "
         "ilustrasi pada batch kecil tidak boleh diperlakukan sebagai objek yang sama.")

    subbab(doc, "4. 4", "Uji Pembangkit Gambar")
    para(doc,
         "Uji visual dilakukan dengan membandingkan data asli test set dan hasil "
         "sampling model pada satu kanvas, serta membandingkan sampel dua varian "
         "schedule dengan noise awal yang sama.")
    figure(doc, FIG + "real_vs_generated.png", "Gambar 4.5",
           "Perbandingan data asli (baris atas) dan hasil sampling model (baris "
           "bawah), 6 kolom, seed 1234, T = 1000.", 14.5)
    para(doc,
         "Gambar 4.5 disusun dua baris dan enam kolom. Baris atas berisi enam citra "
         "asli dari test set, satu citra per kelas, dengan label kelas dituliskan. "
         "Baris bawah berisi enam sampel pertama hasil sampling dengan seed 1234, "
         "tanpa label dan tanpa seleksi pascasampling. Kedua baris sengaja dipisah "
         "dengan jarak lebar agar pembaca tidak menyimpulkan bahwa kolom ke-i adalah "
         "pasangan gambar asli dan hasil generasinya; model dilatih unconditional, "
         "sehingga tidak ada hubungan kolom antara kedua baris.")
    para(doc,
         "Secara visual, sampel baris bawah sudah memperlihatkan bentuk global yang "
         "dapat dikenali: ada siluet sepatu bot, tas, celana, dan atasan. Namun "
         "dibandingkan baris atas, sampel tersebut lebih blur, tepinya bergerigi, dan "
         "kontrasnya lebih rendah. Pengamatan ini sejalan dengan angka pada Tabel 4.3 "
         "dan tidak boleh ditulis sebagai bukti bahwa model berhasil menyamai data "
         "asli.")
    para(doc,
         "Satu koreksi tercatat pada sesi ini. Kode pertama menghasilkan hanya empat "
         "kelas unik dari enam slot, karena cabang pengisian sisa slot berjalan "
         "sebelum seluruh kelas ditemukan, sehingga klaim satu sampel per kelas pada "
         "caption belum benar. Cabang itu dibuang sehingga setiap slot wajib berasal "
         "dari kelas berbeda, dan run kedua menghasilkan enam kelas unik dalam 69,03 "
         "detik.")
    figure(doc, FIG + "ablation_schedule_grid.png", "Gambar 4.6",
           "Grid sampel dua varian schedule dengan noise awal yang sama: linear "
           "(atas) dan cosine (bawah).", 14.0)
    para(doc,
         "Gambar 4.6 membandingkan sampel model linear dan cosine dengan seed yang "
         "sama. Perbedaan yang tampak adalah sampel cosine cenderung lebih gelap dan "
         "strukturnya sedikit lebih tegas. Namun arah perbedaan visual ini berlawanan "
         "dengan angka metrik pada sesi ablasi, yang menunjukkan MMD linear lebih "
         "rendah daripada cosine. Enam gambar tanpa penilaian berbutir tidak cukup "
         "untuk menyimpulkan schedule mana yang lebih baik, sehingga figur ini "
         "diposisikan sebagai pelengkap angka, bukan penggantinya.")
    para(doc,
         "Ada satu jebakan teknis pada penyusunan figur ini yang perlu dicatat. "
         "Fungsi bantu pemuatan checkpoint selalu membangun objek DDPM dengan buffer "
         "linear, karena field beta_schedule pada konfigurasi tidak dibaca oleh "
         "diffusion.py. Bila baris cosine dibangkitkan lewat fungsi bantu itu, hasil "
         "sampling akan memakai schedule linear tetapi diberi label cosine, yaitu "
         "figur yang salah tanpa terlihat salah. Karena itu baris cosine dibangun "
         "dengan memuat bobot ke DDPMUNet lalu memasangkannya dengan CosineDDPM "
         "secara eksplisit, dan metadata jumlah langkah dibaca dari berkas riwayat "
         "ablasi karena checkpoint ablation tidak menyimpan objek konfigurasi.")

    subbab(doc, "4. 5", "Pembahasan dan Keterbatasan")
    para(doc,
         "Tiga hal dapat diklaim dari hasil di atas. Pertama, pipeline DDPM dari nol "
         "berjalan dan dapat diulang: pelatihan 25 epoch selesai tanpa divergensi, "
         "loss turun 74,4 persen, dan sampling menghasilkan grid citra yang "
         "reproduksibel secara bit-exact pada seed dan jumlah sampel yang sama. Kedua, "
         "ablasi noise schedule berhasil dijalankan tanpa menyentuh berkas milik rekan "
         "tim, dengan artefak terisolasi penuh. Ketiga, evaluasi kuantitatif "
         "menghasilkan baseline yang dapat dipakai untuk perbandingan berikutnya, "
         "lengkap dengan lantai Real vs Real sebagai acuan penafsiran.")
    para(doc,
         "Sebaliknya, beberapa hal tidak dapat diklaim. Model ini bukan model "
         "conditional, sehingga tidak dapat diminta menghasilkan kelas tertentu. Angka "
         "MMD dan Wasserstein tidak dapat dibandingkan langsung dengan literatur, "
         "karena metriknya dihitung sendiri tanpa feature extractor terlatih. Ablasi "
         "dua epoch tidak cukup untuk menyimpulkan schedule terbaik. Dan klaim bahwa "
         "enam sampel pada figur identik dengan enam sampel pertama batch besar sudah "
         "diuji dan terbukti tidak benar, sehingga figur tidak boleh dipakai sebagai "
         "bukti statistik.")
    para(doc,
         "Keterbatasan anggaran komputasi menjelaskan sebagian besar jarak tersebut. "
         "Dengan 793.953 parameter, subset 15.000 citra, dan 25 epoch, model hanya "
         "melihat sekitar 1,75 juta contoh citra ber-noise sepanjang pelatihan. Model "
         "DDPM pada literatur dilatih pada ratusan ribu citra selama ratusan ribu "
         "langkah, dengan kapasitas puluhan juta parameter. Jarak 5 sampai 13 kali di "
         "atas lantai karena itu bukan kegagalan metode, melainkan konsekuensi dari "
         "anggaran yang dipilih secara sadar agar seluruh eksperimen selesai di CPU.")
    para(doc,
         "Pelajaran utama dari proses vibe coding terletak pada kualitas konteks, "
         "bukan pada kualitas permintaan. Empat dari lima eror nyata pada Sesi #1 "
         "sampai #5 berakar pada satu hal yang sama, yaitu konteks kode tidak lengkap "
         "di dalam prompt. LLM tidak dapat menebak nama field (data_dir berbanding "
         "data_root), nama kelas (UNet berbanding DDPMUNet), atau parameter konstruktor "
         "yang tidak diberikan. Setelah signature verbatim ditempelkan ke prompt, kode "
         "langsung tersambung. Sesi #6 sampai #8 menguatkan pola itu dari sisi "
         "sebaliknya: dengan signature dan isi berkas relevan ditempelkan, ketiga sesi "
         "berjalan tanpa satu pun eror kode. Sesi #9 lalu memberi batas atas aturan "
         "tersebut, karena prompt pertama hanya menyebut nama fungsi tanpa signature, "
         "dan hasilnya dua eror berurutan. Kesimpulan operasionalnya: tempelkan "
         "signature dan isi berkas, bukan ringkasan atau deskripsi.")


# --------------------------------------------------------------------------
# BAB V
# --------------------------------------------------------------------------

def bab_lima(doc: Document) -> None:
    bab(doc, "V", "Kesimpulan dan Saran")

    subbab(doc, "5. 1", "Kesimpulan")
    numbered(doc, [
        "DDPM mini berhasil diimplementasikan dari nol pada Fashion-MNIST tanpa "
        "pustaka diffusion siap pakai. Model terdiri atas 793.953 parameter, dilatih "
        "25 epoch pada CPU, dan seluruh rangkaian dari pemuatan data sampai sampling "
        "dapat dijalankan ulang dari satu repositori.",
        "Pelatihan berjalan stabil. Loss turun dari 0,16831 pada epoch pertama menjadi "
        "0,04297 pada epoch ke-24, atau 74,4 persen, lalu mendatar di sekitar 0,043 "
        "sampai epoch terakhir.",
        "Ablasi dua epoch menunjukkan loss schedule cosine lebih tinggi daripada "
        "linear (0,25580 berbanding 0,18872 pada epoch pertama; 0,13699 berbanding "
        "0,08593 pada epoch kedua). Perbedaan ini terutama berasal dari skala target "
        "noise yang berbeda antar schedule, sehingga belum dapat disimpulkan schedule "
        "mana yang menghasilkan sampel lebih baik.",
        "Secara kuantitatif, distribusi sampel masih berbeda dari data asli: RBF-MMD^2 "
        "0,038898 (5,4 kali lantai), Wasserstein-1 intensitas piksel 0,101793 (12,6 "
        "kali lantai), dan Wasserstein-1 gradien Sobel 0,042321 (8,7 kali lantai). "
        "Loss pelatihan yang rendah tidak dapat dipakai sebagai bukti kualitas sampel.",
        "Hasil sampling dapat direproduksi secara bit-exact pada grid dengan seed dan "
        "jumlah sampel yang sama, tetapi tidak identik apabila jumlah sampel diubah, "
        "karena forward pass pada CPU tidak bit-exact antar-ukuran batch.",
    ])

    subbab(doc, "5. 2", "Saran")
    numbered(doc, [
        "Menambah jumlah epoch atau memperbesar subset data, karena loss baru mendatar "
        "di akhir pelatihan dan kapasitas model belum terbukti menjadi batas.",
        "Menaikkan kapasitas U-Net, misalnya basis kanal 48 atau 64, lalu "
        "membandingkan loss dan metrik sampel untuk mengetahui apakah jarak 5 sampai "
        "13 kali di atas lantai dapat dipersempit.",
        "Menjalankan ablasi schedule sampai jumlah epoch yang setara dengan pelatihan "
        "utama dan menghitung metrik sampel, bukan hanya loss, agar kesimpulan tentang "
        "schedule dapat dipertanggungjawabkan.",
        "Mengatasi masalah kontras dengan penyesuaian pada tahap sampling, misalnya "
        "memakai schedule sampling yang lebih halus atau mengkalibrasi skala keluaran "
        "jaringan, lalu mengukur ulang Wasserstein-1 intensitas piksel.",
        "Menambahkan kondisi label kelas (conditional DDPM) agar model dapat diminta "
        "menghasilkan kelas tertentu, sekaligus memakai metrik berbasis fitur terlatih "
        "pada domain grayscale agar hasilnya dapat dibandingkan dengan literatur.",
    ])
