# LOG INTERAKSI LLM — KELOMPOK 2 — MINI DDPM FASHION-MNIST

> **Aturan pengisian:** satu sesi dengan LLM = satu entri. Diisi langsung setelah sesi selesai.
> Setiap entri wajib punya tautan sesi chat yang masih aktif.
> Jangan menulis ulang di akhir proyek — kronologi asli yang dinilai.
>
> **Bentuk entri:** setiap sesi didokumentasikan sebagai tangkapan layar percakapan
> beserta deskripsinya. Prompt verbatim yang panjang tidak disalin ulang ke sini; isinya
> dapat dibaca langsung pada tangkapan layar dan pada tautan percakapan.

**Nama Kelompok:** Kelompok 2 (CAK4KBB3 — Generative AI)

**Anggota:**
- Faqih Abdullah — Prompt Engineer & LLM Navigator + Training Loop & Hyperparameter Tuning
- Mia Rosiana Santoso — Data Pipeline & Preprocessing + Lead Documentarian & Error Handler

**Model:** Mini DDPM (Denoising Diffusion Probabilistic Model) — Fashion-MNIST 28×28, dibangun dari nol tanpa library diffusion siap pakai.
**Akun LLM yang dipakai:** Google Gemini

**Daftar isi sesi:**

| # | Tanggal | Target Modul | Operator | Status |
|---|---|---|---|---|
| 1 | 23/11/2026 | `src/data.py` — `get_dataset` | Faqih | LULUS (1 error) |
| 2 | 23/11/2026 | `src/data.py` — `get_dataloader` + `check_batch` | Faqih | LULUS |
| 3 | 23/11/2026 | `src/diffusion.py` — kelas `DDPM` | Faqih | LULUS |
| 4 | 23/11/2026 | `src/model.py` — U-Net DDPM | Faqih | LULUS |
| 5 | 23/11/2026 | `src/train.py` + `src/sample.py` | Faqih | LULUS (4 error) |
| 6 | 25/11/2026 | `src/evaluate.py` — evaluasi kuantitatif | Mia | LULUS (1 error) |
| 7 | 25/11/2026 | `src/ablation.py` — ablasi noise schedule | Mia | LULUS (epoch 3 ke 2) |
| 8 | 26/11/2026 | `src/figures.py` — figur asli vs sampling | Mia | LULUS (koreksi stratifikasi) |
| 9 | 26/11/2026 | `src/figures_ablation.py` — grid linear vs cosine | Mia | LULUS (2 error) |
| 10 | 26/11/2026 | `src/verify_seed_n128.py` — verifikasi determinisme | Mia | LULUS (tanpa sesi LLM) |

---

## Sesi #1 — 23/11/2026

**Modul:** `src/data.py` — `get_dataset` | **Operator:** Faqih Abdullah
**Tautan:** https://share.gemini.google/dlPvjwM0Z1KQ (satu percakapan untuk Sesi #1–#3)

![Gambar 1. Percakapan Gemini Sesi #1 sampai #3](deliverable/bukti/14-gemini-sesi1-3.png)

Percakapan dibuka dengan tes koneksi singkat, lalu prompt pertama meminta
`get_dataset(cfg, train=True)` untuk Fashion-MNIST dan menanyakan tiga hal: alasan
normalisasi ke rentang [−1, 1], cara mengambil subset 15.000 citra secara deterministik,
dan apakah augmentasi diperlukan. Gemini menjawab bahwa normalisasi [−1, 1] menyelaraskan
skala data dengan noise Gaussian N(0, I) sehingga `q(x_t|x_0)` tetap seimbang di semua t;
subset diambil lewat `torch.Generator().manual_seed(seed)` dan `torch.randperm` agar tidak
bergantung state RNG global; augmentasi ditolak karena flip horizontal menciptakan
distribusi yang tidak ada pada data uji. Kode yang diberikan memakai `ToTensor()` +
`Normalize((0.5,), (0.5,))` lalu dibungkus `Subset`.

Uji jalan memunculkan `AttributeError: 'Config' object has no attribute 'data_dir'` —
nama field config sebenarnya `data_root`. Kesalahan kedua muncul saat dataset terunduh dua
kali karena `root="data"` adalah path relatif terhadap direktori kerja. Perbaikan dari
Gemini: fungsi `_resolve_data_root()` yang mengikat path ke `PROJECT_ROOT` dari
`config.py` dan membuat folder sebelum torchvision menulis ke sana. Hasil akhir: 117 batch,
shape `(128, 1, 28, 28)`, mean −0,4584, std 0,6909, `STATUS: LULUS`.

---

## Sesi #2 — 23/11/2026

**Modul:** `src/data.py` — `get_dataloader` + `check_batch` | **Operator:** Faqih Abdullah
**Tautan:** https://share.gemini.google/dlPvjwM0Z1KQ (percakapan sama, prompt ke-2 dan ke-3)

Percakapan pada sesi ini sama dengan Sesi #1, lihat Gambar 1.

Prompt kedua meminta `get_dataloader` dan fungsi `check_batch` untuk sanity check, dengan
tiga pertanyaan: keamanan `num_workers > 0` di Windows, konsekuensi `drop_last=True` yang
membuang 24 citra per epoch, dan apakah `shuffle` masih relevan ketika target latih berupa
noise acak. Gemini menjelaskan bahwa DataLoader di Windows memakai start method `spawn`
sehingga worker harus meng-import ulang modul dan rawan hang; untuk dataset 21 MB yang
sudah di-cache, overhead itu lebih besar daripada keuntungan paralelisasi, jadi
`num_workers=0`. `drop_last=True` dipilih agar batch sisa berukuran 24 tidak membuat
statistik loss per step bergerigi. `check_batch` mengumpulkan seluruh anomali ke dalam
daftar lalu mencetak status di akhir, bukan berhenti pada `assert` pertama.

Tidak ada error pada sesi ini. Keluaran uji: 117 batch, shape `(128, 1, 28, 28)`,
rentang [−1, 1], sepuluh label unik, `STATUS: LULUS`.

---

## Sesi #3 — 23/11/2026

**Modul:** `src/diffusion.py` — kelas `DDPM` | **Operator:** Faqih Abdullah
**Tautan:** https://share.gemini.google/dlPvjwM0Z1KQ (percakapan sama, prompt ke-4)

Percakapan pada sesi ini sama dengan Sesi #1, lihat Gambar 1.

Prompt ketiga meminta kelas `DDPM` dengan seluruh koefisien noise schedule sebagai buffer
dan menanyakan mengapa schedule linear β 1e-4 sampai 0,02 dengan T = 1000 yang dipilih,
bukan nilai lain. Gemini menjawab bahwa pada T = 1000 schedule tersebut menghasilkan
ᾱ_T sekitar 4·10⁻⁵, artinya sinyal asli praktis hilang di t = T dan x_T benar-benar
mendekati N(0, I) — prasyarat agar sampling boleh dimulai dari noise murni. Jika β_end
terlalu kecil, x_T belum menjadi noise murni dan hasil sampling berkabut; jika terlalu
besar, training tidak stabil di t kecil.

Kelas yang dihasilkan menyimpan `betas`, `alphas_cumprod`, `alphas_cumprod_prev`, dan
`posterior_variance` lewat `register_buffer`, sedangkan `q_sample` memakai reparametrization
trick sehingga satu batch dapat memakai nilai t berbeda secara paralel. Tidak ada error.
Sanity check internal menunjukkan std di t = 0 sebesar 0,9992 (mendekati std x₀ = 1,0011)
dan std di t = 999 tepat 1,0000, membuktikan kedua ujung schedule bekerja benar.

---

## Sesi #4 — 23/11/2026

**Modul:** `src/model.py` — U-Net DDPM | **Operator:** Faqih Abdullah
**Tautan:** https://share.gemini.google/x6krWUrccnLp

![Gambar 2. Percakapan Gemini Sesi #4](deliverable/bukti/15-gemini-sesi4.png)

Prompt keempat meminta arsitektur U-Net untuk memprediksi noise dan menanyakan alasan
pemilihan U-Net dibanding arsitektur lain, alasan keberadaan skip connection, dan mengapa
downsampling berhenti di resolusi 7×7. Gemini menjawab bahwa tugas model adalah regresi per
piksel sehingga dibutuhkan keluaran beresolusi penuh yang sejajar dengan input; skip
connection menjaga detail spasial halus agar tidak hilang di bottleneck; dan 28 ke 14 ke 7
berhenti di dua tahap karena 7 tidak dapat dibagi dua tanpa padding yang mengubah domain
data.

Kode yang dihasilkan memuat `SinusoidalPositionEmbeddings` (bukan `nn.Embedding`, karena t
adalah nilai kontinu berurutan), `ResBlock` dengan GroupNorm dan SiLU, serta
`SelfAttention2d` empat head hanya di bottleneck. Catatan penting: jawaban Gemini memakai
`base_ch=48` dan `time_emb_dim=192` dengan 1.782.289 parameter, sedangkan `src/config.py`
memakai 32 dan 128. Setelah diseragamkan ke `Config()`, jumlah parameter sebenarnya
**793.953** dan itulah model yang dilatih. Tidak ada error eksekusi; shape masukan dan
keluaran sama-sama `(4, 1, 28, 28)`.

---

## Sesi #5 — 23/11/2026

**Modul:** `src/train.py` + `src/sample.py` | **Operator:** Faqih Abdullah
**Tautan permintaan awal:** https://share.gemini.google/EnVN44jYNafs
**Tautan perbaikan:** `6VbG50aT86E9`, `YtTIJQBwQ0gY`, `miBXTd38leD3`, `GjBM4PxUxflz`

![Gambar 3. Percakapan Gemini Sesi #5](deliverable/bukti/16-gemini-sesi5.png)

Sesi terpanjang karena menangani empat error berturut-turut. Prompt awal meminta training
loop dan skrip sampling, sekaligus menanyakan mengapa validasi loss tetap dipertahankan
ketika target latih berupa noise acak. Jawaban Gemini: seed untuk t dan ε di-fix saat
evaluasi sehingga val loss deterministik dan dapat dibandingkan antar-epoch; tanpa itu
angkanya berayun hanya karena sampel t berbeda. Grid progres antar-epoch memakai noise awal
identik dengan alasan yang sama.

Empat error yang benar-benar muncul di konsol: (1) `ImportError: cannot import name 'UNet'`
karena nama kelas sebenarnya `DDPMUNet`; (2) `AttributeError: 'Config' object has no
attribute 'checkpoint_dir'` karena field config bernama `ckpt_dir`; (3)
`ModuleNotFoundError: No module named 'config'` akibat konflik impor relatif versus absolut;
(4) kegagalan import path `src` ketika skrip dijalankan langsung. Semua dikonsultasikan ke
Gemini dan dicatat apa adanya. Setelah perbaikan, smoke test lulus dan training penuh 25
epoch berjalan: loss 0,16831 turun ke 0,04307 dengan titik terbaik 0,04297 pada epoch 24,
sekitar 80 detik per epoch di CPU.

---

## Sesi #6 — 25/11/2026

**Modul:** `src/evaluate.py` — evaluasi kuantitatif | **Operator:** Mia Rosiana Santoso
**Tautan:** https://share.gemini.google/QMM0U3W3ZDe0

![Gambar 4. Percakapan Gemini Sesi #6](deliverable/bukti/17-gemini-sesi6.png)

Prompt meminta evaluasi kuantitatif yang dapat dijalankan di CPU dan secara eksplisit
menanyakan apakah FID layak dipakai pada citra 28×28 grayscale. Gemini menilai FID tidak
layak karena resize 28 ke 299 dan replikasi channel membuat yang terukur justru artefak
interpolasi, lalu mengusulkan tiga metrik alternatif: RBF-MMD pada ruang piksel,
Wasserstein-1 pada intensitas piksel, dan Wasserstein-1 pada magnitudo gradien Sobel.
Histogram intensitas ditolak sebagai satu-satunya metrik karena hanya membaca distribusi
marginal.

Kode `evaluate.py` yang dihasilkan memuat `compute_rbf_mmd` (kernel RBF multi-sigma),
`_hist_wasserstein_1d` (jarak CDF 32 bin), dan `_sobel_gradient_magnitude`. Satu error
muncul: `FileNotFoundError` pada `checkpoints/ddpm_best.pt` karena path absolut milik rekan
tim. Setelah path disesuaikan, evaluasi berjalan 53 menit di CPU dan menghasilkan MMD
0,038898 terhadap lantai Real vs Real 0,007159, pixel W1 0,101793 terhadap 0,008048, dan
Sobel W1 0,042321 terhadap 0,004876.

---

## Sesi #7 — 25/11/2026

**Modul:** `src/ablation.py` — ablasi noise schedule | **Operator:** Mia Rosiana Santoso
**Tautan:** https://share.gemini.google/mvsNfSQKek01

![Gambar 5. Percakapan Gemini Sesi #7](deliverable/bukti/18-gemini-sesi7.png)

Pemeriksaan repo sebelum menulis prompt menemukan bahwa field `beta_schedule` di
`config.py` tidak dibaca berkas mana pun — `DDPM.__init__` meng-hardcode
`torch.linspace`. Artinya pilihan schedule linear belum punya dasar eksperimen. Prompt
kemudian meminta ablasi linear versus cosine dengan syarat `src/diffusion.py` tidak boleh
disentuh, sehingga varian cosine harus datang dari subclass. Dua belas nama buffer
didaftarkan verbatim di prompt agar Gemini tidak menebak nama buffer yang harus dihitung
ulang.

Hasilnya `CosineDDPM(DDPM)` yang menghitung `alpha_bar` cosine dengan `s = 0,008`,
meng-clamp `betas` ke [1e-4, 0,999], lalu menimpa dua belas buffer induk dan melempar
`KeyError` bila nama buffer tidak ditemukan. Rencana awal tiga epoch per varian dipangkas
menjadi dua karena satu epoch memakan sekitar 915 detik. Hasil run final: linear epoch 2
loss 0,08593, cosine epoch 2 loss 0,13699 — schedule linear unggul pada anggaran dua epoch.

---

## Sesi #8 — 26/11/2026

**Modul:** `src/figures.py` — figur asli vs sampling | **Operator:** Mia Rosiana Santoso
**Tautan:** https://share.gemini.google/cKH8zn52Mdc6 (permintaan ulang; tautan asli `NhHSVgoMabeC` sudah mati)

![Gambar 6. Percakapan Gemini Sesi #8](deliverable/bukti/19-gemini-sesi8.png)

Dua dari tiga item brief Sesi 8 sudah tertutup sesi sebelumnya, sehingga sesi ini
difokuskan pada satu figur yang belum ada: grid perbandingan data asli versus hasil
sampling. Prompt mendaftar isi `report/figures/` secara verbatim agar Gemini tidak membuat
ulang berkas yang sudah ada, dan menyebutkan bahwa `_extract_real_images()` tidak
mengembalikan label kelas sehingga pemilihan sampel stratifikasi harus ditulis sendiri.

Kode `figures.py` yang dihasilkan memuat `_select_stratified_real_samples`,
`build_comparison_grid` (2 × n kolom, label kelas di baris atas), dan `main()` yang memuat
checkpoint lalu memanggil `generate_with_fixed_noise` dengan `fixed_seed=1234`. Run pertama
menghasilkan figur dengan hanya empat kelas unik karena cabang `overflow_items` mengisi slot
sebelum semua kelas ditemukan; operator menghapus cabang itu sehingga run kedua benar-benar
memuat enam kelas berbeda. Waktu eksekusi 72 detik. Pada sesi ini Gemini juga mengklaim enam
sampel pertama identik dengan batch N = 128 — klaim itu dicatat sebagai belum terverifikasi
dan kemudian diuji pada Sesi #10.

---

## Sesi #9 — 26/11/2026

**Modul:** `src/figures_ablation.py` — grid linear vs cosine | **Operator:** Mia Rosiana Santoso
**Tautan:** https://share.gemini.google/gKj1cVhSwtWU

![Gambar 7. Percakapan Gemini Sesi #9](deliverable/bukti/20-gemini-sesi9.png)

Sesi ini melengkapi figur ablasi: `ablation_noise_schedule.png` dari Sesi #7 hanya memuat
kurva loss, belum sampel. Prompt menyebutkan signature fungsi yang sudah ada
(`generate_with_fixed_noise`, `load_checkpoint_and_models`, `CosineDDPM`) agar kode baru
kompatibel. Dua error muncul saat uji: `TypeError: generate_with_fixed_noise() got an
unexpected keyword argument 'cfg'` dan `KeyError: 'cfg'` — keduanya karena signature fungsi
ditebak tanpa membaca berkas sumber lebih dulu.

Perbaikan mengarahkan pemanggilan ke signature sebenarnya. Lingkungan eksekusi dibangun
ulang (`py -3.13 -m venv` lalu torch CPU, torchvision, matplotlib) karena instalasi awal
mengalami `ReadTimeoutError` dari `download.pytorch.org`. Hasil akhir: sampling linear
123,07 detik, cosine 84,61 detik, total 208,14 detik, keluaran
`report/figures/ablation_schedule_grid.png` 54.752 byte, exit code 0.

---

## Sesi #10 — 26/11/2026

**Modul:** `src/verify_seed_n128.py` — verifikasi determinisme | **Operator:** Mia Rosiana Santoso
**Tautan:** tidak ada tautan; sesi dijalankan tanpa percakapan LLM

Sesi ini lahir dari klaim Gemini pada Sesi #8 yang belum terbukti: bahwa enam sampel pertama
dengan `fixed_seed=1234` identik piksel demi piksel dengan enam sampel pertama pada batch
N = 128 karena `DDPMUNet` memakai GroupNorm. Klaim menggantung seperti itu tidak boleh
dibiarkan di laporan, sehingga operator menulis skrip verifikasi sendiri tanpa konsultasi
LLM dan mencatatnya sebagai sesi tanpa tautan.

Skrip `verify_seed_n128.py` (123 baris) melakukan sampling dengan N = 6 lalu N = 128,
membandingkan enam sampel pertama, merender ulang grid dan membandingkan `sha256`. Hasil:
grid **reproducible bit-exact** (sha256 identik, 820 × 2160), tetapi enam sampel pertama
dengan N = 6 **tidak** identik dengan N = 128 — selisih float maksimum 0,9925 dan 4.662 dari
4.704 piksel (99,1 persen) berbeda setelah kuantisasi 8-bit. Temuan ini membantah klaim
Sesi #8 dan dicatat sebagai koreksi.

---

## Hasil Akhir Training (Bukti Fungsionalitas)

Training penuh 25 epoch pada CPU selesai tanpa error. Loss turun dari 0,16831 pada epoch 1
menjadi 0,04297 pada epoch 24 (terbaik) dan 0,04307 pada epoch 25 — penurunan 74,4 persen
dengan waktu sekitar 80 detik per epoch. Riwayat lengkap tersimpan di
`logs/train_history.json`, kurva di `report/figures/loss_curve.png`, dan grid progres
antar-epoch di `report/figures/progression_epochs_1_to_25.png`.

## Ringkasan Pola Interaksi

Sepuluh sesi menghasilkan tiga belas berkas di `src/`. Pola yang konsisten: prompt selalu
menyebutkan konteks yang sudah ada di repo sebelum meminta kode baru, pertanyaan "mengapa"
diajukan bersamaan dengan permintaan kode, dan setiap error konsol disalin utuh lalu
dikonsultasikan. Dari sepuluh sesi, tujuh memunculkan error nyata (sembilan kasus total),
dua sesi berjalan bersih pada percobaan pertama, dan satu sesi dijalankan tanpa LLM sebagai
verifikasi klaim. Dua jawaban Gemini dikoreksi di sisi operator: jumlah parameter pada
Sesi #4 dan stratifikasi kelas pada Sesi #8.
