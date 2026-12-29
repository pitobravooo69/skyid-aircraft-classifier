<div align="center">

# ✈️ SkyID

### Identifikasi Otomatis Jenis Pesawat Sipil dan Militer untuk Mendukung Pemantauan Lalu Lintas Udara Menggunakan CNN, EfficientNetV2-B0, dan ConvNeXt-Tiny

[![Streamlit App](https://img.shields.io/badge/Streamlit-Live%20Demo-FF4B4B?logo=streamlit&logoColor=white)](https://skyid-pesawat.streamlit.app)
![Python](https://img.shields.io/badge/Python-3.10%20|%203.12-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.16+-FF6F00?logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-3-D00000?logo=keras&logoColor=white)
![Best Accuracy](https://img.shields.io/badge/Best%20Accuracy-98.08%25-brightgreen)
![Models](https://img.shields.io/badge/Models-3%20%2B%20Ensemble-blue)
![Classes](https://img.shields.io/badge/Classes-8-purple)
![License](https://img.shields.io/badge/License-MIT-yellow)

**Final Exam Machine Learning 2026 · Laboratorium Informatika, Universitas Muhammadiyah Malang**

🔗 **Live Demo:** https://skyid-pesawat.streamlit.app

</div>

---

## 📑 Daftar Isi

1. [Deskripsi Proyek](#-1-deskripsi-proyek)
2. [Dataset](#-2-dataset)
3. [Arsitektur Model](#️-3-arsitektur-model)
4. [Strategi Training & Peningkatan Akurasi](#️-4-strategi-training--peningkatan-akurasi)
5. [Hasil Evaluasi](#-5-hasil-evaluasi)
6. [Performa per Kelas](#-6-performa-per-kelas)
7. [Analisis Error](#-7-analisis-error)
8. [Kelebihan & Kekurangan Tiap Model](#️-8-kelebihan--kekurangan-tiap-model)
9. [Fitur Web App](#-9-fitur-web-app)
10. [Instalasi](#-10-instalasi)
11. [Cara Penggunaan](#-11-cara-penggunaan)
12. [Live Demo](#-12-live-demo)
13. [Struktur Proyek](#-13-struktur-proyek)
14. [Teknologi](#️-14-teknologi)
15. [Pengembangan Selanjutnya](#-15-pengembangan-selanjutnya)
16. [Referensi](#-16-referensi)
17. [Pembuat, Lisensi & Kontak](#-17-pembuat-lisensi--kontak)

---

## 🎯 1. Deskripsi Proyek

### Latar belakang

Langit Indonesia diisi campuran pesawat **sipil** (Airbus, Boeing, ATR) dan **militer** (F-16, Sukhoi, C-130, serta
pesawat latih Grob dan KAI). Di bandara dan pangkalan udara, pengenalan jenis pesawat masih banyak dilakukan
**secara visual oleh manusia**. Cara ini lambat, bergantung pada pengalaman petugas, dan rawan salah, karena banyak
pesawat yang bentuknya sangat mirip, misalnya Airbus A320 vs Boeing 737, atau F-16 vs Sukhoi jika dilihat dari kejauhan.

### Rumusan masalah

1. Bagaimana mengenali jenis pesawat dari sebuah foto secara **otomatis, cepat, dan akurat**?
2. Seberapa besar keuntungan **transfer learning** dibandingkan CNN yang dilatih dari nol, jika datanya terbatas?
3. Arsitektur mana yang memberi keseimbangan terbaik antara **akurasi** dan **ukuran model**?

### Tujuan

- Membangun model klasifikasi citra pesawat **8 kelas**.
- Membandingkan **tiga model deep learning**: CNN from scratch (baseline), EfficientNetV2-B0, dan ConvNeXt-Tiny.
- Meningkatkan akurasi dengan augmentasi, class weight, fine-tuning, dan **ensemble**.
- Menyediakan **aplikasi web** yang bisa menjelaskan prediksinya dengan **Grad-CAM (Explainable AI)**.

### 🌟 Sorotan proyek

- ✅ 3 model deep learning + 1 ensemble, dibandingkan pada test set yang sama (678 gambar)
- ✅ Akurasi terbaik **98,08%** (F1 macro 0,9815) dari ensemble EfficientNetV2-B0 + ConvNeXt-Tiny
- ✅ XAI **Grad-CAM** untuk melihat bagian gambar yang menjadi dasar keputusan model
- ✅ **Kategori operasional Sipil/Militer** beserta perannya (jet penumpang, tempur, angkut, latih)
- ✅ **Target lock**: kotak penanda ala HUD di area yang paling diperhatikan model, dihitung dari Grad-CAM
- ✅ **Log pemantauan** seperti menara kontrol, plus galeri contoh dataset yang bisa langsung dicoba tanpa upload
- ✅ **Uji ketahanan kondisi kamera**: jarak jauh, blur, kabut, gelap, dan noise, dengan kurva ketahanan tiap model
- ✅ Dataset diunduh otomatis dari Mendeley Data di dalam notebook, jadi tidak perlu download manual
- ✅ Bobot model disimpan dalam float16 (lebih kecil dan aman untuk GitHub), lalu arsitekturnya disusun ulang di web app
- ✅ Deploy gratis di Streamlit Community Cloud

---

## 📊 2. Dataset

### Informasi dataset

| | |
|---|---|
| **Nama** | Aircraft Image Dataset |
| **Sumber** | [Mendeley Data](https://data.mendeley.com/datasets/mdmczsr5fy) · DOI [10.17632/mdmczsr5fy.1](https://doi.org/10.17632/mdmczsr5fy.1) |
| **Pembuat** | Rachmat Dwi Putra & Aditya Firman Ihsan, Telkom University (2025) |
| **Lisensi** | CC BY 4.0 |
| **Jumlah** | **4.520 gambar**, **8 kelas** |
| **Tipe** | Foto RGB pesawat (JPG/PNG), ukuran bervariasi |
| **Preprocessing** | Sisi terpanjang diperkecil ke 512 px saat diunduh, lalu di-resize ke **224×224** saat training |
| **Ketentuan modul** | ✅ Memenuhi syarat data gambar Final Exam v2.2 (minimal 3.000 gambar & 3 kelas) |

### Distribusi kelas & pembagian data

Data dibagi secara **stratified** (proporsi tiap kelas sama di semua bagian) dengan seed 42:
**70% train (3.164) · 15% validation (678) · 15% test (678)**.

| Kelas | Jenis | Total | Test | Persentase |
|---|---|---:|---:|---:|
| Airbus | Jet penumpang sipil | 586 | 88 | 13,0% |
| ATR | Turboprop regional sipil | 592 | 89 | 13,1% |
| Boeing | Jet penumpang sipil | 612 | 92 | 13,5% |
| C130 | Angkut militer | 600 | 90 | 13,3% |
| F16 | Pesawat tempur | 510 | 76 | 11,3% |
| Grob | Pesawat latih | 527 | 79 | 11,7% |
| KAI | Pesawat latih/tempur ringan | 509 | 76 | 11,3% |
| Sukhoi | Pesawat tempur | 584 | 88 | 12,9% |
| **Total** | | **4.520** | **678** | **100%** |

```
Boeing  ██████████████████████████  612
ATR     █████████████████████████   592
C130    █████████████████████████   600
Airbus  █████████████████████████   586
Sukhoi  █████████████████████████   584
Grob    ██████████████████████      527
F16     █████████████████████       510
KAI     █████████████████████       509
```

![Distribusi kelas](assets/class_distribution.png)
![Contoh gambar tiap kelas](assets/samples.png)

### ⚖️ Penanganan ketidakseimbangan kelas

Kelas terbesar (Boeing, 612) dan terkecil (KAI, 509) berselisih sekitar 20%. Ketidakseimbangannya ringan, tetapi tetap
ditangani dengan **class weight** (`compute_class_weight("balanced")`), sehingga kelas yang lebih sedikit diberi bobot lebih besar:

| Kelas | Bobot (≈) | | Kelas | Bobot (≈) |
|---|---|---|---|---|
| KAI | 1,11 | | Airbus | 0,96 |
| F16 | 1,11 | | ATR | 0,95 |
| Grob | 1,07 | | C130 | 0,94 |
| Sukhoi | 0,97 | | Boeing | 0,92 |

Augmentasi dilakukan **on-the-fly** (dibuat ulang setiap batch, tidak disimpan ke disk), jadi tidak ada file tambahan dan
rasio data asli : augmentasi tetap di bawah batas 1:4.

---

## 🏗️ 3. Arsitektur Model

Ketiga model punya "kepala" klasifikasi yang sama. Yang berbeda hanya **backbone** (ekstraktor fitur):

```
Input 224×224×3 (piksel 0–255)
        │
   ┌────▼─────┐
   │ Backbone │   ← CNN buatan sendiri / EfficientNetV2-B0 / ConvNeXt-Tiny
   └────┬─────┘
        │ feature map
GlobalAveragePooling2D ("gap")
        │
     Dropout
        │
Dense(8, softmax) ("pred")  →  probabilitas 8 kelas
```

Nama layer `gap` dan `pred` dipakai ulang oleh web app untuk menghitung **Grad-CAM**.

### 1️⃣ CNN from scratch (baseline)

```
Rescaling(1/255)
Blok 1: [Conv3×3(32)  → BN → ReLU] ×2 → MaxPool     112×112×32
Blok 2: [Conv3×3(64)  → BN → ReLU] ×2 → MaxPool      56×56×64
Blok 3: [Conv3×3(128) → BN → ReLU] ×2 → MaxPool      28×28×128
Blok 4: [Conv3×3(256) → BN → ReLU] ×2                28×28×256
GAP → Dropout(0.4) → Dense(8, softmax)
```

- **1,18 juta parameter**, bobot awal acak (tanpa pengetahuan sebelumnya)
- Disusun sendiri sebagai **pembanding dasar**, untuk mengukur manfaat transfer learning
- Training 1 tahap: Adam (lr 1e-3), maksimal 40 epoch dengan EarlyStopping (patience 7)

### 2️⃣ EfficientNetV2-B0

- Dikembangkan Google (Tan & Le, 2021). Memakai blok **Fused-MBConv** di layer awal (lebih cepat di GPU) dan
  **MBConv + Squeeze-and-Excitation** di layer akhir, serta *compound scaling* untuk menyeimbangkan kedalaman, lebar,
  dan resolusi.
- **5,93 juta parameter**, pre-trained ImageNet, normalisasi input bawaan (`include_preprocessing=True`)
- Dropout 0,3 di head. Fine-tuning membuka **60 layer terakhir**.

### 3️⃣ ConvNeXt-Tiny

- Dikembangkan Meta AI (Liu et al., 2022). Ini CNN murni yang "dimodernisasi" mengikuti desain Vision Transformer:
  kernel **depthwise 7×7** (bidang pandang lebar), **LayerNorm**, aktivasi **GELU**, desain *inverted bottleneck*,
  dan *layer scale*.
- **27,83 juta parameter**, pre-trained ImageNet, normalisasi input bawaan
- Dropout 0,3 di head. Fine-tuning membuka **40 layer terakhir**.

### ➕ Ensemble (EfficientNetV2-B0 + ConvNeXt-Tiny)

Probabilitas kedua model pre-trained dirata-rata: `p = (p_effnet + p_convnext) / 2`. CNN baseline tidak diikutkan,
karena akurasinya jauh lebih rendah dan justru akan menurunkan hasil gabungan.

---

## ⚙️ 4. Strategi Training & Peningkatan Akurasi

| Pengaturan | Nilai |
|---|---|
| Ukuran input | 224 × 224 |
| Batch size | 32 |
| Loss | Sparse categorical cross-entropy |
| Optimizer | Adam |
| Callback | EarlyStopping (`restore_best_weights`), ReduceLROnPlateau (×0,3), CSVLogger |
| Hardware | Google Colab, GPU NVIDIA T4 |

**Training 2 tahap (EfficientNetV2-B0 & ConvNeXt-Tiny)**

| Tahap | Yang dilatih | Learning rate | Epoch maks |
|---|---|---|---|
| 1. Head training | Hanya GAP-Dropout-Dense (backbone dibekukan) | 1e-3 | 8 |
| 2. Fine-tuning | N layer terakhir backbone (BatchNorm tetap beku) | 1e-5 | 15 |

Learning rate kecil di tahap 2 menjaga supaya fitur ImageNet yang sudah bagus tidak "rusak", tetapi tetap bisa
menyesuaikan diri ke bentuk pesawat.

**Teknik peningkatan akurasi (modul poin 4c)**

| Teknik | Tujuan |
|---|---|
| Transfer learning + fine-tuning | Memakai fitur visual dari jutaan gambar ImageNet |
| Augmentasi: flip horizontal, rotasi ±5%, zoom ±15%, translasi ±10%, kontras & brightness ±15% | Variasi sudut, jarak, dan pencahayaan foto |
| Class weight | Menyeimbangkan kelas yang lebih sedikit |
| Dropout + EarlyStopping | Mencegah overfitting |
| **Ensemble** | Menggabungkan dua model yang kesalahannya berbeda |

---

## 📈 5. Hasil Evaluasi

Semua angka diukur pada **test set berisi 678 gambar** yang tidak pernah dilihat model saat training.

### 🏆 Perbandingan keseluruhan

| Peringkat | Model | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | Salah | Parameter | Ukuran bobot | Waktu training |
|:---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 🥇 | **Ensemble (EffNet + ConvNeXt)** | **0,9808** | **0,9819** | **0,9813** | **0,9815** | **13** | – | 67,7 MB | – |
| 🥈 | ConvNeXt-Tiny | 0,9764 | 0,9781 | 0,9771 | 0,9772 | 16 | 27,83 jt | 55,7 MB | 25,4 menit |
| 🥉 | EfficientNetV2-B0 | 0,9572 | 0,9596 | 0,9587 | 0,9585 | 29 | 5,93 jt | 12,0 MB | 24,7 menit |
| 4 | CNN from scratch | 0,8378 | 0,8596 | 0,8371 | 0,8380 | 110 | 1,18 jt | 2,4 MB | 32,9 menit |

```
Akurasi test set
Ensemble          ████████████████████████████████████████████████▉  98,08%
ConvNeXt-Tiny     ████████████████████████████████████████████████▊  97,64%
EfficientNetV2-B0 ███████████████████████████████████████████████▊   95,72%
CNN from scratch  █████████████████████████████████████████▉         83,78%
```

![Perbandingan metrik](assets/metrics_comparison.png)

### 📉 Kurva training (accuracy & loss)

Garis putus-putus menandai awal tahap fine-tuning.

#### CNN from scratch
![Kurva training CNN from scratch](assets/history_cnn_scratch.png)

#### EfficientNetV2-B0
![Kurva training EfficientNetV2-B0](assets/history_efficientnetv2b0.png)

#### ConvNeXt-Tiny
![Kurva training ConvNeXt-Tiny](assets/history_convnext_tiny.png)

---

## 🎯 6. Performa per Kelas

### F1-score

| Kelas | CNN | EfficientNetV2-B0 | ConvNeXt-Tiny | Ensemble | Terbaik |
|---|---:|---:|---:|---:|---|
| Airbus | 0,793 | 0,897 | 0,935 | **0,948** | Ensemble |
| ATR | 0,781 | 0,983 | **0,989** | **0,989** | ConvNeXt / Ensemble |
| Boeing | 0,758 | 0,885 | 0,942 | **0,952** | Ensemble |
| C130 | 0,876 | **0,994** | 0,983 | **0,994** | EffNet / Ensemble |
| F16 | 0,700 | 0,961 | **0,987** | **0,987** | ConvNeXt / Ensemble |
| Grob | 0,949 | **0,994** | 0,987 | **0,994** | EffNet / Ensemble |
| KAI | 0,974 | 0,993 | **1,000** | **1,000** | ConvNeXt / Ensemble |
| Sukhoi | 0,873 | 0,960 | **0,994** | 0,989 | ConvNeXt |

### Recall (berapa persen gambar tiap kelas yang dikenali dengan benar)

| Kelas | CNN | EfficientNetV2-B0 | ConvNeXt-Tiny | Ensemble |
|---|---:|---:|---:|---:|
| Airbus | 80,7% | 94,3% | 89,8% | 93,2% |
| ATR | 94,4% | 98,9% | 98,9% | 98,9% |
| Boeing | 75,0% | 83,7% | 97,8% | 96,7% |
| C130 | 82,2% | 100% | 97,8% | 100% |
| F16 | **55,3%** | 96,1% | 98,7% | 98,7% |
| Grob | 93,7% | 98,7% | 98,7% | 98,7% |
| KAI | 98,7% | 98,7% | 100% | 100% |
| Sukhoi | 89,8% | 96,6% | 100% | 98,9% |

**Ringkasan:**
- **Kelas termudah:** KAI dan Grob. Bentuknya khas sebagai pesawat latih kecil, dan F1 ≥ 0,95 di semua model.
- **Kelas tersulit:** Airbus dan Boeing. F1-nya paling rendah di semua model pre-trained (0,885–0,952).
- **Kelas yang paling diuntungkan transfer learning:** F16. Recall-nya naik dari 55,3% (CNN) menjadi 98,7% (ConvNeXt).

---

## 🔍 7. Analisis Error

![Confusion matrix keempat model](assets/confusion_matrices.png)

### Pola kesalahan terbanyak

| Aktual → Prediksi | CNN | EfficientNetV2-B0 | ConvNeXt-Tiny | Ensemble |
|---|---:|---:|---:|---:|
| Boeing → Airbus | 10 | **14** | 2 | 3 |
| Airbus → Boeing | 8 | 5 | **9** | 6 |
| F16 → Sukhoi | **13** | 2 | 1 | 0 |
| Sukhoi → F16 | 1 | 3 | 0 | 1 |
| Boeing → ATR | **13** | 1 | 0 | 0 |
| F16 → ATR | 9 | 1 | 0 | 1 |
| **Total salah** | **110** | **29** | **16** | **13** |

### CNN from scratch

- Kesalahannya **menyebar ke banyak pasangan kelas**. Ini tanda fitur yang dipelajari masih kasar, misalnya
  hanya "ada sayap dan badan pesawat".
- **Bias ke kelas ATR:** precision ATR hanya 0,667, artinya sepertiga prediksi "ATR" sebenarnya kelas lain
  (13 Boeing, 9 F16, 7 Airbus, dan 7 C130 ditebak sebagai ATR). Model cenderung lari ke kelas ini saat ragu.
- **F16 paling lemah** (recall 55,3%): 13 gambar F16 ditebak Sukhoi. Keduanya sama-sama jet tempur dengan
  siluet ramping, dan detail pembedanya (jumlah mesin, bentuk ekor) terlalu halus untuk dipelajari dari nol
  dengan ±3.160 gambar.

### EfficientNetV2-B0

- 29 kesalahan, dan **19 di antaranya (66%) adalah pasangan Airbus ↔ Boeing**.
- Arah dominannya **Boeing → Airbus (14 gambar)**, sehingga recall Boeing hanya 83,7%.
- Pasangan jet tempur hampir terpecahkan: F16 ↔ Sukhoi tinggal 5 kesalahan.

### ConvNeXt-Tiny

- Hanya 16 kesalahan, dan **9 di antaranya Airbus → Boeing**. Arahnya **berlawanan** dengan EfficientNet.
- Kernel 7×7 yang lebar membantu menangkap bentuk keseluruhan pesawat, sehingga Boeing hampir selalu benar
  (recall 97,8%) dan Sukhoi serta KAI 100% benar.

### Ensemble

- Karena kesalahan kedua model **arahnya berlawanan**, rata-rata probabilitasnya saling mengoreksi.
  Kesalahan Airbus ↔ Boeing turun menjadi **9**, dibandingkan 19 (EfficientNet) dan 11 (ConvNeXt).
- Total kesalahan tinggal **13 dari 678 gambar (1,9%)**, dan 9 di antaranya masih pasangan Airbus–Boeing.

![Contoh salah prediksi](assets/misclassified.png)

> 💡 **Temuan penting:** sumber kesalahan utama model pre-trained bukan pesawat militer, melainkan **dua jet
> penumpang yang memang hampir kembar**. Perbedaan Airbus dan Boeing ada di detail kecil, misalnya bentuk hidung,
> jendela kokpit, ujung sayap (*winglet*), dan posisi roda. Detail ini mudah hilang saat foto diperkecil ke 224×224
> atau diambil dari jauh.

### 🌫️ Uji ketahanan terhadap kondisi kamera

Kamera pemantau di bandara tidak selalu menghasilkan foto jernih. Untuk mengukurnya, 8 foto contoh (1 per kelas,
dari `assets/samples.png`) diberi gangguan buatan dalam 6 tingkat, dari tingkat 0 (asli) sampai tingkat 5 (paling berat).
Angka di tabel adalah **jumlah foto yang masih ditebak benar dari 8 foto** di setiap tingkat:

| Gangguan (tingkat 0 → 5) | ConvNeXt-Tiny | EfficientNetV2-B0 | Ensemble | CNN |
|---|---|---|---|---|
| Jarak jauh (skala 1.0 → 0.15) | 8 · 7 · 5 · 4 · 3 · 2 | 7 · 6 · 4 · 2 · 0 · 0 | 8 · 6 · 4 · 2 · 2 · 0 | 7 · 6 · 4 · 0 · 0 · 0 |
| Blur (radius 0 → 10) | 8 · 8 · 6 · 2 · 2 · 1 | 7 · 7 · 5 · 6 · 3 · 2 | 8 · 7 · 6 · 3 · 3 · 2 | 7 · 6 · 1 · 1 · 1 · 2 |
| Kabut / hujan (kepekatan 0 → 0.85) | 8 · 8 · 8 · 8 · 8 · 8 | 7 · 7 · 7 · 7 · 7 · 5 | 8 · 8 · 7 · 7 · 7 · 7 | 7 · 6 · 5 · 3 · 1 · 1 |
| Gelap (kecerahan 1.0 → 0.1) | 8 · 8 · 8 · 8 · 8 · 8 | 7 · 7 · 7 · 6 · 5 · 6 | 8 · 8 · 7 · 7 · 8 · 8 | 7 · 7 · 5 · 4 · 1 · 1 |
| Noise sensor (sigma 0 → 80) | 8 · 8 · 8 · 7 · 4 · 3 | 7 · 7 · 6 · 5 · 5 · 2 | 8 · 8 · 7 · 6 · 6 · 2 | 7 · 5 · 2 · 1 · 1 · 1 |

**Temuan:**
- **ConvNeXt-Tiny paling tahan terhadap kabut dan gelap.** Semua 8 foto tetap benar, bahkan di kecerahan 10%.
  Ini kemungkinan karena LayerNorm dan kernel 7×7 yang lebar membuatnya lebih mengandalkan **bentuk** pesawat
  daripada warna atau kontras.
- **Jarak jauh adalah kondisi tersulit untuk semua model.** Saat pesawat hanya 15% dari ukuran foto, model
  terbaik hanya benar 2 dari 8. Ini batas nyata model klasifikasi biasa, dan menjadi alasan sistem pemantauan
  nyata perlu deteksi objek (crop pesawat dulu, baru diklasifikasi).
- **EfficientNetV2-B0 sedikit lebih tahan blur berat** daripada ConvNeXt (tingkat 3: 6 vs 2 foto benar).
- **Ensemble tidak selalu yang terbaik saat ada gangguan.** Ensemble terbaik di test set normal, tetapi di
  kondisi kabut atau gelap justru "terseret" oleh EfficientNet yang lebih lemah. Untuk kondisi cuaca buruk,
  ConvNeXt-Tiny tunggal lebih bisa diandalkan.
- **CNN from scratch paling rapuh.** Akurasinya turun drastis di semua jenis gangguan, karena tanpa pre-training
  fitur yang dipelajarinya masih bergantung pada warna dan tekstur permukaan.

> ⚠️ Uji ini hanya memakai 8 foto, sebagian mungkin termasuk data training, jadi hasilnya bersifat **ilustrasi
> pola**, bukan angka statistik. Uji yang sama bisa dicoba langsung dengan foto apa pun di tab **🌫️ Uji Ketahanan**
> pada web app.

### Overfitting?

Pencegahan overfitting dilakukan dengan augmentasi on-the-fly, Dropout, EarlyStopping (`restore_best_weights`),
dan pembekuan BatchNorm saat fine-tuning. Akurasi yang tinggi pada test set (data yang tidak pernah dilihat
saat training) menunjukkan model mampu melakukan generalisasi. Hubungan train vs validation per epoch bisa
dilihat di kurva training pada [bagian 5](#-kurva-training-accuracy--loss).

---

## ⚖️ 8. Kelebihan & Kekurangan Tiap Model

| Model | Kelebihan | Kekurangan | Cocok untuk |
|---|---|---|---|
| **CNN from scratch** | Sangat kecil (2,4 MB), arsitektur sederhana dan mudah dijelaskan | Akurasi paling rendah (83,8%), bias ke kelas ATR, lemah di F16 | Pembanding dasar, perangkat yang sangat terbatas |
| **EfficientNetV2-B0** | Ringan (12 MB) dengan akurasi tinggi (95,7%), training paling cepat | Sering menebak Boeing sebagai Airbus | Aplikasi mobile atau server kecil |
| **ConvNeXt-Tiny** | Model tunggal paling akurat (97,6%), kuat menangkap detail bentuk | 4,7× lebih besar dan lebih berat dijalankan | Server dengan sumber daya cukup |
| **Ensemble** | Akurasi tertinggi (98,1%), kesalahan kedua model saling menutupi | Butuh menjalankan 2 model (67,7 MB total) | Hasil paling andal (default di web app) |

---

## 🎨 9. Fitur Web App

### 🎛️ Tampilan dan Kontrol
- **4 tema yang bisa diganti dengan sekali klik** (pojok kanan atas): Langit, Senja, Aurora (gelap), dan Tropis.
  Warna grafik, target lock, dan ilustrasi header ikut berubah sesuai tema
- Tanpa sidebar: semua pengaturan ada di **bar kontrol** di bawah header (pilih model, Grad-CAM, target lock,
  jumlah kelas teratas)
- **Layar loading** bertema pesawat saat aplikasi pertama dibuka, dan indikator **"Sedang memproses…"** dengan
  pesawat yang mengorbit setiap kali model sedang menghitung
- **Animasi transisi**: pesawat menyapu layar saat tema diganti, dan pesawat kecil terbang melintasi panel saat
  berpindah tab
- Header beranimasi: pesawat terbang di atas globe yang berputar, satelit mengorbit, dan angka akurasi yang menghitung naik
- **Galeri armada** di tab Prediksi: 8 kartu pesawat (kategori, peran, F1 ensemble). Klik tombol "Coba" dan hasilnya
  langsung keluar tanpa perlu mencari foto
- Isi awal tiap tab: **radar** (Log Pemantauan), **papan skor model** ala papan jadwal bandara (Bandingkan Model), dan
  **pratinjau 5 gangguan kamera** (Uji Ketahanan)
- Pemandangan bandara di dasar halaman dengan pesawat yang lepas landas, warnanya mengikuti tema
- Panduan 3 langkah di tab Prediksi (pilih foto → tiket hasil → alasan model) supaya alur pemakaian mudah dipahami
- Hasil prediksi tampil sebagai **tiket identifikasi** yang keluar seperti dari mesin cetak; nama pesawat muncul
  huruf demi huruf seperti papan keberangkatan bandara, lalu diberi **cap status** ala stempel paspor
  (LOCKED / TRACKING / UNCERTAIN)

### 🔍 Prediksi
- Upload foto (JPG, PNG, BMP, WEBP), **ambil foto langsung dari kamera**, atau pilih dari **8 foto contoh
  dataset** bawaan (berguna saat demo, tanpa perlu mencari foto)
- **Target lock**: dari heatmap Grad-CAM ConvNeXt-Tiny dibuat kotak bracket ala HUD di area yang paling
  diperhatikan model, dengan label `TARGET LOCK · KELAS · KEYAKINAN`. Area di luar target digelapkan
- Pilih model: CNN, EfficientNetV2-B0, ConvNeXt-Tiny, atau Ensemble (default)
- Tiket hasil berisi nama kelas, kategori, persentase keyakinan, dan waktu proses
- Grafik probabilitas **top-k** (3–8 kelas, bisa diatur)
- **Kategori operasional**: Sipil/Militer beserta peran (jet penumpang, turboprop, tempur, angkut, latih).
  Probabilitas kelas dijumlahkan per kategori, jadi walaupun model ragu antara F16 dan Sukhoi, ia tetap bisa
  yakin bahwa itu **pesawat tempur militer**
- **Peringatan** jika keyakinan < 50% (foto kurang jelas atau bukan salah satu dari 8 kelas)
- Mode Ensemble menampilkan tabel prediksi masing-masing model
- Deskripsi singkat tiap jenis pesawat

### 📋 Log Pemantauan
- Setiap prediksi tercatat seperti log menara kontrol: waktu UTC, jenis pesawat, kategori dan peran,
  keyakinan, status (LOCKED/TRACKING/UNCERTAIN), dan model
- Ringkasan jumlah pesawat **sipil vs militer**, rata-rata keyakinan, dan jumlah prediksi yang tidak yakin
- Grafik pesawat terdeteksi per kategori, **unduh log sebagai CSV**, dan tombol hapus log

### ⚔️ Bandingkan Model (satu foto, semua model)
- Satu foto diprediksi oleh **CNN, EfficientNetV2-B0, ConvNeXt-Tiny, dan Ensemble** sekaligus
- Indikator **kesepakatan model**: hijau jika semua sepakat, kuning jika berbeda (foto sulit)
- Grafik batang berkelompok berisi probabilitas kelas teratas per model
- Tabel prediksi utama dan kandidat ke-2 tiap model
- Grad-CAM ketiga model berdampingan, masing-masing untuk kelas tebakannya sendiri

### 🌫️ Uji Ketahanan Kondisi Kamera
- Simulasi 5 kondisi nyata kamera pemantau: **jarak jauh, blur, kabut/hujan, gelap/malam, dan noise sensor**
- **Slider manual**: foto asli dan foto yang sudah diberi gangguan ditampilkan berdampingan, lalu ditunjukkan
  apakah prediksi tiap model masih benar (✅/❌) dan berapa perubahan probabilitasnya
- **Kurva ketahanan otomatis**: satu jenis gangguan diuji di 6 tingkat untuk keempat model sekaligus, lalu
  ditampilkan grafik probabilitas kelas benar dan tabel "mulai salah di tingkat berapa"
- Pengguna bisa menentukan kelas sebenarnya dari foto (default: tebakan ensemble pada foto asli)

### 🔥 Explainable AI: Grad-CAM
- Heatmap bagian gambar yang paling memengaruhi prediksi
- Pada mode Ensemble, heatmap ditampilkan untuk kedua model berdampingan

### 📊 Evaluasi Model (hasil test set)
- Kartu akurasi tiap model dan penanda model terbaik (F1 macro)
- Tabel accuracy, precision, recall, F1, parameter, dan ukuran
- Grafik F1-score per kelas (interaktif)
- **Confusion matrix interaktif** untuk model yang dipilih
- Kurva training dan contoh gambar yang salah diprediksi

### 🗂️ Dataset
- Sitasi dan lisensi dataset, distribusi kelas, pembagian data, dan contoh gambar

---

## 🚀 10. Instalasi

### Prasyarat
- Python **3.10–3.12**
- pip atau **PDM**
- RAM ± 2 GB (ketiga model dimuat bersamaan)
- GPU tidak diperlukan untuk menjalankan web app

### Langkah 1: Clone repository
```bash
git clone https://github.com/pitobravooo69/skyid-aircraft-classifier.git
cd skyid-aircraft-classifier
```

### Langkah 2: Install dependensi

**Dengan PDM (sesuai materi praktikum)**
```bash
pdm install
```

**Dengan pip**
```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`requirements.txt` otomatis memilih versi TensorFlow yang sesuai sistem operasi: `tensorflow-cpu` di Linux/server,
dan `tensorflow==2.16.2` di Mac Intel (versi terakhir yang mendukung x86_64).

### Langkah 3: Pastikan file model tersedia
File berikut sudah ada di repo, jadi tidak perlu diunduh terpisah:
```
models/cnn_scratch.weights.npz
models/efficientnetv2b0.weights.npz
models/convnext_tiny.weights.npz
models/metadata.json
models/metrics.json
```

---

## 💻 11. Cara Penggunaan

### Menjalankan web app di komputer sendiri
```bash
pdm run start                 # dengan PDM
# atau
streamlit run app.py          # dengan pip / venv
```
Buka **http://localhost:8501** di browser.

### Langkah di aplikasi
```
1. (Opsional) pilih tema di pojok kanan atas, lalu di bar kontrol pilih model (default: Ensemble) dan jumlah kelas teratas
2. Tab "Prediksi" → upload foto, pilih "Kamera", atau klik "Coba" di galeri armada
3. Lihat tiket hasil, target lock, grafik probabilitas, dan heatmap Grad-CAM
   → semua prediksi tercatat di tab "Log Pemantauan"
4. Tab "Bandingkan Model" → lihat tebakan ketiga model + ensemble untuk satu foto
5. Tab "Uji Ketahanan" → geser slider gangguan, atau klik "Jalankan uji 6 tingkat"
6. Tab "Evaluasi Model" → bandingkan metrik test set dan confusion matrix
```

### Melatih ulang model
1. Buka `notebooks/training_aircraft.ipynb` di **Google Colab**, lalu pilih runtime **T4 GPU**.
2. Klik **Runtime → Run all**. Notebook akan:
   - mengunduh dataset dari Mendeley Data secara otomatis;
   - memvalidasi gambar, membagi data, dan melatih ketiga model;
   - membuat grafik serta tabel evaluasi;
   - menyimpan semua hasil ke `MyDrive/hasil_training.zip`.
3. Salin isi folder `models/` (file `.npz` dan `.json`) dan `assets/` dari zip tersebut ke repo ini.

### Contoh pemakaian model di Python
File `.keras` lengkap tersedia di `hasil_training.zip` hasil notebook:
```python
import json
import numpy as np
import tensorflow as tf
import keras
from PIL import Image

meta = json.load(open("models/metadata.json"))
model = keras.models.load_model("convnext_tiny.keras", compile=False)

img = np.asarray(Image.open("pesawat.jpg").convert("RGB"))
x = tf.image.resize(img, (224, 224))[None, ...]        # piksel 0–255, tanpa normalisasi manual
prob = model.predict(x, verbose=0)[0]

idx = int(prob.argmax())
print(f"Prediksi: {meta['class_names'][idx]} ({prob[idx]:.1%})")
```

---

## 🌐 12. Live Demo

### 🎉 Coba sekarang: **https://skyid-pesawat.streamlit.app**

- ✅ Prediksi dari upload foto atau kamera
- ✅ 4 pilihan model, termasuk ensemble
- ✅ Heatmap Grad-CAM
- ✅ Perbandingan semua model pada satu foto
- ✅ Uji ketahanan: jarak jauh, blur, kabut, gelap, dan noise
- ✅ Kategori operasional Sipil/Militer
- ✅ Target lock + log pemantauan + galeri contoh dataset
- ✅ Dashboard evaluasi model

**Tips:** gunakan foto dengan pesawat terlihat utuh dan cukup besar, misalnya dari situs foto penerbangan atau
foto sendiri di bandara. App yang lama tidak dibuka akan "tidur". Klik tombol untuk membangunkannya, lalu
tunggu sekitar 1 menit sampai siap. Prediksi pertama tiap model agak lambat karena model baru dimuat.

---

## 📁 13. Struktur Proyek

```
skyid-aircraft-classifier/
├── app.py                          # Web app Streamlit (prediksi, bandingkan model, uji ketahanan, Grad-CAM, evaluasi)
├── models/
│   ├── cnn_scratch.weights.npz     # Bobot CNN from scratch (float16)
│   ├── efficientnetv2b0.weights.npz# Bobot EfficientNetV2-B0 (float16)
│   ├── convnext_tiny.weights.npz   # Bobot ConvNeXt-Tiny (float16)
│   ├── metadata.json               # Nama kelas, ukuran input, split, jumlah data
│   └── metrics.json                # Hasil evaluasi test set (dibaca oleh web app)
├── .streamlit/config.toml          # Tema dasar Streamlit (tema lain diatur di app.py)
├── assets/                         # Grafik hasil training & evaluasi
│   ├── examples/                   # 8 foto contoh (1 per kelas) untuk galeri di web app
│   ├── class_distribution.png
│   ├── samples.png
│   ├── history_cnn_scratch.png
│   ├── history_efficientnetv2b0.png
│   ├── history_convnext_tiny.png
│   ├── metrics_comparison.png
│   ├── confusion_matrices.png
│   └── misclassified.png
├── notebooks/
│   └── training_aircraft.ipynb     # Notebook training lengkap (Google Colab)
├── requirements.txt                # Dependensi (dipakai Streamlit Cloud)
├── pyproject.toml                  # Konfigurasi PDM + script `pdm run start`
├── LICENSE
└── README.md
```

**Kenapa bobot disimpan sebagai `.npz` float16?** File `.keras` ConvNeXt-Tiny berukuran ±110 MB, di atas batas
GitHub (100 MB). Bobot disimpan dalam float16 (setengah ukuran, 55,7 MB), lalu web app menyusun ulang arsitektur
yang sama dan memuat bobot tersebut. Selisih prediksinya dengan model asli < 0,0002, dan kelas yang diprediksi
selalu sama. Cara ini juga membuat app tidak bergantung pada versi TensorFlow yang sama persis dengan Colab.

---

## 🛠️ 14. Teknologi

| Kategori | Teknologi |
|---|---|
| Deep learning | ![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?logo=tensorflow&logoColor=white) ![Keras](https://img.shields.io/badge/Keras-D00000?logo=keras&logoColor=white) |
| Web app | ![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white) ![Altair](https://img.shields.io/badge/Altair-1F77B4) |
| Data | ![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white) ![Pandas](https://img.shields.io/badge/Pandas-150458?logo=pandas&logoColor=white) ![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white) ![Pillow](https://img.shields.io/badge/Pillow-3776AB) |
| Visualisasi | ![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C) ![Seaborn](https://img.shields.io/badge/Seaborn-4C72B0) |
| Training | ![Google Colab](https://img.shields.io/badge/Google%20Colab-F9AB00?logo=googlecolab&logoColor=white) GPU NVIDIA T4 |
| Package & deploy | ![PDM](https://img.shields.io/badge/PDM-AC75D7) ![GitHub](https://img.shields.io/badge/GitHub-181717?logo=github&logoColor=white) ![Streamlit Cloud](https://img.shields.io/badge/Streamlit%20Cloud-FF4B4B?logo=streamlit&logoColor=white) |

---

## 🔮 15. Pengembangan Selanjutnya

**Untuk meningkatkan akurasi**
1. Menambah data jet sipil (Airbus & Boeing) per seri, misalnya A320 vs 737, supaya model belajar detail pembedanya.
2. Memakai resolusi input lebih tinggi (mis. 320×320), agar detail hidung, kokpit, dan winglet tidak hilang.
3. *Test-time augmentation*: memprediksi gambar asli + versi flip, lalu merata-ratakan hasilnya.
4. Augmentasi cuaca (kabut, gelap, blur) saat training. Uji ketahanan menunjukkan EfficientNetV2-B0 dan CNN
   masih lemah di kondisi ini.

**Untuk aplikasi nyata**
5. **Deteksi objek** (mis. YOLO), supaya bisa mengenali beberapa pesawat dalam satu foto atau video CCTV bandara.
6. Kelas **"bukan pesawat / tidak dikenal"**, supaya foto di luar 8 kelas tidak dipaksa masuk salah satu kelas.
7. Konversi ke **TensorFlow Lite** (EfficientNetV2-B0) untuk aplikasi mobile.

---

## 📚 16. Referensi

**Dataset**
- Putra, R. D., & Ihsan, A. F. (2025). *Aircraft Image Dataset* (Version 1). Mendeley Data. https://doi.org/10.17632/mdmczsr5fy.1

**Arsitektur & metode**
- Tan, M., & Le, Q. V. (2021). EfficientNetV2: Smaller Models and Faster Training. *ICML 2021*. https://arxiv.org/abs/2104.00298
- Liu, Z., Mao, H., Wu, C.-Y., Feichtenhofer, C., Darrell, T., & Xie, S. (2022). A ConvNet for the 2020s. *CVPR 2022*. https://arxiv.org/abs/2201.03545
- Selvaraju, R. R., et al. (2017). Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization. *ICCV 2017*. https://arxiv.org/abs/1610.02391
- Deng, J., et al. (2009). ImageNet: A Large-Scale Hierarchical Image Database. *CVPR 2009*.

**Tools**
- TensorFlow & Keras: https://www.tensorflow.org · https://keras.io
- Streamlit: https://docs.streamlit.io

---

## 👥 17. Pembuat, Lisensi & Kontak

### Pembuat
| | |
|---|---|
| **Nama** | Alfito Afghan Nugraha |
| **NIM** | 202310370311415 |
| **Kelas** | Machine Learning |
| **GitHub** | [@pitobravooo69](https://github.com/pitobravooo69) |


### Lisensi
Kode proyek ini menggunakan lisensi **MIT** (lihat [LICENSE](LICENSE)). Dataset mengikuti lisensi **CC BY 4.0** dari pembuatnya.

### Ucapan terima kasih
- Rachmat Dwi Putra & Aditya Firman Ihsan (Telkom University) atas dataset yang dibagikan secara terbuka
- Asisten Laboratorium Informatika UMM atas bimbingan selama praktikum Machine Learning
- Tim TensorFlow/Keras dan Streamlit atas tools open-source-nya

### Tautan
- 🌐 Live demo: https://skyid-pesawat.streamlit.app
- 💻 Repository: https://github.com/pitobravooo69/skyid-aircraft-classifier
- 📊 Dataset: https://data.mendeley.com/datasets/mdmczsr5fy

---

## 📊 Quick Stats

| | |
|---|---|
| 🏆 Akurasi terbaik | **98,08%** (Ensemble) · model tunggal: 97,64% (ConvNeXt-Tiny) |
| 🎯 F1 macro terbaik | **0,9815** |
| 🧠 Jumlah model | 3 + 1 ensemble |
| ✈️ Jumlah kelas | 8 |
| 🖼️ Total data | 4.520 gambar (test: 678) |
| ❌ Kesalahan terendah | 13 dari 678 gambar |
| 📈 Peningkatan dari baseline | +14,3 poin (83,78% → 98,08%) |

<div align="center">

⭐ **Kalau proyek ini bermanfaat, beri bintang di repo ini!** ⭐

*Terakhir diperbarui: Desember 2026 · Versi 1.0.0*

</div>
