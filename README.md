# ✈️ SkyID: Identifikasi Otomatis Jenis Pesawat Sipil dan Militer untuk Mendukung Pemantauan Lalu Lintas Udara Menggunakan CNN, EfficientNetV2-B0, dan ConvNeXt-Tiny

> Final Exam Machine Learning 2026 · Laboratorium Informatika UMM
>
> **Live demo:** https://GANTI-DENGAN-LINK-STREAMLIT.streamlit.app

Aplikasi web yang mengenali **8 jenis pesawat** dari sebuah foto, yaitu Airbus, ATR, Boeing, C130, F16,
Grob, KAI, dan Sukhoi. Aplikasi ini membandingkan tiga model deep learning (CNN dari nol sebagai baseline dan dua model
transfer learning) beserta ensemble,
dan menampilkan **Grad-CAM** (Explainable AI) untuk menunjukkan bagian gambar yang menjadi dasar keputusan model.

---

## a. Deskripsi Proyek

### Latar belakang & permasalahan
Langit Indonesia diisi campuran pesawat sipil (Airbus, Boeing, ATR) dan militer (F-16, Sukhoi, C-130,
pesawat latih Grob dan KAI). Di bandara dan pangkalan udara, pengenalan jenis pesawat masih banyak dilakukan
secara **visual oleh manusia**. Cara ini lambat, bergantung pada pengalaman petugas, dan rawan salah, karena
banyak pesawat yang bentuknya sangat mirip, misalnya Airbus A320 vs Boeing 737 atau F-16 vs Sukhoi dari kejauhan.

**Permasalahan:** bagaimana mengenali jenis pesawat dari sebuah foto secara otomatis, cepat, dan akurat,
sebagai langkah awal sistem pemantauan lalu lintas udara berbasis kamera?

### Tujuan
1. Membangun model klasifikasi gambar pesawat 8 kelas.
2. Membandingkan tiga model deep learning: **CNN from scratch** (baseline), **EfficientNetV2-B0**, dan
   **ConvNeXt-Tiny**, lalu menggabungkan dua model terbaik dengan **ensemble**.
3. Men-deploy model sebagai aplikasi web interaktif yang menjelaskan prediksinya (Grad-CAM) agar hasilnya bisa dipercaya.

### Dataset
| | |
|---|---|
| Nama | Aircraft Image Dataset |
| Sumber | Mendeley Data: https://data.mendeley.com/datasets/mdmczsr5fy (DOI 10.17632/mdmczsr5fy.1) |
| Pembuat | Rachmat Dwi Putra & Aditya Firman Ihsan, Telkom University (2025) |
| Jumlah | 4.520 gambar, 8 kelas |
| Lisensi | CC BY 4.0 |
| Split | 70% train · 15% validation · 15% test (stratified, seed 42) |
| Ketentuan modul | Memenuhi syarat data gambar Final Exam v2.2: minimal 3.000 gambar & minimal 3 kelas (4.520 gambar, 8 kelas) |
| Augmentasi | Hanya *on-the-fly* saat training, tidak ada file tambahan (rasio jauh di bawah batas 1:4) |

---

## b. Langkah Instalasi

### Menjalankan web app di komputer sendiri

**Dengan PDM**
```bash
git clone https://github.com/pitobravooo69/skyid-aircraft-classifier.git
cd skyid-aircraft-classifier
pdm install
pdm run start
```

**Dengan pip**
```bash
git clone https://github.com/pitobravooo69/skyid-aircraft-classifier.git
cd skyid-aircraft-classifier
python3 -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```
Buka `http://localhost:8501` di browser.

### Melatih ulang model
1. Buka `notebooks/training_aircraft.ipynb` di **Google Colab** dan pilih runtime **T4 GPU**.
2. **Runtime → Run all**. Notebook mengunduh dataset langsung dari API publik Mendeley Data,
   jadi tidak perlu mengunduh apa pun ke laptop.
3. Hasil training tersimpan di `MyDrive/hasil_training.zip`.
4. Salin isi folder `models/` dan `assets/` dari zip tersebut ke repo ini.

### Struktur repo
```
├── app.py                       # web app Streamlit
├── models/
│   ├── cnn_scratch.weights.npz        # bobot CNN from scratch (float16)
│   ├── efficientnetv2b0.weights.npz   # bobot EfficientNetV2-B0 (float16)
│   ├── convnext_tiny.weights.npz      # bobot ConvNeXt-Tiny (float16)
│   ├── metadata.json                  # nama kelas, ukuran input, split
│   └── metrics.json                   # hasil evaluasi test set
├── assets/                      # grafik hasil training
├── notebooks/training_aircraft.ipynb
├── requirements.txt
└── pyproject.toml
```

---

## c. Deskripsi Model

Ketiga model punya struktur yang sama:
`Input 224×224 → backbone (ekstraktor fitur) → GlobalAveragePooling → Dropout → Dense(8, softmax)`

| | Model 1: CNN from scratch | Model 2: EfficientNetV2-B0 | Model 3: ConvNeXt-Tiny |
|---|---|---|---|
| Peran | **Baseline** | Transfer learning, ringan | Transfer learning, lebih besar |
| Arsitektur | 4 blok (Conv3×3-BN-ReLU ×2 + MaxPool), filter 32→256, disusun sendiri | *Fused-MBConv* + *compound scaling* (Google, 2021) | CNN yang dimodernisasi dengan desain Vision Transformer: kernel 7×7, LayerNorm, GELU (Meta AI, 2022) |
| Bobot awal | Acak (dilatih dari nol) | ImageNet | ImageNet |
| Parameter | ± 1,2 juta | ± 6 juta | ± 28 juta |
| Training | 1 tahap, Adam lr 1e-3, maks 40 epoch | 2 tahap | 2 tahap |

Model 1 sengaja dibuat sebagai pembanding, untuk menunjukkan seberapa besar manfaat transfer learning dibandingkan
melatih CNN dari nol dengan data yang jumlahnya terbatas (4.520 gambar).

**Strategi training 2 tahap (Model 2 & 3)**
1. *Head training*: backbone dibekukan dan hanya layer klasifikasi yang dilatih (Adam, lr 1e-3).
2. *Fine-tuning*: 60 layer terakhir EfficientNet atau 40 layer terakhir ConvNeXt dibuka, lalu dilatih dengan
   lr 1e-5. BatchNorm tetap dibekukan.

**Teknik peningkatan akurasi**
- Augmentasi *on-the-fly*: flip horizontal, rotasi, zoom, translasi, kontras, dan brightness. Augmentasi ini
  tidak menambah file, jadi rasio asli : augmentasi tetap di bawah batas 1:4.
- **Class weight** untuk menyeimbangkan kelas yang jumlahnya sedikit.
- EarlyStopping dan ReduceLROnPlateau.
- **Ensemble**: rata-rata probabilitas Model 2 dan Model 3. CNN baseline tidak diikutkan.

---

## d. Hasil dan Analisis

> Angka di bawah diisi dari `models/metrics.json` setelah training.

| Model | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | Ukuran file | Waktu/gambar (GPU) |
|---|---|---|---|---|---|---|
| CNN from scratch | 0.____ | 0.____ | 0.____ | 0.____ | __ MB | __ ms |
| EfficientNetV2-B0 | 0.____ | 0.____ | 0.____ | 0.____ | __ MB | __ ms |
| ConvNeXt-Tiny | 0.____ | 0.____ | 0.____ | 0.____ | __ MB | __ ms |
| **Ensemble (EffNet + ConvNeXt)** | 0.____ | 0.____ | 0.____ | 0.____ | __ MB | – |

![Perbandingan metrik](assets/metrics_comparison.png)
![Confusion matrix](assets/confusion_matrices.png)
![Kurva training CNN from scratch](assets/history_cnn_scratch.png)
![Kurva training EfficientNetV2-B0](assets/history_efficientnetv2b0.png)
![Kurva training ConvNeXt-Tiny](assets/history_convnext_tiny.png)

### Analisis
*(Tulis berdasarkan hasilmu. Poin yang perlu dibahas:)*
- **Transfer learning vs dari nol:** seberapa jauh akurasi CNN from scratch di bawah dua model pre-trained,
  dan kenapa? (Petunjuk: 4.520 gambar terlalu sedikit untuk belajar fitur visual dari nol.)
- **EfficientNetV2-B0 vs ConvNeXt-Tiny:** ConvNeXt-Tiny punya kapasitas lebih besar, sedangkan EfficientNetV2-B0
  lebih efisien. Bandingkan selisih akurasinya dengan selisih ukuran dan kecepatannya.
- **Kelas yang sering tertukar** (lihat confusion matrix). Contohnya Airbus vs Boeing yang sama-sama jet
  bermesin dua, atau F16 vs Sukhoi yang sama-sama pesawat tempur.
- **Overfitting?** Bandingkan kurva train dan validation, termasuk efek tahap fine-tuning setelah garis putus-putus.
- **Apakah ensemble membantu?** Ensemble biasanya memperbaiki kesalahan yang tidak dibuat bersamaan oleh kedua model pre-trained.

---

## e. Fitur Web App & Live Demo

🔗 **https://GANTI-DENGAN-LINK-STREAMLIT.streamlit.app**

- Upload foto atau ambil foto langsung dari kamera.
- Pilihan model: CNN from scratch, EfficientNetV2-B0, ConvNeXt-Tiny, atau Ensemble.
- Grafik probabilitas top-k, plus peringatan kalau keyakinan model rendah.
- **XAI (Explainable AI) dengan Grad-CAM**: heatmap area yang paling memengaruhi prediksi.
- Halaman perbandingan model: tabel metrik, F1 per kelas, dan confusion matrix interaktif.
- Halaman info dataset dan deskripsi tiap jenis pesawat.

---

**Sitasi dataset:** Putra, R. D., & Ihsan, A. F. (2025). *Aircraft Image Dataset* (Version 1). Mendeley Data.
https://doi.org/10.17632/mdmczsr5fy.1
