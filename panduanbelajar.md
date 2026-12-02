# Panduan Belajar: Sistem Klasifikasi Kematangan Buah Kopi (Classical Machine Learning)

Dokumen ini disusun sebagai bahan belajar mandiri untuk memahami cara kerja sistem klasifikasi tingkat kematangan buah kopi yang telah dibangun, mulai dari konsep pengolahan citra, ekstraksi fitur, pelatihan algoritma *machine learning* klasik, hingga penerapannya ke aplikasi nyata.

---

## 1. Gambaran Besar Sistem (Big Picture)

Sistem ini mengelompokkan citra buah kopi ke dalam **3 tingkat kematangan**:
1. **`mentah`** (dominan hijau)
2. **`setengah_matang`** (transisi hijau kekuningan hingga kemerahan)
3. **`matang`** (gabungan dari label awal `matang` dan `matang sempurna`, dominan merah tua/cerah)

### Mengapa Menggunakan Classical Machine Learning?
Berbeda dengan *Deep Learning* (seperti CNN atau YOLO) yang membutuhkan jutaan parameter dan komputasi berat (GPU), pendekatan **Classical Machine Learning** memecah masalah menjadi dua tahap jelas:
1. **Ekstraksi Fitur (*Feature Engineering*):** Manusia merancang rumus khusus untuk mengukur ciri fisik terpenting dari buah kopi—yaitu **warna** dan **tekstur kulit**.
2. **Klasifikasi:** Algoritma statistik klasik (SVM, KNN, Random Forest) mempelajari pola angka dari ciri-ciri tersebut.

**Keunggulannya:** Sangat ringan, cepat dijalankan di CPU biasa tanpa GPU, ukuran file model kecil, dan proses pengambilan keputusannya dapat dijelaskan secara matematis (*interpretable*).

---

## 2. Alur Kerja Sistem (Pipeline) dari Awal hingga Akhir

```text
[Foto Kebun + Anotasi COCO]
        │
        ▼  Tahap 1: Data Loading & Validasi (src/coco_loader.py)
[Penggabungan 4 Label → 3 Kelas Target]
        │
        ▼  Tahap 2: Preprocessing & Cropping (src/preprocessing.py)
[Pemotongan per Buah + Quality Check (+ Watershed Opsional)]
        │
        ▼  Tahap 3: Feature Extraction (src/feature_extraction.py)
[Konversi Gambar → 43 Angka Fitur Warna & Tekstur]
        │
        ▼  Tahap 4: Training & Hyperparameter Tuning (src/train.py)
[Uji Parameter pada Validation → Latih Ulang Final (Train + Valid)]
        │
        ▼  Tahap 5: Evaluasi Akhir & Prediksi (src/evaluate.py & src/predict.py)
[Uji pada Test Set → Simpan best_model.joblib → Prediksi Gambar Baru]
```

---

## 3. Bedah Konsep Setiap Tahap

### A. Pembagian Dataset & Pencegahan *Data Leakage*
Dataset COCO Anda memiliki total **3.121 gambar** yang berisi **4.860 objek buah kopi**, terbagi dengan rasio **80% : 10% : 10%**:
* **Train (`3.907` buah / ~80%):** Data utama untuk melatih model mengenali pola.
* **Validation (`472` buah / ~10%):** "Simulasi ujian" untuk memilih pengaturan (*hyperparameter*) terbaik bagi masing-masing algoritma.
* **Test (`481` buah / ~10%):** "Ujian akhir" yang dikunci rapat hingga tahap evaluasi paling akhir.

> **Konsep Kunci — Anti-Data Leakage:**
> Kita tidak pernah mengacak ulang pembagian folder asli, dan data `test` tidak pernah dipakai untuk memilih parameter. Jika data `test` ikut dipakai memilih parameter, akurasi akan terlihat tinggi secara semu (*overfitting* pada data uji) namun gagal saat memfoto buah kopi baru di lapangan.

---

### B. Preprocessing & Kontrol Kualitas (`src/preprocessing.py`)
Foto mentah kebun memuat daun, ranting, langit, dan banyak buah sekaligus. Jika langsung dihitung warnanya, warna hijau daun akan menipu model agar mengira buahnya mentah.
1. **Cropping Individual:** Memotong setiap buah satu per satu menggunakan koordinat *bounding box* (`x, y, width, height`) dari anotasi COCO.
2. **Clamping:** Memastikan koordinat pemotongan tidak melebihi batas ukuran lebar dan tinggi gambar asli agar program tidak *crash*.
3. **Quality Check:** Membuang potongan gambar yang rusak, blank/polos, atau terlalu kecil (`< 16 × 16` piksel), serta memberi tanda peringatan jika ada satu potongan yang rasio bentuknya terlalu panjang/memuat dua gumpalan warna (indikasi >1 buah).
4. **Marker-Based Watershed (Modul Opsional):** Algoritma segmentasi berbasis topografi (lembah & bendungan) untuk membelah dua buah yang menempel rapat dalam satu potongan. Modul ini dibuat **opsional** agar tidak memotong-motong buah tunggal secara berlebihan.

---

### C. Ekstraksi 43 Fitur Warna & Tekstur (`src/feature_extraction.py`)
Setiap gambar potongan buah diubah menjadi **43 angka fitur** dengan urutan yang wajib sama persis antara saat *training* dan *prediksi*:

| Kelompok Fitur | Ruang Warna / Metode | Jumlah Fitur | Penjelasan Konsep |
| :--- | :--- | :---: | :--- |
| **1. Histogram HSV** | Hue (16 bin), Saturation (8 bin), Value (8 bin) | **32** | Memisahkan jenis warna (*Hue*), kepekatan (*Saturation*), dan pencahayaan (*Value*). Dinormalisasi L1 ($\sum = 1$) agar buah berukuran besar maupun kecil memiliki skala perbandingan yang adil. |
| **2. Statistik CIELAB** | Mean & Std dari channel $L$, $a$, dan $b$ | **6** | Ruang warna yang mendekati persepsi mata manusia. Channel **$a$** merepresentasikan sumbu **Hijau (negatif) ke Merah (positif)**—sangat efektif membedakan kopi mentah dan matang. |
| **3. Tekstur GLCM** | Grayscale `64×64`, 16 level, jarak `1 & 2`, sudut `0°, 45°, 90°, 135°` | **5** | *Gray-Level Co-occurrence Matrix* menghitung pola hubungan antar-piksel bertetangga (*Contrast, Correlation, Energy, Homogeneity, Dissimilarity*) untuk membedakan kulit buah yang halus/mengkilap vs berkerut/kasar. |
| **Total** | | **43 Fitur** | Satu baris vektor angka mewakili satu buah kopi. |

---

### D. Tiga Algoritma Klasifikasi yang Dibandingkan (`src/train.py`)

1. **SVM (Support Vector Machine — Kernel RBF):**
   * Mencari garis/bidang batas (*hyperplane*) terbaik dengan jarak margin terlebar antar kelas pada ruang berdimensi tinggi.
   * Wajib menggunakan **`StandardScaler`** agar seluruh 43 fitur berada pada skala angka yang seragam, serta **`class_weight="balanced"`** agar kelas dengan jumlah sampel lebih sedikit tetap mendapat bobot perhatian yang adil.
2. **KNN (K-Nearest Neighbors):**
   * Menentukan kelas buah baru dengan cara mengukur jarak kemiripannya terhadap `k` tetangga terdekat di data latih.
   * Menggunakan **`weights="distance"`** (tetangga yang lebih dekat memiliki hak suara lebih besar) dan **`StandardScaler`**.
3. **Random Forest:**
   * Membangun ratusan pohon keputusan (*decision trees*) secara acak (*ensemble*), lalu mengambil keputusan akhir berdasarkan suara terbanyak (*majority voting*).
   * Tidak sensitif terhadap perbedaan skala fitur sehingga tidak memerlukan `StandardScaler`.

---

## 4. Memahami Hasil Evaluasi Aktual (`src/evaluate.py`)

Berikut adalah hasil pengujian satu kali pada **481 data Test** dari dataset Anda:

| Model | Pengaturan Terbaik (dari Valid) | Accuracy | Macro Precision | Macro Recall | Macro F1-Score | F1 Mentah | F1 Setengah Matang | F1 Matang |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SVM (RBF)** | `C=5.0`, `gamma='scale'` | 93,56% | 0,9326 | 0,9300 | 0,9313 | 0,9270 | 0,9043 | 0,9624 |
| **KNN** | `k=7`, `metric='manhattan'` | 92,52% | 0,9245 | 0,9177 | 0,9208 | 0,9211 | 0,8860 | 0,9555 |
| **Random Forest** | `n_estimators=600`, `max_depth=None` | **95,22%** | **0,9511** | **0,9481** | **0,9495** | **0,9478** | **0,9290** | **0,9716** |

### Cara Membaca Metrik Evaluasi
* **Accuracy (95,22%):** Persentase total tebakan benar dari keseluruhan 481 buah uji (458 benar, 23 salah).
* **Precision (Ketepatan):** Dari semua buah yang ditebak model sebagai *Matang*, berapa persen yang benar-benar *Matang*? (Menghindari salah tebak positif).
* **Recall (Kelengkapan):** Dari semua buah yang aslinya *Matang* di kebun, berapa persen yang berhasil ditemukan oleh model?
* **F1-Score:** Rata-rata harmonis antara Precision dan Recall.
* **Macro F1-Score (0,9495):** Rata-rata F1-Score dari ketiga kelas tanpa memandang kelas mana yang jumlah datanya paling banyak. Ini menjadi **kriteria utama pemilihan model terbaik** agar model adil di semua kelas.
* **Mengapa Kelas `setengah_matang` Paling Sulit (`F1 = 0,9290`)?** Karena secara biologis, buah setengah matang berada di wilayah transisi warna antara hijau (`mentah`) dan merah (`matang`).

---

## 5. Peta Struktur File Proyek

| Lokasi File | Peran dalam Sistem |
| :--- | :--- |
| `src/utils.py` | Fungsi bantuan: pemetaan 3 kelas, pembuatan folder, penyimpanan JSON, dan logging. |
| `src/coco_loader.py` | Membaca dan memvalidasi file `_annotations.coco.json` dari folder dataset. |
| `src/preprocessing.py` | Memotong gambar per buah (*cropping*), mengecek kualitas crop, dan menyediakan Watershed opsional. |
| `src/feature_extraction.py` | Menghitung 43 fitur (32 HSV + 6 Lab + 5 GLCM) secara konsisten untuk training & prediksi. |
| `src/train.py` | Mencari parameter terbaik lewat `valid`, melatih ulang model final pada `train + valid`, dan menyimpan `.joblib`. |
| `src/evaluate.py` | Menguji model pada `test`, membuat tabel perbandingan, dan menyalin model terbaik ke `best_model.joblib`. |
| `src/predict.py` | Modul prediksi mandiri untuk mengklasifikasikan satu gambar crop baru beserta skor *confidence*. |
| `models/best_model.joblib` | File biner model terbaik (**Random Forest**) yang siap dipanggil kapan saja tanpa training ulang. |
| `models/model_metadata.json` | File teks berisi catatan lengkap daftar 43 fitur, parameter terbaik, dan seluruh hasil evaluasi. |

---

## 6. Batasan Sistem & Pengembangan Lanjutan (Flutter)

1. **Batasan Input (`predict.py`):**
   Model ini dilatih menggunakan potongan **satu buah tunggal**. Jika pengguna di lapangan memotret satu ranting/tandan yang berisi 10 buah sekaligus, foto tersebut **tidak boleh langsung dimasukkan** ke model ini—melainkan harus melewati tahap deteksi objek (seperti YOLO/segmentasi kontur) terlebih dahulu untuk memotong masing-masing buah sebelum diklasifikasikan.
2. **Integrasi ke Aplikasi Mobile (Flutter):**
   File `.joblib` hanya dapat dibaca oleh bahasa Python. Untuk menghubungkannya ke Flutter, buatlah server API sederhana menggunakan **FastAPI** yang membungkus `CoffeeRipenessPredictor` (`src/predict.py`). Aplikasi Flutter cukup mengirim foto crop via HTTP `POST` dan menampilkan hasil JSON (`predicted_class` dan `confidence`) ke layar ponsel.

---

## 7. Latihan Pemahaman Singkat (Self-Check)

Coba jawab 4 pertanyaan berikut untuk menguji pemahaman Anda:
1. *Mengapa label `matang` dan `matang sempurna` digabung sebelum proses training?*
2. *Mengapa kita tidak langsung menggunakan `test` set untuk mencari nilai `k` terbaik pada KNN atau `C` terbaik pada SVM?*
3. *Apa fungsi normalisasi pada histogram HSV (`hist / hist.sum()`)?*
4. *Mengapa Marker-Based Watershed tidak dijalankan secara otomatis pada seluruh 4.860 gambar crop?*