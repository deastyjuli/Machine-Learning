# Sistem Klasifikasi Tingkat Kematangan Buah Kopi (Classical Machine Learning)

Sistem klasifikasi tingkat kematangan buah kopi ke dalam tiga kelas (`mentah`, `setengah_matang`, `matang`) menggunakan ekstraksi fitur warna (HSV Histogram & CIELAB) dan tekstur (GLCM) serta algoritma Machine Learning klasik (**SVM RBF**, **KNN**, dan **Random Forest**).

---

## 1. Ringkasan Dataset

Dataset menggunakan format anotasi COCO dengan pembagian bawaan (*split*) asli tanpa pengacakan ulang untuk mencegah *data leakage*. Label `matang` dan `matang sempurna` digabungkan menjadi satu kelas `matang`.

| Split Dataset | Jumlah Gambar | Mentah | Setengah Matang | Matang | Total Objek Buah |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Train** | 2.497 | 988 | 1.196 | 1.723 | **3.907** |
| **Validation** | 312 | 131 | 126 | 215 | **472** |
| **Test** | 312 | 117 | 153 | 211 | **481** |
| **Total** | **3.121** | **1.236** | **1.475** | **2.149** | **4.860** |

---

## 2. Ekstraksi Fitur (43 Fitur)

Setiap citra crop buah kopi diekstrak menjadi **43 fitur** dengan urutan konsisten antara tahap *training* dan *inference*:
1. **HSV Color Histogram (32 fitur):** Hue (16 bin), Saturation (8 bin), dan Value (8 bin) yang dinormalisasi L1 ($\sum = 1$).
2. **CIELAB Color Statistics (6 fitur):** Mean dan Standard Deviation pada masing-masing channel $L$, $a$, dan $b$.
3. **GLCM Texture Features (5 fitur):** Citra grayscale berukuran `64 × 64` (16 level intensitas, distance `[1, 2]`, sudut `[0°, 45°, 90°, 135°]`, dirata-ratakan pada properti *Contrast*, *Correlation*, *Energy*, *Homogeneity*, dan *Dissimilarity*).

---

## 3. Hasil Eksperimen & Evaluasi Model (Test Set)

Seleksi hyperparameter dilakukan pada split `validation`, kemudian model dilatih ulang menggunakan gabungan `train + validation` (4.379 sampel) dan dievaluasi satu kali pada `test` (481 sampel).

| Model | Konfigurasi Terbaik | Accuracy | Macro Precision | Macro Recall | Macro F1-Score | F1 Mentah | F1 Setengah Matang | F1 Matang |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SVM (RBF)** | `C=5.0`, `gamma='scale'` | 93.56% | 0.9326 | 0.9300 | 0.9313 | 0.9270 | 0.9043 | 0.9624 |
| **KNN** | `k=7`, `metric='manhattan'` | 92.52% | 0.9245 | 0.9177 | 0.9208 | 0.9211 | 0.8860 | 0.9555 |
| **Random Forest** | `n_estimators=600`, `max_depth=None` | **95.22%** | **0.9511** | **0.9481** | **0.9495** | **0.9478** | **0.9290** | **0.9716** |

* **Model Terbaik:** **Random Forest** (`models/best_model.joblib`) terpilih karena menghasilkan **Macro F1-Score tertinggi (0.9495)** dan **Accuracy 95.22%** dengan kestabilan performa terbaik di seluruh kelas.

---

## 4. Instalasi & Cara Menjalankan

```bash
# 1. Buat & aktifkan virtual environment
py -m venv venv
.\venv\Scripts\Activate.ps1

# 2. Install dependensi
pip install -r requirements.txt

# 3. Jalankan pipeline secara berurutan
python src/coco_loader.py --dataset_dir "D:\dataset buah kopi"
python src/preprocessing.py --dataset_dir "D:\dataset buah kopi" --output_dir "dataset_cropped"
python src/feature_extraction.py --cropped_dir "dataset_cropped" --output_csv "results/features_dataset.csv"
python src/train.py --features_csv "results/features_dataset.csv" --models_dir "models" --results_dir "results"
python src/evaluate.py --features_csv "results/features_dataset.csv" --models_dir "models" --results_dir "results"

# 4. Prediksi satu gambar crop baru
python src/predict.py --image "path/ke/gambar_crop_buah.jpg"