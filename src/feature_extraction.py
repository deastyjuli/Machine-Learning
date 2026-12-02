import argparse
from pathlib import Path
from typing import List
import cv2
import numpy as np
import pandas as pd
from skimage.feature import graycomatrix, graycoprops

from utils import CLASS_TO_IDX, ensure_dir, setup_logger

logger = setup_logger("feature_extraction")

GLCM_DISTANCES = [1, 2]
GLCM_ANGLES = [0.0, np.pi / 4.0, np.pi / 2.0, 3.0 * np.pi / 4.0]
GLCM_LEVELS = 16
GLCM_PROPS = ["contrast", "correlation", "energy", "homogeneity", "dissimilarity"]


def get_feature_names() -> List[str]:
    """Mengembalikan daftar 43 nama fitur sesuai urutan ekstraksi."""
    names: List[str] = []
    names.extend([f"hsv_h_bin_{i}" for i in range(16)])
    names.extend([f"hsv_s_bin_{i}" for i in range(8)])
    names.extend([f"hsv_v_bin_{i}" for i in range(8)])
    names.extend(["lab_l_mean", "lab_l_std", "lab_a_mean", "lab_a_std", "lab_b_mean", "lab_b_std"])
    names.extend([f"glcm_{prop}_mean" for prop in GLCM_PROPS])
    return names


def extract_hsv_features(bgr_image: np.ndarray) -> np.ndarray:
    """
    A. Fitur HSV (32 fitur):
    - Hue: 16 bin (rentang OpenCV 0..180)
    - Saturation: 8 bin (rentang 0..256)
    - Value: 8 bin (rentang 0..256)
    Setiap histogram dinormalisasi agar jumlah nilainya = 1.
    """
    hsv = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2HSV)

    hist_h = cv2.calcHist([hsv], [0], None, [16], [0, 180]).flatten().astype(np.float64)
    hist_s = cv2.calcHist([hsv], [1], None, [8], [0, 256]).flatten().astype(np.float64)
    hist_v = cv2.calcHist([hsv], [2], None, [8], [0, 256]).flatten().astype(np.float64)

    hist_h = hist_h / (hist_h.sum() + 1e-12)
    hist_s = hist_s / (hist_s.sum() + 1e-12)
    hist_v = hist_v / (hist_v.sum() + 1e-12)

    return np.concatenate([hist_h, hist_s, hist_v])


def extract_lab_features(bgr_image: np.ndarray) -> np.ndarray:
    """
    B. Fitur CIELAB (6 fitur):
    Mean dan Standard Deviation untuk channel L, a, dan b.
    """
    lab = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2LAB).astype(np.float64)
    l_ch, a_ch, b_ch = cv2.split(lab)

    return np.array(
        [
            np.mean(l_ch),
            np.std(l_ch),
            np.mean(a_ch),
            np.std(a_ch),
            np.mean(b_ch),
            np.std(b_ch),
        ],
        dtype=np.float64,
    )


def extract_glcm_features(bgr_image: np.ndarray) -> np.ndarray:
    """
    C. Fitur Tekstur GLCM (5 fitur):
    - Grayscale & resize ke 64 x 64
    - Kuantisasi ke 16 levels (0..15)
    - Distance: 1 dan 2; Angle: 0, 45, 90, 135 derajat
    - Symmetric=True, Normed=True
    - Rata-rata nilai contrast, correlation, energy, homogeneity, dissimilarity.
    """
    gray = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)
    gray_resized = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA)

    # Kuantisasi intensitas 0..255 ke 0..15
    quantized = np.floor(gray_resized.astype(np.float64) / (256.0 / GLCM_LEVELS)).astype(np.uint8)
    quantized = np.clip(quantized, 0, GLCM_LEVELS - 1)

    glcm = graycomatrix(
        quantized,
        distances=GLCM_DISTANCES,
        angles=GLCM_ANGLES,
        levels=GLCM_LEVELS,
        symmetric=True,
        normed=True,
    )

    feats = []
    for prop in GLCM_PROPS:
        prop_matrix = graycoprops(glcm, prop)
        feats.append(float(np.mean(prop_matrix)))

    return np.array(feats, dtype=np.float64)


def extract_features_from_image(bgr_image: np.ndarray) -> np.ndarray:
    """
    Mengekstrak total 43 fitur (32 HSV + 6 Lab + 5 GLCM) dari satu citra BGR crop.
    Fungsi ini dipakai bersama oleh pipeline training dan prediksi.
    """
    if bgr_image is None or bgr_image.size == 0:
        raise ValueError("Citra input kosong atau tidak valid untuk ekstraksi fitur.")
    if bgr_image.ndim != 3 or bgr_image.shape[2] != 3:
        raise ValueError(f"Citra harus berformat BGR 3-channel, diterima shape: {bgr_image.shape}")

    hsv_feats = extract_hsv_features(bgr_image)
    lab_feats = extract_lab_features(bgr_image)
    glcm_feats = extract_glcm_features(bgr_image)

    features = np.concatenate([hsv_feats, lab_feats, glcm_feats])
    if features.shape[0] != 43:
        raise RuntimeError(f"Jumlah fitur harus 43, dihasilkan: {features.shape[0]}")

    return features


def build_feature_dataset(cropped_dir: Path, output_csv: Path) -> pd.DataFrame:
    """Membaca crops_metadata.csv, mengekstrak 43 fitur per crop, dan menyimpannya ke CSV."""
    meta_path = Path(cropped_dir) / "crops_metadata.csv"
    if not meta_path.exists():
        raise FileNotFoundError(
            f"File metadata crop tidak ditemukan di {meta_path}. Jalankan preprocessing.py terlebih dahulu."
        )

    meta_df = pd.read_csv(meta_path)
    feature_names = get_feature_names()
    rows = []
    failed = 0

    for _, row in meta_df.iterrows():
        crop_path = Path(row["crop_path"])
        if not crop_path.exists():
            crop_path = Path(cropped_dir) / row["crop_rel_path"]

        img = cv2.imread(str(crop_path))
        if img is None:
            failed += 1
            continue

        try:
            feats = extract_features_from_image(img)
        except Exception as exc:
            logger.warning(f"Gagal mengekstrak fitur pada {crop_path}: {exc}")
            failed += 1
            continue

        record = {
            "crop_rel_path": row["crop_rel_path"],
            "split": row["split"],
            "label": row["label"],
            "label_idx": CLASS_TO_IDX[row["label"]],
            "source_image": row["source_image"],
            "image_id": row["image_id"],
            "annotation_id": row["annotation_id"],
        }
        for fname, fval in zip(feature_names, feats):
            record[fname] = float(fval)
        rows.append(record)

    feat_df = pd.DataFrame(rows)
    output_csv = Path(output_csv)
    ensure_dir(output_csv.parent)
    feat_df.to_csv(output_csv, index=False)

    logger.info(
        f"Ekstraksi fitur selesai. Total sampel valid: {len(feat_df)} | Gagal: {failed}"
    )
    logger.info(f"Dataset fitur disimpan ke: {output_csv}")
    return feat_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ekstraksi 43 fitur warna & tekstur buah kopi.")
    parser.add_argument("--cropped_dir", type=str, default="dataset_cropped")
    parser.add_argument("--output_csv", type=str, default="results/features_dataset.csv")
    args = parser.parse_args()
    build_feature_dataset(Path(args.cropped_dir), Path(args.output_csv))