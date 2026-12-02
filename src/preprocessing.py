import argparse
from pathlib import Path
from typing import Dict, List, Tuple
import cv2
import numpy as np
import pandas as pd

from coco_loader import validate_full_dataset
from utils import TARGET_CLASSES, ensure_dir, setup_logger

logger = setup_logger("preprocessing")


def check_crop_quality(
    crop: np.ndarray,
    min_side: int = 16,
    multi_fruit_aspect_threshold: float = 2.0,
) -> Dict[str, object]:
    """
    Memeriksa kualitas hasil crop buah kopi:
    1. Kosong / None
    2. Dimensi tidak valid / terlalu kecil (< min_side)
    3. Potensi berisi lebih dari satu buah (berdasarkan rasio aspek ekstrem atau
       deteksi multi-komponen saturasi warna dominan buah).
    """
    if crop is None or crop.size == 0:
        return {"is_valid": False, "reason": "empty_image", "suspected_multi_fruit": False}

    h, w = crop.shape[:2]
    if h < min_side or w < min_side:
        return {
            "is_valid": False,
            "reason": f"too_small_{w}x{h}",
            "suspected_multi_fruit": False,
        }

    # Cek varians piksel (citra solid/blank)
    if float(np.std(crop)) < 3.0:
        return {"is_valid": False, "reason": "low_variance_blank", "suspected_multi_fruit": False}

    # Indikasi potensi >1 buah:
    # A. Rasio aspek memanjang (dua buah berjejer horizontal/vertikal)
    aspect_ratio = max(w / float(h), h / float(w))
    suspected_multi = aspect_ratio >= multi_fruit_aspect_threshold

    # B. Analisis kontur objek latar depan (saturasi tinggi pada HSV)
    if not suspected_multi:
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        sat = hsv[:, :, 1]
        _, mask = cv2.threshold(sat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        total_area = float(w * h)
        significant_blobs = [
            c for c in contours if cv2.contourArea(c) >= 0.20 * total_area
        ]
        if len(significant_blobs) >= 2:
            suspected_multi = True

    return {
        "is_valid": True,
        "reason": "ok",
        "suspected_multi_fruit": suspected_multi,
    }


def optional_watershed_separation(crop: np.ndarray) -> Tuple[np.ndarray, List[Tuple[int, int, int, int]]]:
    """
    MODUL OPSIONAL: Pemisahan buah saling berdekatan menggunakan Marker-Based Watershed.
    Tidak dijalankan otomatis pada semua crop; dipanggil secara eksplisit jika diperlukan
    pengujian pemisahan pada crop yang terindikasi memuat >1 buah.

    Mengembalikan:
    - Citra visualisasi batas segmentasi (BGR)
    - Daftar sub-bounding box (x, y, w, h) dari setiap region buah terpisah.
    """
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1]
    _, thresh = cv2.threshold(sat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    kernel = np.ones((3, 3), np.uint8)
    opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)
    sure_bg = cv2.dilate(opening, kernel, iterations=3)

    dist_transform = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
    _, sure_fg = cv2.threshold(dist_transform, 0.5 * dist_transform.max(), 255, 0)
    sure_fg = np.uint8(sure_fg)
    unknown = cv2.subtract(sure_bg, sure_fg)

    num_labels, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1
    markers[unknown == 255] = 0

    vis = crop.copy()
    markers = cv2.watershed(vis, markers)
    vis[markers == -1] = [0, 255, 255]

    sub_boxes: List[Tuple[int, int, int, int]] = []
    min_area = 0.15 * (crop.shape[0] * crop.shape[1])
    for label_id in range(2, num_labels + 1):
        component_mask = np.uint8(markers == label_id) * 255
        contours, _ = cv2.findContours(component_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            if cv2.contourArea(cnt) >= min_area:
                sub_boxes.append(cv2.boundingRect(cnt))

    return vis, sub_boxes


def crop_and_save_dataset(
    dataset_dir: Path,
    output_dir: Path,
    min_side: int = 16,
) -> pd.DataFrame:
    """
    Melakukan cropping seluruh objek buah kopi sesuai anotasi COCO, memvalidasi kualitas crop,
    menyimpan gambar hasil crop ke struktur dataset_cropped/<split>/<kelas>/,
    dan menyimpan metadata ke dataset_cropped/crops_metadata.csv.
    """
    split_dfs = validate_full_dataset(dataset_dir)
    output_dir = ensure_dir(output_dir)

    for split in ["train", "valid", "test"]:
        for cls_name in TARGET_CLASSES:
            ensure_dir(output_dir / split / cls_name)

    metadata_records: List[Dict] = []

    for split, df in split_dfs.items():
        if df.empty:
            logger.warning(f"Split '{split}' kosong, dilewati.")
            continue

        # Kelompokkan berdasarkan image_path agar setiap gambar sumber hanya dibaca sekali
        grouped = df.groupby("image_path")
        valid_count = 0
        invalid_count = 0
        multi_fruit_flagged = 0

        for img_path_str, group in grouped:
            img = cv2.imread(img_path_str)
            if img is None:
                logger.warning(f"Gagal membaca gambar: {img_path_str}")
                invalid_count += len(group)
                continue

            img_h, img_w = img.shape[:2]

            for _, row in group.iterrows():
                x, y, w, h = row["bbox_x"], row["bbox_y"], row["bbox_w"], row["bbox_h"]

                # Pastikan koordinat berada di dalam dimensi gambar (clamping)
                x1 = max(0, int(round(x)))
                y1 = max(0, int(round(y)))
                x2 = min(img_w, int(round(x + w)))
                y2 = min(img_h, int(round(y + h)))

                if x2 <= x1 or y2 <= y1:
                    invalid_count += 1
                    continue

                crop = img[y1:y2, x1:x2]
                quality = check_crop_quality(crop, min_side=min_side)

                if not quality["is_valid"]:
                    invalid_count += 1
                    continue

                if quality["suspected_multi_fruit"]:
                    multi_fruit_flagged += 1

                label = row["label"]
                ann_id = int(row["annotation_id"])
                img_id = int(row["image_id"])
                stem = Path(row["file_name"]).stem

                crop_filename = f"{stem}_img{img_id}_ann{ann_id}.jpg"
                crop_rel_path = Path(split) / label / crop_filename
                crop_full_path = output_dir / crop_rel_path

                cv2.imwrite(str(crop_full_path), crop)
                valid_count += 1

                metadata_records.append(
                    {
                        "crop_path": str(crop_full_path.resolve()),
                        "crop_rel_path": str(crop_rel_path).replace("\\", "/"),
                        "split": split,
                        "label": label,
                        "raw_label": row["raw_label"],
                        "source_image": row["file_name"],
                        "image_id": img_id,
                        "annotation_id": ann_id,
                        "bbox_x1": x1,
                        "bbox_y1": y1,
                        "bbox_x2": x2,
                        "bbox_y2": y2,
                        "crop_width": x2 - x1,
                        "crop_height": y2 - y1,
                        "suspected_multi_fruit": quality["suspected_multi_fruit"],
                    }
                )

        logger.info(
            f"[{split.upper()}] Crop valid tersimpan: {valid_count} | "
            f"Ditolak (tidak valid): {invalid_count} | "
            f"Terindikasi >1 buah (flag): {multi_fruit_flagged}"
        )

    meta_df = pd.DataFrame(metadata_records)
    meta_csv_path = output_dir / "crops_metadata.csv"
    meta_df.to_csv(meta_csv_path, index=False)
    logger.info(f"Metadata crop berhasil disimpan ke: {meta_csv_path}")
    return meta_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Cropping dan kontrol kualitas dataset buah kopi.")
    parser.add_argument(
        "--dataset_dir",
        type=str,
        default=r"D:\dataset buah kopi",
        help="Path folder root dataset COCO.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="dataset_cropped",
        help="Path folder output hasil crop.",
    )
    parser.add_argument(
        "--min_side",
        type=int,
        default=16,
        help="Ukuran sisi minimum crop dalam piksel.",
    )
    args = parser.parse_args()
    crop_and_save_dataset(
        dataset_dir=Path(args.dataset_dir),
        output_dir=Path(args.output_dir),
        min_side=args.min_side,
    )