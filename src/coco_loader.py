import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple
import pandas as pd

from utils import normalize_label, setup_logger

logger = setup_logger("coco_loader")


def inspect_and_load_coco_split(dataset_dir: Path, split: str) -> Tuple[pd.DataFrame, Dict]:
    """
    Membaca dan memvalidasi anotasi COCO pada satu split ('train', 'valid', atau 'test').
    Mengembalikan DataFrame berisi daftar anotasi valid beserta ringkasan inspeksi.
    """
    split_dir = Path(dataset_dir) / split
    ann_path = split_dir / "_annotations.coco.json"

    if not split_dir.exists():
        raise FileNotFoundError(f"Folder split tidak ditemukan: {split_dir}")
    if not ann_path.exists():
        raise FileNotFoundError(f"File anotasi COCO tidak ditemukan: {ann_path}")

    with open(ann_path, "r", encoding="utf-8") as f:
        coco_data = json.load(f)

    categories = {cat["id"]: cat["name"] for cat in coco_data.get("categories", [])}
    images = {img["id"]: img for img in coco_data.get("images", [])}
    annotations = coco_data.get("annotations", [])

    records: List[Dict] = []
    skipped_unmapped = 0
    skipped_missing_img = 0
    skipped_invalid_bbox = 0

    for ann in annotations:
        ann_id = ann.get("id")
        img_id = ann.get("image_id")
        cat_id = ann.get("category_id")
        bbox = ann.get("bbox", [])

        raw_cat_name = categories.get(cat_id, "")
        target_label = normalize_label(raw_cat_name)
        if target_label is None:
            skipped_unmapped += 1
            continue

        img_info = images.get(img_id)
        if img_info is None:
            skipped_missing_img += 1
            continue

        file_name = img_info.get("file_name", "")
        img_path = split_dir / file_name
        if not img_path.exists():
            skipped_missing_img += 1
            continue

        if not isinstance(bbox, list) or len(bbox) != 4:
            skipped_invalid_bbox += 1
            continue

        x, y, w, h = bbox
        if w <= 0 or h <= 0:
            skipped_invalid_bbox += 1
            continue

        records.append(
            {
                "split": split,
                "image_id": img_id,
                "annotation_id": ann_id,
                "file_name": file_name,
                "image_path": str(img_path.resolve()),
                "image_width": img_info.get("width"),
                "image_height": img_info.get("height"),
                "category_id": cat_id,
                "raw_label": raw_cat_name,
                "label": target_label,
                "bbox_x": float(x),
                "bbox_y": float(y),
                "bbox_w": float(w),
                "bbox_h": float(h),
            }
        )

    df = pd.DataFrame(records)
    summary = {
        "split": split,
        "total_images_in_json": len(images),
        "total_annotations_in_json": len(annotations),
        "valid_annotations": len(df),
        "skipped_unmapped_category": skipped_unmapped,
        "skipped_missing_image": skipped_missing_img,
        "skipped_invalid_bbox": skipped_invalid_bbox,
        "categories_raw": categories,
        "class_distribution": df["label"].value_counts().to_dict() if not df.empty else {},
    }
    return df, summary


def validate_full_dataset(dataset_dir: Path) -> Dict[str, pd.DataFrame]:
    """Memeriksa seluruh split dataset (train, valid, test) dan menampilkan laporan."""
    splits = ["train", "valid", "test"]
    split_dfs: Dict[str, pd.DataFrame] = {}

    for split in splits:
        df, summary = inspect_and_load_coco_split(dataset_dir, split)
        split_dfs[split] = df
        logger.info(f"=== Inspeksi Split: {split.upper()} ===")
        logger.info(f"Kategori COCO mentah : {summary['categories_raw']}")
        logger.info(f"Total gambar di JSON : {summary['total_images_in_json']}")
        logger.info(f"Total anotasi valid  : {summary['valid_annotations']}")
        logger.info(f"Distribusi 3 kelas   : {summary['class_distribution']}")
        if summary["skipped_missing_image"] > 0:
            logger.warning(f"Gambar tidak ditemukan: {summary['skipped_missing_image']}")
        if summary["skipped_unmapped_category"] > 0:
            logger.info(
                f"Anotasi kategori non-target diabaikan: {summary['skipped_unmapped_category']}"
            )

    return split_dfs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inspeksi dan validasi dataset COCO buah kopi.")
    parser.add_argument(
        "--dataset_dir",
        type=str,
        default=r"D:\dataset buah kopi",
        help="Path menuju folder root dataset COCO.",
    )
    args = parser.parse_args()
    validate_full_dataset(Path(args.dataset_dir))