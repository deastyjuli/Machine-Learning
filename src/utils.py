import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional
import numpy as np


# Pemetaan label mentah dari COCO ke 3 kelas target standar
CLASS_MAPPING: Dict[str, str] = {
    "mentah": "mentah",
    "setengah matang": "setengah_matang",
    "setengah_matang": "setengah_matang",
    "matang": "matang",
    "matang sempurna": "matang",
    "matang_sempurna": "matang",
}

TARGET_CLASSES = ["mentah", "setengah_matang", "matang"]
CLASS_TO_IDX = {name: idx for idx, name in enumerate(TARGET_CLASSES)}
IDX_TO_CLASS = {idx: name for idx, name in enumerate(TARGET_CLASSES)}


def setup_logger(name: str = "coffee_cls") -> logging.Logger:
    """Menginisialisasi logger standar dengan format waktu yang jelas."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "[%(asctime)s] %(levelname)s - %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def ensure_dir(path: Path) -> Path:
    """Memastikan direktori tersedia; buat jika belum ada."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def normalize_label(raw_label: str) -> Optional[str]:
    """
    Menormalisasi nama kategori COCO menjadi 3 kelas target:
    'mentah', 'setengah_matang', atau 'matang'.
    Mengembalikan None jika kategori tidak dikenali (misal: kategori induk 'objects').
    """
    cleaned = raw_label.strip().lower()
    return CLASS_MAPPING.get(cleaned, None)


class NumpyEncoder(json.JSONEncoder):
    """Encoder JSON untuk menangani tipe data numerik dan array NumPy."""

    def default(self, obj: Any) -> Any:
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


def save_json(data: Dict[str, Any], filepath: Path) -> None:
    """Menyimpan dictionary ke file JSON."""
    filepath = Path(filepath)
    ensure_dir(filepath.parent)
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4, cls=NumpyEncoder, ensure_ascii=False)