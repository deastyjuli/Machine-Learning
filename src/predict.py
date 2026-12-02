import argparse
import json
from pathlib import Path
from typing import Any, Dict, Optional
import cv2
import joblib
import numpy as np

from feature_extraction import extract_features_from_image
from preprocessing import check_crop_quality
from utils import IDX_TO_CLASS, setup_logger

logger = setup_logger("predict")


class CoffeeRipenessPredictor:
    """
    Layanan prediksi kematangan buah kopi berbasis model ML klasik tersimpan.
    Dirancang modular agar dapat dipakai via CLI maupun di-embed ke FastAPI/backend.
    """

    def __init__(
        self,
        model_path: Path = Path("models/best_model.joblib"),
        metadata_path: Path = Path("models/model_metadata.json"),
    ) -> None:
        self.model_path = Path(model_path)
        self.metadata_path = Path(metadata_path)

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model tidak ditemukan di {self.model_path}. Jalankan train.py dan evaluate.py terlebih dahulu."
            )

        self.model = joblib.load(self.model_path)
        self.idx_to_class: Dict[int, str] = dict(IDX_TO_CLASS)

        if self.metadata_path.exists():
            with open(self.metadata_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            if "idx_to_class" in meta:
                self.idx_to_class = {int(k): v for k, v in meta["idx_to_class"].items()}

    def predict_bgr_image(self, bgr_image: np.ndarray) -> Dict[str, Any]:
        """Memprediksi tingkat kematangan dari satu array citra BGR crop buah kopi."""
        quality = check_crop_quality(bgr_image)
        if not quality["is_valid"]:
            raise ValueError(f"Citra crop tidak memenuhi syarat kualitas: {quality['reason']}")

        features = extract_features_from_image(bgr_image).reshape(1, -1)
        pred_idx = int(self.model.predict(features)[0])
        pred_label = self.idx_to_class[pred_idx]

        probabilities: Optional[Dict[str, float]] = None
        confidence: Optional[float] = None

        if hasattr(self.model, "predict_proba"):
            probs = self.model.predict_proba(features)[0]
            probabilities = {
                self.idx_to_class[i]: round(float(probs[i]), 4) for i in range(len(probs))
            }
            confidence = round(float(np.max(probs)), 4)

        return {
            "predicted_class": pred_label,
            "class_index": pred_idx,
            "confidence": confidence,
            "probabilities": probabilities,
            "warning_suspected_multi_fruit": bool(quality["suspected_multi_fruit"]),
        }

    def predict_image_file(self, image_path: Path) -> Dict[str, Any]:
        """Membaca file citra crop dari disk dan mengembalikan hasil prediksi."""
        image_path = Path(image_path)
        if not image_path.exists():
            raise FileNotFoundError(f"File gambar tidak ditemukan: {image_path}")

        img = cv2.imread(str(image_path))
        if img is None:
            raise ValueError(f"Gagal mendekode file gambar: {image_path}")

        result = self.predict_bgr_image(img)
        result["image_path"] = str(image_path)
        return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prediksi tingkat kematangan satu citra crop buah kopi."
    )
    parser.add_argument(
        "--image",
        type=str,
        required=True,
        help="Path menuju gambar satu buah kopi yang sudah di-crop.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="models/best_model.joblib",
        help="Path menuju file model Joblib.",
    )
    parser.add_argument(
        "--metadata",
        type=str,
        default="models/model_metadata.json",
        help="Path menuju file metadata JSON.",
    )
    args = parser.parse_args()

    predictor = CoffeeRipenessPredictor(
        model_path=Path(args.model),
        metadata_path=Path(args.metadata),
    )
    result = predictor.predict_image_file(Path(args.image))

    print("\n=== HASIL PREDIKSI KEMATANGAN BUAH KOPI ===")
    print(f"File Gambar       : {result['image_path']}")
    print(f"Prediksi Kelas    : {result['predicted_class']}")
    if result["confidence"] is not None:
        print(f"Confidence        : {result['confidence'] * 100:.2f}%")
        print(f"Probabilitas Kelas: {result['probabilities']}")
    if result["warning_suspected_multi_fruit"]:
        print(
            "Peringatan        : Crop terindikasi memuat lebih dari satu buah; "
            "pertimbangkan pemisahan objek terlebih dahulu."
        )


if __name__ == "__main__":
    main()