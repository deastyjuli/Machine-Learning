import sys
from pathlib import Path
from typing import Dict, Any

# Tambahkan folder 'src' ke sys.path agar import internal di src/predict.py terbaca
ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from predict import CoffeeRipenessPredictor


app = FastAPI(
    title="Coffee Ripeness Classification API",
    description="REST API klasifikasi tingkat kematangan buah kopi (Mentah, Setengah Matang, Matang)",
    version="1.0.0",
)

# Izinkan akses dari aplikasi mobile Flutter / web selama pengembangan
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Muat model terbaik satu kali saat server menyala agar inferensi cepat
MODEL_PATH = Path("models/best_model.joblib")
METADATA_PATH = Path("models/model_metadata.json")
predictor: CoffeeRipenessPredictor | None = None


@app.on_event("startup")
def load_model_on_startup() -> None:
    global predictor
    if not MODEL_PATH.exists():
        raise RuntimeError(f"File model tidak ditemukan di: {MODEL_PATH}")
    predictor = CoffeeRipenessPredictor(
        model_path=MODEL_PATH,
        metadata_path=METADATA_PATH if METADATA_PATH.exists() else None,
    )


@app.get("/")
def health_check() -> Dict[str, Any]:
    """Endpoint cek status server dan model aktif."""
    return {
        "status": "online",
        "model_loaded": predictor is not None,
        "classes": ["mentah", "setengah_matang", "matang"],
    }


@app.post("/predict")
async def predict_coffee_ripeness(file: UploadFile = File(...)) -> Dict[str, Any]:
    """
    Menerima 1 file gambar crop buah kopi (JPG/PNG) dan mengembalikan
    prediksi kelas kematangan beserta skor confidence.
    """
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model belum siap.")

    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File yang diunggah harus berupa gambar.")

    try:
        # Baca byte gambar dari request HTTP lalu decode menjadi array BGR OpenCV
        contents = await file.read()
        np_arr = np.frombuffer(contents, np.uint8)
        image_bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

        if image_bgr is None:
            raise HTTPException(status_code=400, detail="Gagal membaca format citra.")

               # Jalankan prediksi menggunakan pipeline ekstraksi 43 fitur + Random Forest
        result = predictor.predict_bgr_image(image_bgr)

        probs = result.get("probabilities") or {}
        conf = result.get("confidence")

        return {
            "success": True,
            "filename": file.filename,
            "prediction": result["predicted_class"],
            "confidence": round(float(conf) * 100, 2) if conf is not None else 0.0,
            "probabilities": {
                cls: round(float(prob) * 100, 2)
                for cls, prob in probs.items()
            },
            "warning_suspected_multi_fruit": bool(
                result.get("warning_suspected_multi_fruit", False)
            ),
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Terjadi kesalahan saat prediksi: {exc}")

