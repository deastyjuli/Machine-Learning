import argparse
import json
import shutil
from pathlib import Path
from typing import Any, Dict
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

from feature_extraction import get_feature_names
from utils import TARGET_CLASSES, ensure_dir, save_json, setup_logger

logger = setup_logger("evaluate")


def evaluate_single_model(
    model: Any, X_test: np.ndarray, y_test: np.ndarray
) -> Dict[str, Any]:
    """Menghitung metrik evaluasi lengkap pada test set untuk satu model."""
    y_pred = model.predict(X_test)

    acc = float(accuracy_score(y_test, y_pred))
    prec_cls, rec_cls, f1_cls, support_cls = precision_recall_fscore_support(
        y_test, y_pred, labels=[0, 1, 2], zero_division=0
    )

    macro_prec = float(np.mean(prec_cls))
    macro_rec = float(np.mean(rec_cls))
    macro_f1 = float(np.mean(f1_cls))
    min_class_f1 = float(np.min(f1_cls))
    std_class_f1 = float(np.std(f1_cls))

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1, 2])

    per_class_metrics = {}
    for idx, cls_name in enumerate(TARGET_CLASSES):
        per_class_metrics[cls_name] = {
            "precision": float(prec_cls[idx]),
            "recall": float(rec_cls[idx]),
            "f1_score": float(f1_cls[idx]),
            "support": int(support_cls[idx]),
        }

    return {
        "accuracy": acc,
        "macro_precision": macro_prec,
        "macro_recall": macro_rec,
        "macro_f1": macro_f1,
        "min_class_f1": min_class_f1,
        "std_class_f1": std_class_f1,
        "per_class": per_class_metrics,
        "confusion_matrix": cm.tolist(),
    }


def select_best_model(eval_results: Dict[str, Dict[str, Any]]) -> str:
    """
    Memilih model terbaik berdasarkan Macro F1-score dengan mempertimbangkan
    kestabilan performa antar kelas (F1 minimum kelas tertinggi / standar deviasi F1 terendah
    apabila selisih Macro F1 sangat dekat < 0.005).
    """
    ranked = sorted(
        eval_results.items(),
        key=lambda item: (
            round(item[1]["macro_f1"], 3),
            item[1]["min_class_f1"],
            -item[1]["std_class_f1"],
        ),
        reverse=True,
    )
    return ranked[0][0]


def run_evaluation(features_csv: Path, models_dir: Path, results_dir: Path) -> Dict[str, Any]:
    """Mengevaluasi seluruh model pada test set, membuat tabel perbandingan, dan menyimpan best_model.joblib."""
    df = pd.read_csv(features_csv)
    feature_names = get_feature_names()

    test_df = df[df["split"] == "test"].reset_index(drop=True)
    if test_df.empty:
        raise ValueError("Split 'test' kosong. Tidak dapat melakukan evaluasi.")

    X_test = test_df[feature_names].values
    y_test = test_df["label_idx"].values
    logger.info(f"Mengevaluasi model pada Test set ({len(X_test)} sampel)...")

    model_files = {
        "svm": models_dir / "svm_model.joblib",
        "knn": models_dir / "knn_model.joblib",
        "random_forest": models_dir / "random_forest_model.joblib",
    }

    eval_results: Dict[str, Dict[str, Any]] = {}
    comparison_rows = []

    for model_name, model_path in model_files.items():
        if not model_path.exists():
            raise FileNotFoundError(f"File model tidak ditemukan: {model_path}")

        model = joblib.load(model_path)
        metrics = evaluate_single_model(model, X_test, y_test)
        eval_results[model_name] = metrics

        comparison_rows.append(
            {
                "Model": model_name.upper(),
                "Accuracy": round(metrics["accuracy"], 4),
                "Macro Precision": round(metrics["macro_precision"], 4),
                "Macro Recall": round(metrics["macro_recall"], 4),
                "Macro F1-Score": round(metrics["macro_f1"], 4),
                "F1 Mentah": round(metrics["per_class"]["mentah"]["f1_score"], 4),
                "F1 Setengah Matang": round(metrics["per_class"]["setengah_matang"]["f1_score"], 4),
                "F1 Matang": round(metrics["per_class"]["matang"]["f1_score"], 4),
            }
        )

        logger.info(f"\n--- Hasil Evaluasi Test: {model_name.upper()} ---")
        logger.info(
            f"Accuracy: {metrics['accuracy']:.4f} | "
            f"Macro Precision: {metrics['macro_precision']:.4f} | "
            f"Macro Recall: {metrics['macro_recall']:.4f} | "
            f"Macro F1: {metrics['macro_f1']:.4f}"
        )
        for cls_name, cls_m in metrics["per_class"].items():
            logger.info(
                f"  Kelas '{cls_name:15s}' -> P: {cls_m['precision']:.4f}, "
                f"R: {cls_m['recall']:.4f}, F1: {cls_m['f1_score']:.4f} (n={cls_m['support']})"
            )
        logger.info(f"Confusion Matrix (baris=aktual, kolom=prediksi {TARGET_CLASSES}):")
        logger.info(f"\n{np.array(metrics['confusion_matrix'])}")

    comparison_df = pd.DataFrame(comparison_rows)
    logger.info("\n=== TABEL PERBANDINGAN MODEL (TEST SET) ===")
    logger.info("\n" + comparison_df.to_string(index=False))

    best_model_name = select_best_model(eval_results)
    best_model_src = model_files[best_model_name]
    best_model_dst = models_dir / "best_model.joblib"
    shutil.copy2(best_model_src, best_model_dst)

    logger.info(
        f"\nModel terbaik terpilih: {best_model_name.upper()} "
        f"(Macro F1 = {eval_results[best_model_name]['macro_f1']:.4f}) -> Disimpan ke {best_model_dst}"
    )

    # Perbarui model_metadata.json dengan hasil evaluasi dan model terbaik
    meta_path = models_dir / "model_metadata.json"
    if meta_path.exists():
        with open(meta_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)
    else:
        metadata = {}

    metadata["best_model"] = {
        "name": best_model_name,
        "file": "best_model.joblib",
        "selection_criterion": "Macro F1-score tertinggi dengan kestabilan F1 antar kelas",
        "test_metrics": eval_results[best_model_name],
    }
    metadata["test_evaluation"] = eval_results

    save_json(metadata, meta_path)
    results_dir = ensure_dir(results_dir)
    comparison_df.to_csv(results_dir / "model_comparison_test.csv", index=False)
    save_json(eval_results, results_dir / "test_evaluation_metrics.json")

    return eval_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluasi model klasifikasi buah kopi pada test set.")
    parser.add_argument("--features_csv", type=str, default="results/features_dataset.csv")
    parser.add_argument("--models_dir", type=str, default="models")
    parser.add_argument("--results_dir", type=str, default="results")
    args = parser.parse_args()
    run_evaluation(Path(args.features_csv), Path(args.models_dir), Path(args.results_dir))