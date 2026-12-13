import argparse
from pathlib import Path
from typing import Any, Dict
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from feature_extraction import get_feature_names
from utils import TARGET_CLASSES, ensure_dir, save_json, setup_logger

logger = setup_logger("evaluate")


def evaluate_models(
    features_csv: Path,
    models_dir: Path,
    results_dir: Path,
) -> Dict[str, Any]:
    df = pd.read_csv(features_csv)
    feature_names = get_feature_names()

    test_df = df[df["split"] == "test"].reset_index(drop=True)
    if test_df.empty:
        raise ValueError("Split 'test' kosong. Pastikan dataset memiliki data test.")

    X_test = test_df[feature_names].values
    y_test = test_df["label_idx"].values

    candidates = {
        "svm": models_dir / "svm_model.joblib",
        "knn": models_dir / "knn_model.joblib",
        "random_forest": models_dir / "random_forest_model.joblib",
    }

    ensure_dir(results_dir)
    eval_report: Dict[str, Any] = {
        "test_samples": int(len(X_test)),
        "target_classes": TARGET_CLASSES,
        "models": {},
        "best_model": None,
    }

    best_name: str | None = None
    best_model_obj: Any = None
    best_macro_f1 = -1.0

    for name, model_file in candidates.items():
        if not model_file.exists():
            logger.warning(f"File model '{model_file}' tidak ditemukan, dilewati.")
            continue

        model = joblib.load(model_file)
        y_pred = model.predict(X_test)

        acc = float(accuracy_score(y_test, y_pred))
        macro_f1 = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
        weighted_f1 = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))
        macro_precision = float(
            precision_score(y_test, y_pred, average="macro", zero_division=0)
        )
        macro_recall = float(recall_score(y_test, y_pred, average="macro", zero_division=0))
        cm = confusion_matrix(y_test, y_pred, labels=[0, 1, 2])
        cls_report = classification_report(
            y_test,
            y_pred,
            target_names=TARGET_CLASSES,
            digits=4,
            output_dict=True,
            zero_division=0,
        )

        logger.info(
            f"[{name.upper()}] Test Acc: {acc:.4f} | Macro F1: {macro_f1:.4f} | Weighted F1: {weighted_f1:.4f}"
        )
        print(f"\n=== Confusion Matrix ({name}) ===")
        print(pd.DataFrame(cm, index=TARGET_CLASSES, columns=TARGET_CLASSES))
        print(
            classification_report(
                y_test, y_pred, target_names=TARGET_CLASSES, digits=4, zero_division=0
            )
        )

        eval_report["models"][name] = {
            "test_accuracy": acc,
            "test_macro_f1": macro_f1,
            "test_weighted_f1": weighted_f1,
            "test_macro_precision": macro_precision,
            "test_macro_recall": macro_recall,
            "confusion_matrix": cm.tolist(),
            "classification_report": cls_report,
        }

        if macro_f1 > best_macro_f1:
            best_macro_f1 = macro_f1
            best_name = name
            best_model_obj = model

    if best_model_obj is None or best_name is None:
        raise RuntimeError("Tidak ada model valid yang berhasil dievaluasi.")

    best_model_path = models_dir / "best_model.joblib"
    joblib.dump(best_model_obj, best_model_path)
    eval_report["best_model"] = {
        "name": best_name,
        "test_macro_f1": best_macro_f1,
        "saved_to": str(best_model_path),
    }

    save_json(eval_report, results_dir / "test_evaluation.json")
    logger.info(
        f"Model terbaik pada test set: '{best_name}' (Macro F1: {best_macro_f1:.4f}) -> disimpan ke {best_model_path}"
    )
    return eval_report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluasi model klasifikasi buah kopi pada test set.")
    parser.add_argument("--features_csv", type=str, default="results/features_dataset.csv")
    parser.add_argument("--models_dir", type=str, default="models")
    parser.add_argument("--results_dir", type=str, default="results")
    args = parser.parse_args()
    evaluate_models(Path(args.features_csv), Path(args.models_dir), Path(args.results_dir))
