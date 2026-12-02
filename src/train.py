import argparse
from pathlib import Path
from typing import Any, Dict, List, Tuple
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from feature_extraction import get_feature_names
from utils import CLASS_TO_IDX, IDX_TO_CLASS, TARGET_CLASSES, ensure_dir, save_json, setup_logger

logger = setup_logger("train")
RANDOM_STATE = 42


def tune_svm(
    X_train: np.ndarray, y_train: np.ndarray, X_valid: np.ndarray, y_valid: np.ndarray
) -> Tuple[Dict[str, Any], float, List[Dict[str, Any]]]:
    """Seleksi hyperparameter SVM (RBF, StandardScaler, class_weight='balanced') pada validation."""
    param_grid = [
        {"C": c, "gamma": g}
        for c in [0.1, 1.0, 5.0, 10.0, 50.0, 100.0]
        for g in ["scale", "auto", 0.01, 0.05, 0.1]
    ]

    best_score = -1.0
    best_params: Dict[str, Any] = {}
    history: List[Dict[str, Any]] = []

    for params in param_grid:
        pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    SVC(
                        kernel="rbf",
                        C=params["C"],
                        gamma=params["gamma"],
                        class_weight="balanced",
                        probability=True,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        )
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_valid)
        macro_f1 = float(f1_score(y_valid, preds, average="macro", zero_division=0))
        acc = float(accuracy_score(y_valid, preds))

        history.append({"params": params, "val_macro_f1": macro_f1, "val_accuracy": acc})
        if macro_f1 > best_score:
            best_score = macro_f1
            best_params = params

    logger.info(f"[SVM] Best validation Macro F1: {best_score:.4f} | Params: {best_params}")
    return best_params, best_score, history


def tune_knn(
    X_train: np.ndarray, y_train: np.ndarray, X_valid: np.ndarray, y_valid: np.ndarray
) -> Tuple[Dict[str, Any], float, List[Dict[str, Any]]]:
    """Seleksi variasi k untuk KNN (StandardScaler, weights='distance', baseline k=5) pada validation."""
    k_candidates = [3, 5, 7, 9, 11, 15, 21]
    metric_candidates = ["euclidean", "manhattan"]

    best_score = -1.0
    best_params: Dict[str, Any] = {"n_neighbors": 5, "metric": "euclidean"}
    history: List[Dict[str, Any]] = []

    for k in k_candidates:
        if k > len(X_train):
            continue
        for metric in metric_candidates:
            pipe = Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "clf",
                        KNeighborsClassifier(
                            n_neighbors=k,
                            weights="distance",
                            metric=metric,
                            n_jobs=-1,
                        ),
                    ),
                ]
            )
            pipe.fit(X_train, y_train)
            preds = pipe.predict(X_valid)
            macro_f1 = float(f1_score(y_valid, preds, average="macro", zero_division=0))
            acc = float(accuracy_score(y_valid, preds))

            params = {"n_neighbors": k, "metric": metric}
            history.append({"params": params, "val_macro_f1": macro_f1, "val_accuracy": acc})
            if macro_f1 > best_score:
                best_score = macro_f1
                best_params = params

    logger.info(f"[KNN] Best validation Macro F1: {best_score:.4f} | Params: {best_params}")
    return best_params, best_score, history


def tune_random_forest(
    X_train: np.ndarray, y_train: np.ndarray, X_valid: np.ndarray, y_valid: np.ndarray
) -> Tuple[Dict[str, Any], float, List[Dict[str, Any]]]:
    """Seleksi hyperparameter Random Forest (baseline n_estimators=400, max_features='sqrt') pada validation."""
    param_grid = [
        {"n_estimators": 400, "max_depth": None, "min_samples_split": 2, "min_samples_leaf": 1},
        {"n_estimators": 400, "max_depth": 10, "min_samples_split": 2, "min_samples_leaf": 1},
        {"n_estimators": 400, "max_depth": 15, "min_samples_split": 2, "min_samples_leaf": 1},
        {"n_estimators": 400, "max_depth": 20, "min_samples_split": 5, "min_samples_leaf": 2},
        {"n_estimators": 600, "max_depth": None, "min_samples_split": 2, "min_samples_leaf": 1},
        {"n_estimators": 600, "max_depth": 15, "min_samples_split": 4, "min_samples_leaf": 1},
    ]

    best_score = -1.0
    best_params: Dict[str, Any] = param_grid[0]
    history: List[Dict[str, Any]] = []

    for params in param_grid:
        clf = RandomForestClassifier(
            n_estimators=params["n_estimators"],
            max_features="sqrt",
            max_depth=params["max_depth"],
            min_samples_split=params["min_samples_split"],
            min_samples_leaf=params["min_samples_leaf"],
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        clf.fit(X_train, y_train)
        preds = clf.predict(X_valid)
        macro_f1 = float(f1_score(y_valid, preds, average="macro", zero_division=0))
        acc = float(accuracy_score(y_valid, preds))

        history.append({"params": params, "val_macro_f1": macro_f1, "val_accuracy": acc})
        if macro_f1 > best_score:
            best_score = macro_f1
            best_params = params

    logger.info(
        f"[Random Forest] Best validation Macro F1: {best_score:.4f} | Params: {best_params}"
    )
    return best_params, best_score, history


def train_all_models(features_csv: Path, models_dir: Path, results_dir: Path) -> Dict[str, Any]:
    """
    1. Memuat dataset fitur.
    2. Tuning SVM, KNN, dan Random Forest menggunakan train -> valid.
    3. Melatih ulang ketiga model final menggunakan gabungan train + valid.
    4. Menyimpan model Joblib dan informasi tuning.
    """
    df = pd.read_csv(features_csv)
    feature_names = get_feature_names()

    train_df = df[df["split"] == "train"].reset_index(drop=True)
    valid_df = df[df["split"] == "valid"].reset_index(drop=True)

    if train_df.empty or valid_df.empty:
        raise ValueError("Split 'train' atau 'valid' kosong. Pastikan preprocessing berjalan benar.")

    X_train = train_df[feature_names].values
    y_train = train_df["label_idx"].values

    X_valid = valid_df[feature_names].values
    y_valid = valid_df["label_idx"].values

    logger.info(f"Jumlah sampel Train: {len(X_train)} | Validation: {len(X_valid)}")

    # 1. Tuning menggunakan validation set
    svm_params, svm_val_f1, svm_hist = tune_svm(X_train, y_train, X_valid, y_valid)
    knn_params, knn_val_f1, knn_hist = tune_knn(X_train, y_train, X_valid, y_valid)
    rf_params, rf_val_f1, rf_hist = tune_random_forest(X_train, y_train, X_valid, y_valid)

    # 2. Gabungkan train + validation untuk pelatihan model final (tanpa menyentuh test)
    X_train_full = np.vstack([X_train, X_valid])
    y_train_full = np.concatenate([y_train, y_valid])
    logger.info(f"Melatih ulang model final dengan gabungan Train + Valid ({len(X_train_full)} sampel)...")

    final_svm = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                SVC(
                    kernel="rbf",
                    C=svm_params["C"],
                    gamma=svm_params["gamma"],
                    class_weight="balanced",
                    probability=True,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    final_svm.fit(X_train_full, y_train_full)

    final_knn = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                KNeighborsClassifier(
                    n_neighbors=knn_params["n_neighbors"],
                    weights="distance",
                    metric=knn_params["metric"],
                    n_jobs=-1,
                ),
            ),
        ]
    )
    final_knn.fit(X_train_full, y_train_full)

    final_rf = RandomForestClassifier(
        n_estimators=rf_params["n_estimators"],
        max_features="sqrt",
        max_depth=rf_params["max_depth"],
        min_samples_split=rf_params["min_samples_split"],
        min_samples_leaf=rf_params["min_samples_leaf"],
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    final_rf.fit(X_train_full, y_train_full)

    # 3. Simpan seluruh artefak model
    models_dir = ensure_dir(models_dir)
    results_dir = ensure_dir(results_dir)

    joblib.dump(final_svm, models_dir / "svm_model.joblib")
    joblib.dump(final_knn, models_dir / "knn_model.joblib")
    joblib.dump(final_rf, models_dir / "random_forest_model.joblib")

    training_summary = {
        "random_state": RANDOM_STATE,
        "num_features": len(feature_names),
        "feature_names": feature_names,
        "target_classes": TARGET_CLASSES,
        "class_to_idx": CLASS_TO_IDX,
        "idx_to_class": {str(k): v for k, v in IDX_TO_CLASS.items()},
        "train_samples": int(len(X_train)),
        "valid_samples": int(len(X_valid)),
        "train_plus_valid_samples": int(len(X_train_full)),
        "models": {
            "svm": {
                "best_params": svm_params,
                "validation_macro_f1": svm_val_f1,
                "model_file": "svm_model.joblib",
            },
            "knn": {
                "best_params": knn_params,
                "validation_macro_f1": knn_val_f1,
                "model_file": "knn_model.joblib",
            },
            "random_forest": {
                "best_params": rf_params,
                "validation_macro_f1": rf_val_f1,
                "model_file": "random_forest_model.joblib",
            },
        },
    }

    save_json(training_summary, models_dir / "model_metadata.json")
    save_json(
        {"svm": svm_hist, "knn": knn_hist, "random_forest": rf_hist},
        results_dir / "validation_tuning_history.json",
    )
    logger.info(f"Model SVM, KNN, dan Random Forest berhasil disimpan di {models_dir}")
    return training_summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pelatihan dan seleksi model klasifikasi buah kopi.")
    parser.add_argument("--features_csv", type=str, default="results/features_dataset.csv")
    parser.add_argument("--models_dir", type=str, default="models")
    parser.add_argument("--results_dir", type=str, default="results")
    args = parser.parse_args()
    train_all_models(Path(args.features_csv), Path(args.models_dir), Path(args.results_dir))