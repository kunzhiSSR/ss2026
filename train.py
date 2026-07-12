import argparse
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from ml_utils import (
    FEATURE_VERSION,
    IMAGE_SIZE,
    binary_metrics,
    find_threshold_for_max_fpr,
    read_cleaned_labeled_split,
    read_labeled_split,
    save_npz,
    write_json,
)


MAX_FPR = 0.20
CNN_NORMALIZE = True
CNN_HIGH_PASS = True
RANDOM_ERASE_PROB = 0.25
CALIBRATION_TARGETS = [
    0.02,
    0.05,
    0.08,
    0.10,
    0.12,
    0.14,
    0.15,
    0.16,
    0.17,
    0.18,
    0.19,
    0.20,
]


def positive_scores(model, x):
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(x)
        if probabilities.shape[1] == 2:
            return probabilities[:, 1]
        real_columns = np.flatnonzero(np.asarray(model.classes_) == 0)
        if real_columns.size != 1:
            raise ValueError("The multiclass detector must contain source_class 0.")
        return 1.0 - probabilities[:, real_columns[0]]
    if hasattr(model, "decision_function"):
        scores = model.decision_function(x)
        return 1.0 / (1.0 + np.exp(-scores))
    return model.predict(x)


def load_or_create_train_features(artifacts_dir):
    prepared_dir = artifacts_dir / "prepared"
    prepared_dir.mkdir(parents=True, exist_ok=True)
    feature_path = prepared_dir / f"train_texture_features_{FEATURE_VERSION}.npz"
    meta_path = prepared_dir / f"train_texture_features_{FEATURE_VERSION}_meta.json"
    cleaned_train_dir = artifacts_dir / "cleaned" / "train"
    manifest_path = cleaned_train_dir / "manifest.csv"

    if feature_path.exists() and meta_path.exists():
        cached = np.load(feature_path, allow_pickle=True)
        return {
            "x": cached["x"],
            "y": cached["y"],
            "source_class": cached["source_class"],
            "row_source": cached["row_source"],
        }, str(feature_path), True

    data = read_cleaned_labeled_split(cleaned_train_dir)
    save_npz(feature_path, **data)
    write_json(
        meta_path,
        {
            "path": str(feature_path),
            "cleaned_manifest": str(manifest_path),
            "feature_source": "cleaned_rgb_texture_frequency_features",
            "feature_version": FEATURE_VERSION,
            "image_size": IMAGE_SIZE,
            "n_samples": int(data["x"].shape[0]),
            "n_features": int(data["x"].shape[1]),
            "n_real": int((data["y"] == 0).sum()),
            "n_ai": int((data["y"] == 1).sum()),
        },
    )
    return data, str(feature_path), False


def parse_args():
    parser = argparse.ArgumentParser(description="Train and calibrate the Task 1.2 detector.")
    parser.add_argument("--timeout_seconds", type=int, default=1800)
    parser.add_argument("--data_dir", type=Path, default=Path("data"))
    parser.add_argument("--artifacts_dir", type=Path, default=Path("artifacts"))
    return parser.parse_args()


def main():
    args = parse_args()
    started = time.monotonic()
    model_dir = args.artifacts_dir / "models"
    task_dir = args.artifacts_dir / "task02"
    model_dir.mkdir(parents=True, exist_ok=True)
    task_dir.mkdir(parents=True, exist_ok=True)

    feature_started = time.monotonic()
    train_data, train_feature_path, used_train_feature_cache = load_or_create_train_features(
        args.artifacts_dir
    )
    cal_data = read_labeled_split(args.data_dir / "calibration", image_size=IMAGE_SIZE)
    val_data = read_labeled_split(args.data_dir / "validation", image_size=IMAGE_SIZE)
    val_aug_data = read_labeled_split(args.data_dir / "validation_augmented", image_size=IMAGE_SIZE)
    feature_seconds = round(time.monotonic() - feature_started, 3)

    candidates = {
        "hist_gradient_boosting_v1": HistGradientBoostingClassifier(
            max_iter=260,
            learning_rate=0.05,
            l2_regularization=0.1,
            random_state=0,
        ),
        "hist_gradient_boosting_v2": HistGradientBoostingClassifier(
            max_iter=500,
            learning_rate=0.03,
            l2_regularization=0.05,
            random_state=1,
        ),
        "hist_gradient_boosting_source_multiclass": HistGradientBoostingClassifier(
            max_iter=320,
            learning_rate=0.04,
            l2_regularization=0.1,
            random_state=2,
        ),
    }

    results = {}
    fitted_models = {}
    best_key = None
    best_score = (-1.0, -1.0)

    for model_name, model in candidates.items():
        if time.monotonic() - started > args.timeout_seconds * 0.90:
            break

        fit_started = time.monotonic()
        target = (
            train_data["source_class"]
            if model_name.endswith("source_multiclass")
            else train_data["y"]
        )
        model.fit(train_data["x"], target)
        fit_seconds = round(time.monotonic() - fit_started, 3)
        fitted_models[model_name] = model

        cal_scores = positive_scores(model, cal_data["x"])
        val_scores = positive_scores(model, val_data["x"])
        val_aug_scores = positive_scores(model, val_aug_data["x"])

        training = {
            "model_family": "hist_gradient_boosting",
            "feature_source": FEATURE_VERSION,
            "train_feature_path": train_feature_path,
            "used_train_feature_cache": used_train_feature_cache,
            "feature_seconds": feature_seconds,
            "fit_seconds": fit_seconds,
            "n_train": int(train_data["y"].shape[0]),
            "n_features": int(train_data["x"].shape[1]),
            "n_real": int((train_data["y"] == 0).sum()),
            "n_ai": int((train_data["y"] == 1).sum()),
        }

        for target_fpr in CALIBRATION_TARGETS:
            threshold = find_threshold_for_max_fpr(
                cal_scores,
                cal_data["y"],
                max_fpr=target_fpr,
            )
            key = f"{model_name}_cal{int(target_fpr * 100):02d}"
            metrics = {
                "model_name": model_name,
                "model_family": "sklearn",
                "calibration_target_fpr": target_fpr,
                "training": training,
                "calibration": binary_metrics(cal_scores, cal_data["y"], threshold),
                "validation": binary_metrics(val_scores, val_data["y"], threshold),
                "validation_augmented": binary_metrics(
                    val_aug_scores,
                    val_aug_data["y"],
                    threshold,
                ),
            }
            results[key] = metrics

            validation = metrics["validation"]
            fpr = validation["fpr_real"]
            recall = validation["recall_ai"]
            accuracy = validation["accuracy"]
            if fpr is not None and fpr <= MAX_FPR and (recall, accuracy) > best_score:
                best_key = key
                best_score = (recall, accuracy)

    if best_key is None:
        best_key = min(
            results,
            key=lambda name: (
                abs((results[name]["validation"]["fpr_real"] or 1.0) - MAX_FPR),
                -(results[name]["validation"]["recall_ai"] or 0.0),
            ),
        )

    best_name = results[best_key]["model_name"]
    model_path = model_dir / "task02_model.joblib"
    model_payload = {
        "model_type": "sklearn",
        "model": fitted_models[best_name],
        "threshold": results[best_key]["calibration"]["threshold"],
        "model_name": best_name,
        "selection_key": best_key,
        "max_fpr": MAX_FPR,
        "image_size": IMAGE_SIZE,
        "training": results[best_key]["training"],
    }
    joblib.dump(model_payload, model_path)

    summary = {
        "selected_model": best_key,
        "model_path": str(model_path),
        "results": results,
        "elapsed_seconds": round(time.monotonic() - started, 3),
    }
    write_json(task_dir / "training_metrics.json", summary)
    print(summary)


if __name__ == "__main__":
    main()
