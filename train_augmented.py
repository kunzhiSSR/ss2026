import argparse
import io
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image, ImageFilter
from sklearn.ensemble import HistGradientBoostingClassifier
from torch.utils.data import DataLoader, Dataset

from cnn_utils import (
    CNN_IMAGE_SIZE,
    HighPassCNN,
    balanced_sampler,
    cnn_scores,
    configure_torch,
    image_file_to_tensor,
    prepare_cnn_tensor,
    read_cleaned_paths,
    read_labeled_bytes,
)
from ml_utils import (
    IMAGE_SIZE,
    binary_metrics,
    extract_features_from_image,
    find_threshold_for_max_fpr,
    read_labeled_split,
    save_npz,
    write_json,
)
from train import positive_scores


MAX_FPR = 0.20
CALIBRATION_TARGETS = [0.02, 0.05, 0.08, 0.10, 0.12, 0.15, 0.18, 0.20]
ENSEMBLE_WEIGHTS = np.linspace(0.1, 0.9, 9)
CNN_NORMALIZE = True
CNN_HIGH_PASS = True
RANDOM_ERASE_PROB = 0.25


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train the Task 1.3 augmentation-aware engineered-feature detector."
    )
    parser.add_argument("--timeout_seconds", type=int, default=1800)
    parser.add_argument("--data_dir", type=Path, default=Path("data"))
    parser.add_argument("--artifacts_dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--image_size", type=int, default=IMAGE_SIZE)
    return parser.parse_args()


def deterministic_augment(image, index):
    mode = index % 5
    if mode == 0:
        return image
    if mode == 1:
        return image.filter(ImageFilter.GaussianBlur(radius=0.7))
    if mode == 2:
        small = image.resize((96, 96), Image.Resampling.BILINEAR)
        return small.resize(image.size, Image.Resampling.BICUBIC)
    if mode == 3:
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=55)
        buffer.seek(0)
        with Image.open(buffer) as compressed:
            compressed.load()
            return compressed.convert("RGB")

    rng = np.random.default_rng(index)
    array = np.asarray(image, dtype=np.float32)
    noise = rng.normal(0.0, 4.0, size=array.shape)
    array = np.clip(array + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(array, mode="RGB")


def random_erase(x, probability=RANDOM_ERASE_PROB, min_size=8, max_size=24):
    if torch.rand(()) >= probability:
        return x
    _, height, width = x.shape
    erase_h = int(torch.randint(min_size, max_size + 1, ()).item())
    erase_w = int(torch.randint(min_size, max_size + 1, ()).item())
    top = int(torch.randint(0, max(1, height - erase_h + 1), ()).item())
    left = int(torch.randint(0, max(1, width - erase_w + 1), ()).item())
    x = x.clone()
    x[:, top : top + erase_h, left : left + erase_w] = 0.5
    return x


class AugmentedPathImageDataset(Dataset):
    def __init__(self, image_paths, labels, normalize=False):
        self.image_paths = image_paths
        self.labels = labels
        self.normalize = normalize

    def __len__(self):
        return len(self.image_paths) * 2

    def __getitem__(self, index):
        base_index = index // 2
        image_path = self.image_paths[base_index]
        label = int(self.labels[base_index])

        if index % 2 == 0:
            x = image_file_to_tensor(image_path)
            x = random_erase(x)
            x = prepare_cnn_tensor(x, normalize=self.normalize, high_pass=CNN_HIGH_PASS)
            return x, label

        with Image.open(image_path) as image:
            image.load()
            image = image.convert("RGB")
            augmented = deterministic_augment(image, base_index)
        array = np.asarray(augmented, dtype=np.float32) / 255.0
        array = np.transpose(array, (2, 0, 1))
        x = torch.from_numpy(array)
        x = random_erase(x)
        x = prepare_cnn_tensor(x, normalize=self.normalize, high_pass=CNN_HIGH_PASS)
        return x, label


def train_augmented_strong_cnn(cleaned_train_dir, timeout_at, max_epochs=3):
    started = time.monotonic()
    configure_torch(seed=13)
    image_paths, labels = read_cleaned_paths(cleaned_train_dir)
    repeated_labels = np.repeat(labels, 2)
    sampler = balanced_sampler(repeated_labels, seed=13)
    data_ready_at = time.monotonic()

    model = HighPassCNN(k=16, dropout=0.35)
    loader = DataLoader(
        AugmentedPathImageDataset(image_paths, labels, normalize=CNN_NORMALIZE),
        batch_size=128,
        sampler=sampler,
        num_workers=0,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=7e-4, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    model.train()
    epochs_completed = 0
    for _ in range(max_epochs):
        if time.monotonic() > timeout_at:
            break
        for x, y in loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            if time.monotonic() > timeout_at:
                break
        epochs_completed += 1

    finished = time.monotonic()
    return model, {
        "architecture": "HighPassCNN(k=16, dropout=0.35, input=RGB+high_pass)",
        "epochs_requested": max_epochs,
        "epochs_completed": epochs_completed,
        "augmentation": [
            "identity",
            "gaussian_blur",
            "downscale_upscale",
            "jpeg_compression",
            "gaussian_noise",
        ],
        "sampler": "WeightedRandomSampler",
        "normalize": CNN_NORMALIZE,
        "high_pass": CNN_HIGH_PASS,
        "random_erasing": {
            "probability": RANDOM_ERASE_PROB,
            "min_size": 8,
            "max_size": 24,
            "fill": 0.5,
        },
        "n_train_base": int(len(labels)),
        "n_train_augmented_view": int(len(repeated_labels)),
        "n_real_base": int((labels == 0).sum()),
        "n_ai_base": int((labels == 1).sum()),
        "data_loading_seconds": round(data_ready_at - started, 3),
        "training_seconds": round(finished - data_ready_at, 3),
        "elapsed_seconds": round(finished - started, 3),
    }


def read_cleaned_train_with_augmentations(cleaned_train_dir, timeout_at):
    manifest = pd.read_csv(cleaned_train_dir / "manifest.csv")
    xs = []
    ys = []
    source_classes = []

    for index, row in manifest.iterrows():
        if time.monotonic() > timeout_at:
            raise TimeoutError("Stopping before timeout while extracting augmented train features.")

        image_path = cleaned_train_dir / row["image_path"]
        label = int(row["label"])
        source_class = int(row["source_class"])

        with Image.open(image_path) as image:
            image.load()
            image = image.convert("RGB")
            xs.append(extract_features_from_image(image))
            ys.append(label)
            source_classes.append(source_class)

            augmented = deterministic_augment(image, int(index))
            xs.append(extract_features_from_image(augmented))
            ys.append(label)
            source_classes.append(source_class)

    return {
        "x": np.vstack(xs).astype(np.float32),
        "y": np.asarray(ys, dtype=np.int8),
        "source_class": np.asarray(source_classes, dtype=np.int8),
    }


def load_or_create_augmented_train(args, timeout_at):
    prepared_dir = args.artifacts_dir / "prepared"
    prepared_dir.mkdir(parents=True, exist_ok=True)
    output_path = prepared_dir / "train_augmented_features.npz"
    meta_path = prepared_dir / "train_augmented_features_meta.json"

    cleaned_manifest = args.artifacts_dir / "cleaned" / "train" / "manifest.csv"
    if not cleaned_manifest.exists():
        raise FileNotFoundError("Missing cleaned train manifest. Run clean.py before train_augmented.py.")

    if output_path.exists() and meta_path.exists():
        cached = np.load(output_path, allow_pickle=True)
        return {
            "x": cached["x"],
            "y": cached["y"],
            "source_class": cached["source_class"],
        }, str(output_path)

    data = read_cleaned_train_with_augmentations(cleaned_manifest.parent, timeout_at)
    save_npz(output_path, **data)
    write_json(
        meta_path,
        {
            "path": str(output_path),
            "cleaned_manifest": str(cleaned_manifest),
            "feature_source": "cleaned_train_plus_deterministic_augmentations",
            "n_samples": int(data["x"].shape[0]),
            "n_features": int(data["x"].shape[1]),
            "n_real": int((data["y"] == 0).sum()),
            "n_ai": int((data["y"] == 1).sum()),
        },
    )
    return data, str(output_path)


def main():
    args = parse_args()
    started = time.monotonic()
    model_dir = args.artifacts_dir / "models"
    task_dir = args.artifacts_dir / "task03"
    prepared_dir = args.artifacts_dir / "prepared"
    model_dir.mkdir(parents=True, exist_ok=True)
    task_dir.mkdir(parents=True, exist_ok=True)
    prepared_dir.mkdir(parents=True, exist_ok=True)

    train_timeout_at = started + args.timeout_seconds * 0.65
    train_data, train_feature_path = load_or_create_augmented_train(args, train_timeout_at)

    x_train = train_data["x"]
    y_train = train_data["y"]
    cal_aug = read_labeled_split(args.data_dir / "calibration_augmented", image_size=args.image_size)
    val = read_labeled_split(args.data_dir / "validation", image_size=args.image_size)
    val_aug = read_labeled_split(args.data_dir / "validation_augmented", image_size=args.image_size)
    cal_aug_bytes, _ = read_labeled_bytes(args.data_dir / "calibration_augmented")
    val_bytes, _ = read_labeled_bytes(args.data_dir / "validation")
    val_aug_bytes, _ = read_labeled_bytes(args.data_dir / "validation_augmented")

    candidates = {
        "hist_gradient_boosting_augmented": HistGradientBoostingClassifier(
            max_iter=260,
            learning_rate=0.05,
            l2_regularization=0.1,
            random_state=13,
        )
    }

    results = {}
    fitted_models = {}
    classical_scores = {}
    best_key = None
    best_score = (-1.0, -1.0)

    for model_name, model in candidates.items():
        if time.monotonic() - started > args.timeout_seconds * 0.90:
            break

        model.fit(x_train, y_train)
        fitted_models[model_name] = model

        cal_scores = positive_scores(model, cal_aug["x"])
        val_scores = positive_scores(model, val["x"])
        val_aug_scores = positive_scores(model, val_aug["x"])
        classical_scores[model_name] = {
            "calibration_augmented": cal_scores,
            "validation": val_scores,
            "validation_augmented": val_aug_scores,
        }

    cnn_model = None
    cnn_training = None
    if time.monotonic() - started < args.timeout_seconds * 0.90:
        cnn_timeout_at = started + args.timeout_seconds * 0.95
        cnn_model, cnn_training = train_augmented_strong_cnn(
            args.artifacts_dir / "cleaned" / "train",
            cnn_timeout_at,
            max_epochs=3,
        )

        cnn_scoring_started = time.monotonic()
        cnn_cal_scores = cnn_scores(
            cnn_model,
            cal_aug_bytes,
            image_size=CNN_IMAGE_SIZE,
            normalize=CNN_NORMALIZE,
            high_pass=CNN_HIGH_PASS,
        )
        cnn_val_scores = cnn_scores(
            cnn_model,
            val_bytes,
            image_size=CNN_IMAGE_SIZE,
            normalize=CNN_NORMALIZE,
            high_pass=CNN_HIGH_PASS,
        )
        cnn_val_aug_scores = cnn_scores(
            cnn_model,
            val_aug_bytes,
            image_size=CNN_IMAGE_SIZE,
            normalize=CNN_NORMALIZE,
            high_pass=CNN_HIGH_PASS,
        )
        cnn_training["scoring_seconds"] = round(time.monotonic() - cnn_scoring_started, 3)
        cnn_training["total_with_scoring_seconds"] = round(
            cnn_training["elapsed_seconds"] + cnn_training["scoring_seconds"], 3
        )

        for model_name, score_bundle in classical_scores.items():
            for weight_classical in ENSEMBLE_WEIGHTS:
                fused_cal = weight_classical * score_bundle["calibration_augmented"] + (
                    1.0 - weight_classical
                ) * cnn_cal_scores
                fused_val = weight_classical * score_bundle["validation"] + (
                    1.0 - weight_classical
                ) * cnn_val_scores
                fused_val_aug = weight_classical * score_bundle["validation_augmented"] + (
                    1.0 - weight_classical
                ) * cnn_val_aug_scores

                for target_fpr in CALIBRATION_TARGETS:
                    threshold = find_threshold_for_max_fpr(
                        fused_cal,
                        cal_aug["y"],
                        max_fpr=target_fpr,
                    )
                    key = (
                        f"hybrid_{model_name}_cnn_w{int(weight_classical * 100):03d}"
                        f"_cal{int(target_fpr * 100):02d}"
                    )
                    metrics = {
                        "model_name": f"hybrid_{model_name}_cnn",
                        "model_family": "score_ensemble",
                        "classical_model_name": model_name,
                        "cnn_model_name": "augmented_highpass_cnn",
                        "weight_classical": float(weight_classical),
                        "weight_cnn": float(1.0 - weight_classical),
                        "calibration_target_fpr": target_fpr,
                        "training": {
                            "classical_train_feature_path": train_feature_path,
                            "cnn": cnn_training,
                        },
                        "calibration_augmented": binary_metrics(fused_cal, cal_aug["y"], threshold),
                        "validation": binary_metrics(fused_val, val["y"], threshold),
                        "validation_augmented": binary_metrics(
                            fused_val_aug,
                            val_aug["y"],
                            threshold,
                        ),
                    }
                    results[key] = metrics

                    validation_augmented = metrics["validation_augmented"]
                    fpr = validation_augmented["fpr_real"]
                    recall = validation_augmented["recall_ai"]
                    accuracy = validation_augmented["accuracy"]
                    if fpr is not None and fpr <= MAX_FPR and (recall, accuracy) > best_score:
                        best_key = key
                        best_score = (recall, accuracy)
    else:
        raise TimeoutError("Not enough time left to train the CNN branch for the hybrid model.")

    if best_key is None:
        best_key = min(
            results,
            key=lambda name: (
                abs((results[name]["validation_augmented"]["fpr_real"] or 1.0) - MAX_FPR),
                -(results[name]["validation_augmented"]["recall_ai"] or 0.0),
            ),
        )

    model_path = model_dir / "task03_model.joblib"
    best_result = results[best_key]
    threshold = best_result["calibration_augmented"]["threshold"]
    if best_result["model_family"] == "score_ensemble":
        cnn_state_path = model_dir / "task03_augmented_reference_cnn.pt"
        torch.save(cnn_model.state_dict(), cnn_state_path)
        classical_name = best_result["classical_model_name"]
        payload = {
            "model_type": "hybrid",
            "classical_model": fitted_models[classical_name],
            "classical_model_name": classical_name,
            "cnn_model_state_path": str(cnn_state_path),
            "cnn_model_name": best_result["cnn_model_name"],
            "cnn_architecture": "HighPassCNN(k=16, dropout=0.35, input=RGB+high_pass)",
            "cnn_normalize": CNN_NORMALIZE,
            "cnn_high_pass": CNN_HIGH_PASS,
            "weight_classical": best_result["weight_classical"],
            "weight_cnn": best_result["weight_cnn"],
            "threshold": threshold,
            "model_name": best_result["model_name"],
            "selection_key": best_key,
            "max_fpr": MAX_FPR,
            "image_size": args.image_size,
            "cnn_image_size": CNN_IMAGE_SIZE,
        }
    elif best_result["model_family"] == "cnn":
        cnn_state_path = model_dir / "task03_augmented_reference_cnn.pt"
        torch.save(cnn_model.state_dict(), cnn_state_path)
        payload = {
            "model_type": "cnn",
            "model_state_path": str(cnn_state_path),
            "model_name": best_result["model_name"],
            "cnn_architecture": "HighPassCNN(k=16, dropout=0.35, input=RGB+high_pass)",
            "cnn_normalize": CNN_NORMALIZE,
            "cnn_high_pass": CNN_HIGH_PASS,
            "threshold": threshold,
            "selection_key": best_key,
            "max_fpr": MAX_FPR,
            "image_size": CNN_IMAGE_SIZE,
        }
    else:
        best_name = best_result["model_name"]
        payload = {
            "model_type": "sklearn",
            "model": fitted_models[best_name],
            "threshold": threshold,
            "model_name": best_name,
            "selection_key": best_key,
            "max_fpr": MAX_FPR,
            "image_size": args.image_size,
        }
    joblib.dump(payload, model_path)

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
