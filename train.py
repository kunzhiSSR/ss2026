import argparse
import time
from pathlib import Path

import joblib
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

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
from ml_utils import binary_metrics, find_threshold_for_max_fpr, write_json


MAX_FPR = 0.20
CNN_NORMALIZE = True
CNN_HIGH_PASS = True
RANDOM_ERASE_PROB = 0.25
CALIBRATION_TARGETS = [0.02, 0.05, 0.08, 0.10, 0.12, 0.15, 0.18, 0.20]


def parse_args():
    parser = argparse.ArgumentParser(description="Train and calibrate the Task 1.2 detector.")
    parser.add_argument("--timeout_seconds", type=int, default=1800)
    parser.add_argument("--data_dir", type=Path, default=Path("data"))
    parser.add_argument("--artifacts_dir", type=Path, default=Path("artifacts"))
    return parser.parse_args()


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


class HighPassPathDataset(torch.utils.data.Dataset):
    def __init__(self, image_paths, labels):
        self.image_paths = image_paths
        self.labels = labels

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):
        x = image_file_to_tensor(self.image_paths[index])
        x = random_erase(x)
        x = prepare_cnn_tensor(x, normalize=CNN_NORMALIZE, high_pass=CNN_HIGH_PASS)
        return x, int(self.labels[index])


def train_highpass_cnn(cleaned_dir, timeout_at, image_size=CNN_IMAGE_SIZE, max_epochs=3):
    started = time.monotonic()
    configure_torch(seed=0)
    train_paths, train_labels = read_cleaned_paths(cleaned_dir / "train")
    sampler = balanced_sampler(train_labels, seed=0)
    data_ready_at = time.monotonic()

    model = HighPassCNN(k=8, dropout=0.35)
    loader = DataLoader(
        HighPassPathDataset(train_paths, train_labels),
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
        "architecture": "HighPassCNN(k=8, dropout=0.35, input=RGB+high_pass)",
        "epochs_requested": max_epochs,
        "epochs_completed": epochs_completed,
        "n_train": len(train_labels),
        "n_real": int((train_labels == 0).sum()),
        "n_ai": int((train_labels == 1).sum()),
        "sampler": "WeightedRandomSampler",
        "normalize": CNN_NORMALIZE,
        "high_pass": CNN_HIGH_PASS,
        "random_erasing": {
            "probability": RANDOM_ERASE_PROB,
            "min_size": 8,
            "max_size": 24,
            "fill": 0.5,
        },
        "data_loading_seconds": round(data_ready_at - started, 3),
        "training_seconds": round(finished - data_ready_at, 3),
        "elapsed_seconds": round(finished - started, 3),
    }


def main():
    args = parse_args()
    started = time.monotonic()
    model_dir = args.artifacts_dir / "models"
    task_dir = args.artifacts_dir / "task02"
    model_dir.mkdir(parents=True, exist_ok=True)
    task_dir.mkdir(parents=True, exist_ok=True)

    results = {}
    fitted_models = {}
    best_key = None
    best_score = (-1.0, -1.0)

    cnn_timeout_at = started + args.timeout_seconds * 0.92
    cleaned_dir = args.artifacts_dir / "cleaned"
    cnn_model, cnn_training = train_highpass_cnn(cleaned_dir, cnn_timeout_at)
    fitted_models["highpass_cnn"] = {
        "model_type": "cnn",
        "model": cnn_model,
        "training": cnn_training,
        "image_size": CNN_IMAGE_SIZE,
    }

    cal_bytes, y_cal = read_labeled_bytes(args.data_dir / "calibration")
    val_bytes, y_val = read_labeled_bytes(args.data_dir / "validation")
    val_aug_bytes, y_val_aug = read_labeled_bytes(args.data_dir / "validation_augmented")

    cnn_scoring_started = time.monotonic()
    cal_scores = cnn_scores(
        cnn_model,
        cal_bytes,
        image_size=CNN_IMAGE_SIZE,
        normalize=CNN_NORMALIZE,
        high_pass=CNN_HIGH_PASS,
    )
    val_scores = cnn_scores(
        cnn_model,
        val_bytes,
        image_size=CNN_IMAGE_SIZE,
        normalize=CNN_NORMALIZE,
        high_pass=CNN_HIGH_PASS,
    )
    val_aug_scores = cnn_scores(
        cnn_model,
        val_aug_bytes,
        image_size=CNN_IMAGE_SIZE,
        normalize=CNN_NORMALIZE,
        high_pass=CNN_HIGH_PASS,
    )
    cnn_scoring_seconds = round(time.monotonic() - cnn_scoring_started, 3)
    cnn_training["scoring_seconds"] = cnn_scoring_seconds
    cnn_training["total_with_scoring_seconds"] = round(
        cnn_training["elapsed_seconds"] + cnn_scoring_seconds, 3
    )

    for target_fpr in CALIBRATION_TARGETS:
        threshold = find_threshold_for_max_fpr(cal_scores, y_cal, max_fpr=target_fpr)
        key = f"highpass_cnn_cal{int(target_fpr * 100):02d}"
        metrics = {
            "model_name": "highpass_cnn",
            "model_family": "cnn",
            "calibration_target_fpr": target_fpr,
            "training": cnn_training,
            "calibration": binary_metrics(cal_scores, y_cal, threshold),
            "validation": binary_metrics(val_scores, y_val, threshold),
            "validation_augmented": binary_metrics(val_aug_scores, y_val_aug, threshold),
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
    cnn_state_path = model_dir / "task02_highpass_cnn.pt"
    torch.save(fitted_models[best_name]["model"].state_dict(), cnn_state_path)
    model_payload = {
        "model_type": "cnn",
        "model_state_path": str(cnn_state_path),
        "cnn_architecture": "HighPassCNN(k=8, dropout=0.35, input=RGB+high_pass)",
        "cnn_normalize": CNN_NORMALIZE,
        "cnn_high_pass": CNN_HIGH_PASS,
        "threshold": results[best_key]["calibration"]["threshold"],
        "model_name": best_name,
        "selection_key": best_key,
        "max_fpr": MAX_FPR,
        "image_size": fitted_models[best_name]["image_size"],
        "training": fitted_models[best_name]["training"],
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
