import argparse
import time
from pathlib import Path

import joblib
import pandas as pd

from cnn_utils import HighPassCNN, ReferenceCNN, cnn_scores, read_predict_bytes
from ml_utils import IMAGE_SIZE, read_predict_split
from train import positive_scores


def build_cnn(architecture):
    if str(architecture).startswith(("HighPassCNN", "StrongCNN")):
        num_classes = 6 if "num_classes=6" in str(architecture) else 2
        if "k=8" in str(architecture):
            return HighPassCNN(k=8, dropout=0.35, num_classes=num_classes)
        return HighPassCNN(k=16, dropout=0.35, num_classes=num_classes)
    return ReferenceCNN(k=16)


def parse_args():
    parser = argparse.ArgumentParser(description="Predict labels for the Task 1.2 holdout split.")
    parser.add_argument("--timeout_seconds", type=int, default=600)
    parser.add_argument("--data_dir", type=Path, default=Path("data"))
    parser.add_argument("--artifacts_dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--image_size", type=int, default=IMAGE_SIZE)
    return parser.parse_args()


def main():
    args = parse_args()
    started = time.monotonic()
    model_path = args.artifacts_dir / "models" / "task02_model.joblib"
    output_dir = args.artifacts_dir / "task02"
    output_dir.mkdir(parents=True, exist_ok=True)

    payload = joblib.load(model_path)
    threshold = payload["threshold"]

    if payload.get("model_type") == "cnn":
        import torch

        model = build_cnn(payload.get("cnn_architecture"))
        model.load_state_dict(torch.load(payload["model_state_path"], map_location="cpu"))
        image_bytes, row_ids = read_predict_bytes(args.data_dir / "predict")
        scores = cnn_scores(
            model,
            image_bytes,
            image_size=payload.get("image_size", args.image_size),
            normalize=payload.get("cnn_normalize", False),
            high_pass=payload.get("cnn_high_pass", False),
        )
        labels = (scores >= threshold).astype(int)
    elif payload.get("model_type") == "sklearn":
        predict_data = read_predict_split(
            args.data_dir / "predict",
            image_size=payload.get("image_size", args.image_size),
        )
        scores = positive_scores(payload["model"], predict_data["x"])
        row_ids = predict_data["row_id"]
        labels = (scores >= threshold).astype(int)
    else:
        raise ValueError(f"Unsupported Task 1.2 model type: {payload.get('model_type')}")

    output = pd.DataFrame(
        {
            "row_id": row_ids,
            "predicted_label": labels,
        }
    ).sort_values("row_id")
    output.to_csv(output_dir / "predictions.csv", index=False)

    print(
        {
            "output": str(output_dir / "predictions.csv"),
            "n_predictions": int(len(output)),
            "positive_rate": float(output["predicted_label"].mean()),
            "elapsed_seconds": round(time.monotonic() - started, 3),
        }
    )


if __name__ == "__main__":
    main()
