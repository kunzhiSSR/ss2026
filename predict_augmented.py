import argparse
import time
from pathlib import Path

import joblib
import pandas as pd
import torch

from cnn_utils import HighPassCNN, ReferenceCNN, cnn_scores, read_predict_bytes
from ml_utils import IMAGE_SIZE, read_predict_split
from train import positive_scores


def build_cnn(architecture):
    if str(architecture).startswith(("HighPassCNN", "StrongCNN")):
        return HighPassCNN(k=16, dropout=0.35)
    return ReferenceCNN(k=16)


def parse_args():
    parser = argparse.ArgumentParser(description="Predict labels for the Task 1.3 holdout split.")
    parser.add_argument("--timeout_seconds", type=int, default=600)
    parser.add_argument("--data_dir", type=Path, default=Path("data"))
    parser.add_argument("--artifacts_dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--image_size", type=int, default=IMAGE_SIZE)
    return parser.parse_args()


def main():
    args = parse_args()
    started = time.monotonic()
    model_path = args.artifacts_dir / "models" / "task03_model.joblib"
    output_dir = args.artifacts_dir / "task03"
    output_dir.mkdir(parents=True, exist_ok=True)

    payload = joblib.load(model_path)
    model_type = payload.get("model_type")

    predict_data = read_predict_split(
        args.data_dir / "predict",
        image_size=payload.get("image_size", args.image_size),
    )
    if model_type == "sklearn":
        scores = positive_scores(payload["model"], predict_data["x"])
    elif model_type == "cnn":
        predict_bytes, row_ids = read_predict_bytes(args.data_dir / "predict")
        model = build_cnn(payload.get("cnn_architecture"))
        model.load_state_dict(torch.load(payload["model_state_path"], map_location="cpu"))
        scores = cnn_scores(
            model,
            predict_bytes,
            image_size=payload.get("image_size", args.image_size),
            normalize=payload.get("cnn_normalize", False),
            high_pass=payload.get("cnn_high_pass", False),
        )
        predict_data = {"row_id": row_ids}
    elif model_type == "hybrid":
        classical_scores = positive_scores(payload["classical_model"], predict_data["x"])
        predict_bytes, row_ids = read_predict_bytes(args.data_dir / "predict")
        cnn_model = build_cnn(payload.get("cnn_architecture"))
        cnn_model.load_state_dict(
            torch.load(payload["cnn_model_state_path"], map_location="cpu")
        )
        cnn_model.eval()
        cnn_score_values = cnn_scores(
            cnn_model,
            predict_bytes,
            image_size=payload.get("cnn_image_size", args.image_size),
            normalize=payload.get("cnn_normalize", False),
            high_pass=payload.get("cnn_high_pass", False),
        )
        scores = (
            payload["weight_classical"] * classical_scores
            + payload["weight_cnn"] * cnn_score_values
        )
        predict_data = {"row_id": row_ids}
    else:
        raise ValueError(f"Unsupported Task 3 model type: {model_type}")

    labels = (scores >= payload["threshold"]).astype(int)

    output = pd.DataFrame(
        {
            "row_id": predict_data["row_id"],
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
