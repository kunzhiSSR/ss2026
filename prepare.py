import argparse
import time
from pathlib import Path

import pandas as pd
from PIL import Image

from ml_utils import (
    FEATURE_VERSION,
    IMAGE_SIZE,
    read_cleaned_labeled_split,
    read_labeled_split,
    save_npz,
    write_json,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Prepare fixed image features for Task 1.2.")
    parser.add_argument("--timeout_seconds", type=int, default=600)
    parser.add_argument("--data_dir", type=Path, default=Path("data"))
    parser.add_argument("--artifacts_dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--image_size", type=int, default=IMAGE_SIZE)
    return parser.parse_args()


def check_cleaned_size(cleaned_split_dir, image_size):
    manifest = pd.read_csv(cleaned_split_dir / "manifest.csv")
    if manifest.empty:
        raise ValueError(f"Empty cleaned manifest: {cleaned_split_dir / 'manifest.csv'}")
    first_image = cleaned_split_dir / manifest.iloc[0]["image_path"]
    with Image.open(first_image) as image:
        if image.size != (image_size, image_size):
            raise ValueError(
                f"Cleaned train cache has image size {image.size}, expected "
                f"{(image_size, image_size)}. Rerun clean.py."
            )


def main():
    args = parse_args()
    started = time.monotonic()
    prepared_dir = args.artifacts_dir / "prepared"
    prepared_dir.mkdir(parents=True, exist_ok=True)

    splits = ["train", "calibration", "validation", "validation_augmented"]
    summary = {
        "feature_version": FEATURE_VERSION,
        "image_size": args.image_size,
        "splits": {},
    }

    for split in splits:
        if time.monotonic() - started > args.timeout_seconds * 0.98:
            raise TimeoutError("Stopping before timeout; increase --timeout_seconds for full preparation.")

        output_path = prepared_dir / f"{split}_features.npz"
        if split == "train":
            split_dir = args.artifacts_dir / "cleaned" / "train"
            if not (split_dir / "manifest.csv").exists():
                raise FileNotFoundError(
                    "Missing cleaned train manifest. Run clean.py before prepare.py."
                )
            check_cleaned_size(split_dir, args.image_size)
            manifest = pd.read_csv(split_dir / "manifest.csv")
            data = {
                "y": manifest["label"].to_numpy(dtype="int8"),
                "source_class": manifest["source_class"].to_numpy(dtype="int8"),
            }
            source = {"cleaned_manifest": str(split_dir / "manifest.csv")}
        else:
            split_dir = args.data_dir / split
            data = read_labeled_split(split_dir, image_size=args.image_size)
            source = {"source_split": str(split_dir), "preprocessing": "deterministic_on_read"}
        save_npz(output_path, **data)
        summary["splits"][split] = {
            "path": str(output_path),
            **source,
            "n_samples": int(data["y"].shape[0]),
            "n_features": int(data["x"].shape[1]) if "x" in data else 0,
            "n_real": int((data["y"] == 0).sum()),
            "n_ai": int((data["y"] == 1).sum()),
        }

    summary["elapsed_seconds"] = round(time.monotonic() - started, 3)
    write_json(prepared_dir / "prepare_summary.json", summary)
    print(summary)


if __name__ == "__main__":
    main()
