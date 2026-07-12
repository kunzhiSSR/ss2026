import argparse
import io
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps, UnidentifiedImageError


IMAGE_SIZE = 272


def parse_args():
    # Keep all paths configurable so the same script works locally and inside Docker.
    parser = argparse.ArgumentParser(description="Explore and clean the AMLS image data.")
    parser.add_argument("--timeout_seconds", type=int, default=600)
    parser.add_argument("--data_dir", type=Path, default=Path("data"))
    parser.add_argument("--artifacts_dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--image_size", type=int, default=IMAGE_SIZE)
    return parser.parse_args()


def binary_label(source_class):
    # source_class 0 is real; all other source classes are treated as AI-generated.
    return 0 if int(source_class) == 0 else 1


def decode_image(image_bytes):
    # Decode from parquet bytes and copy the image out of the BytesIO context.
    with Image.open(io.BytesIO(image_bytes)) as image:
        image.load()
        image_format = image.format or "unknown"
        original = image.copy()
        original.format = image_format
    return original


def image_stats(image, byte_size):
    # Record raw encoded-image properties before cleaning. These are useful both
    # for the report and for checking possible leakage/shortcut features.
    width, height = image.size
    return {
        "width": width,
        "height": height,
        "aspect_ratio": width / height if height else np.nan,
        "mode": image.mode,
        "format": image.format or "unknown",
        "byte_size": byte_size,
    }


def clean_image(image, image_size):
    # Apply deterministic preprocessing only: fix EXIF orientation, convert to
    # RGB, resize while preserving aspect ratio, then pad to a fixed square.
    image = ImageOps.exif_transpose(image)
    image = image.convert("RGB")
    image.thumbnail((image_size, image_size), Image.Resampling.LANCZOS)

    canvas = Image.new("RGB", (image_size, image_size), (0, 0, 0))
    left = (image_size - image.width) // 2
    top = (image_size - image.height) // 2
    canvas.paste(image, (left, top))
    return canvas


def fourier_spectrum_image(image):
    rgb = np.asarray(image, dtype=np.float32) / 255.0
    channels = []
    for channel in range(3):
        values = rgb[:, :, channel]
        centered = values - values.mean()
        spectrum = np.fft.fftshift(np.fft.fft2(centered))
        magnitude = np.log1p(np.abs(spectrum))
        lo = magnitude.min()
        hi = magnitude.max()
        if hi <= lo:
            normalized = np.zeros_like(magnitude, dtype=np.float32)
        else:
            normalized = np.clip((magnitude - lo) / (hi - lo), 0.0, 1.0)
        channels.append(normalized)
    array = np.stack(channels, axis=2)
    return Image.fromarray((array * 255).astype(np.uint8), mode="RGB")


def save_clean_image(image, output_path):
    # Save as PNG to avoid introducing additional JPEG compression artifacts.
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path, format="PNG")


def write_summary_tables(metadata, output_dir):
    # Write the tabular outputs required for Task 1.1 exploration.
    meta = pd.DataFrame(metadata)
    output_dir.mkdir(parents=True, exist_ok=True)
    meta.to_csv(output_dir / "image_metadata.csv", index=False)

    class_distribution = (
        meta.groupby(["source_class", "label"])
        .size()
        .reset_index(name="n_images")
        .sort_values(["label", "source_class"])
    )
    class_distribution.to_csv(output_dir / "class_distribution.csv", index=False)

    grouped_stats = (
        meta.groupby("label")[["width", "height", "aspect_ratio", "byte_size"]]
        .agg(["count", "mean", "std", "min", "median", "max"])
        .round(3)
    )
    grouped_stats.to_csv(output_dir / "descriptive_stats_by_label.csv")

    # Large repeated groups can indicate shortcut features, e.g. one source
    # class always using the same dimensions or encoding mode.
    shortcut_stats = (
        meta.groupby(["label", "source_class", "width", "height", "format", "mode"])
        .size()
        .reset_index(name="count")
        .sort_values("count", ascending=False)
    )
    shortcut_stats.to_csv(output_dir / "possible_shortcut_features.csv", index=False)

    return meta


def write_optional_plots(meta, output_dir):
    # Plots are helpful for the report but should not make cleaning fail if
    # matplotlib is unavailable in a minimal environment.
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        (output_dir / "plot_status.txt").write_text(
            f"matplotlib unavailable, skipped plots: {exc}\n", encoding="utf-8"
        )
        return

    label_names = {0: "real", 1: "ai_generated"}
    label_counts = meta["label"].value_counts().sort_index()

    plt.figure(figsize=(5, 3))
    plt.bar([label_names[i] for i in label_counts.index], label_counts.values)
    plt.title("Binary class distribution")
    plt.ylabel("images")
    plt.tight_layout()
    plt.savefig(output_dir / "class_distribution.png", dpi=160)
    plt.close()

    plt.figure(figsize=(6, 4))
    for label, group in meta.groupby("label"):
        plt.hist(group["byte_size"] / 1024, bins=40, alpha=0.55, label=label_names[label])
    plt.title("Encoded image size distribution")
    plt.xlabel("kilobytes")
    plt.ylabel("images")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "byte_size_distribution.png", dpi=160)
    plt.close()

    plt.figure(figsize=(5, 5))
    for label, group in meta.groupby("label"):
        plt.scatter(group["width"], group["height"], s=8, alpha=0.35, label=label_names[label])
    plt.title("Image dimensions")
    plt.xlabel("width")
    plt.ylabel("height")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "dimension_scatter.png", dpi=160)
    plt.close()


def clean_labeled_split(split, args, started):
    # Task 1.1 cleans the labeled training split and keeps a manifest that maps
    # each cleaned PNG back to its original parquet row and label.
    split_dir = args.data_dir / split
    clean_dir = args.artifacts_dir / "cleaned" / split
    manifest_path = clean_dir / "manifest.csv"
    parquet_files = sorted(split_dir.glob("*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No parquet files found under {split_dir}")

    metadata = []
    manifest_rows = []
    failures = []
    global_index = 0

    for parquet_path in parquet_files:
        # Leave a small time margin so the script exits cleanly before timeout.
        if time.monotonic() - started > args.timeout_seconds * 0.98:
            raise TimeoutError("Stopping before timeout; increase --timeout_seconds for full cleaning.")

        frame = pd.read_parquet(parquet_path, columns=["image", "source_class"])
        for row_index, row in frame.iterrows():
            source_class = int(row["source_class"])
            label = binary_label(source_class)
            image_bytes = row["image"]
            byte_size = len(image_bytes)

            try:
                # Metadata is computed on the original image; the cleaned image
                # is what downstream CPU-friendly models consume.
                image = decode_image(image_bytes)
                stats = image_stats(image, byte_size)
                cleaned = clean_image(image, args.image_size)
            except (UnidentifiedImageError, OSError, ValueError) as exc:
                failures.append(
                    {
                        "split": split,
                        "parquet_file": parquet_path.name,
                        "row_index": int(row_index),
                        "source_class": source_class,
                        "label": label,
                        "error": repr(exc),
                    }
                )
                continue

            # Use a stable numeric filename so rerunning the script is reproducible.
            relative_path = Path("images") / f"{global_index:08d}.png"
            output_path = clean_dir / relative_path
            save_clean_image(cleaned, output_path)

            record = {
                "clean_id": global_index,
                "split": split,
                "parquet_file": parquet_path.name,
                "row_index": int(row_index),
                "source_class": source_class,
                "label": label,
                **stats,
            }
            metadata.append(record)
            manifest_rows.append(
                {
                    "clean_id": global_index,
                    "image_path": str(relative_path),
                    "source_class": source_class,
                    "label": label,
                }
            )
            global_index += 1

    clean_dir.mkdir(parents=True, exist_ok=True)
    # The manifest is the canonical index for the cleaned training dataset.
    pd.DataFrame(manifest_rows).to_csv(manifest_path, index=False)
    return {
        "manifest_path": manifest_path,
        "metadata": metadata,
        "failures": failures,
        "n_input_parquet_files": len(parquet_files),
        "n_clean_images": len(manifest_rows),
    }


def main():
    args = parse_args()
    started = time.monotonic()
    np.random.seed(0)

    # Report files go under task01; cleaned images are stored separately under
    # artifacts/cleaned/train for later modeling tasks.
    report_dir = args.artifacts_dir / "task01"
    report_dir.mkdir(parents=True, exist_ok=True)

    result = clean_labeled_split("train", args, started)

    # Write exploration outputs and a compact JSON summary for reproducibility.
    pd.DataFrame(result["failures"]).to_csv(report_dir / "decode_failures.csv", index=False)
    meta = write_summary_tables(result["metadata"], report_dir)
    write_optional_plots(meta, report_dir)

    summary = {
        "n_input_parquet_files": result["n_input_parquet_files"],
        "n_clean_images": result["n_clean_images"],
        "n_decode_failures": len(result["failures"]),
        "image_size": args.image_size,
        "cleaned_representation": "rgb_resized_padded",
        "cleaned_manifest": str(result["manifest_path"]),
        "report_artifacts": str(report_dir),
        "elapsed_seconds": round(time.monotonic() - started, 3),
    }
    (report_dir / "cleaning_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
