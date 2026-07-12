import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from scipy.fftpack import dct


IMAGE_SIZE = 272
FEATURE_VERSION = "texture_frequency_features_v10_272_frequency_forensics"


def ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)


def binary_label(source_class):
    return 0 if int(source_class) == 0 else 1


def preprocess_open_image(image, image_size=IMAGE_SIZE):
    image = ImageOps.exif_transpose(image)
    image = image.convert("RGB")
    image.thumbnail((image_size, image_size), Image.Resampling.LANCZOS)

    canvas = Image.new("RGB", (image_size, image_size), (0, 0, 0))
    left = (image_size - image.width) // 2
    top = (image_size - image.height) // 2
    canvas.paste(image, (left, top))
    return canvas


def preprocess_image(image_bytes, image_size=IMAGE_SIZE):
    with Image.open(io.BytesIO(image_bytes)) as image:
        image.load()
        return preprocess_open_image(image, image_size=image_size)


def normalized_hist(values, bins, value_range=(0.0, 1.0)):
    hist, _ = np.histogram(values, bins=bins, range=value_range)
    hist = hist.astype(np.float32)
    total = hist.sum()
    return hist / total if total else hist


def extract_features_from_image(image):
    rgb = np.asarray(image, dtype=np.float32) / 255.0
    gray = (
        0.299 * rgb[:, :, 0]
        + 0.587 * rgb[:, :, 1]
        + 0.114 * rgb[:, :, 2]
    ).astype(np.float32)

    features = []

    features.extend(rgb.mean(axis=(0, 1)))
    features.extend(rgb.std(axis=(0, 1)))
    features.extend(rgb.reshape(-1, 3).min(axis=0))
    features.extend(rgb.reshape(-1, 3).max(axis=0))
    features.extend(np.quantile(rgb.reshape(-1, 3), [0.1, 0.25, 0.5, 0.75, 0.9], axis=0).ravel())

    for channel in range(3):
        features.extend(normalized_hist(rgb[:, :, channel], bins=24))
    features.extend(normalized_hist(gray, bins=32))

    dx = np.abs(np.diff(gray, axis=1))
    dy = np.abs(np.diff(gray, axis=0))
    edge = np.zeros_like(gray)
    edge[:, 1:] += dx
    edge[1:, :] += dy
    edge = np.clip(edge, 0.0, 1.0)
    features.extend([edge.mean(), edge.std(), np.quantile(edge, 0.5), np.quantile(edge, 0.9)])
    features.extend(normalized_hist(edge, bins=24))

    block = gray.reshape(8, gray.shape[0] // 8, 8, gray.shape[1] // 8)
    block = block.transpose(0, 2, 1, 3).reshape(64, gray.shape[0] // 8, gray.shape[1] // 8)
    features.extend(block.mean(axis=(1, 2)))
    features.extend(block.std(axis=(1, 2)))

    edge_block = edge.reshape(8, edge.shape[0] // 8, 8, edge.shape[1] // 8)
    edge_block = edge_block.transpose(0, 2, 1, 3).reshape(64, edge.shape[0] // 8, edge.shape[1] // 8)
    features.extend(edge_block.mean(axis=(1, 2)))

    lbp = local_binary_pattern(gray)
    features.extend(normalized_hist(lbp, bins=32, value_range=(0, 256)))

    features.extend(radial_fft_features(gray, bins=24))
    features.extend(dct_features(gray))
    features.extend(frequency_forensics_features(gray, rgb))

    small = image.convert("L").resize((16, 16), Image.Resampling.BILINEAR)
    features.extend((np.asarray(small, dtype=np.float32) / 255.0).ravel())

    return np.asarray(features, dtype=np.float32)


def local_binary_pattern(gray):
    center = gray[1:-1, 1:-1]
    code = np.zeros_like(center, dtype=np.uint8)
    neighbors = [
        gray[:-2, :-2],
        gray[:-2, 1:-1],
        gray[:-2, 2:],
        gray[1:-1, 2:],
        gray[2:, 2:],
        gray[2:, 1:-1],
        gray[2:, :-2],
        gray[1:-1, :-2],
    ]
    for bit, neighbor in enumerate(neighbors):
        code |= ((neighbor >= center).astype(np.uint8) << bit)
    return code


def radial_fft_features(gray, bins=24):
    spectrum = np.abs(np.fft.fftshift(np.fft.fft2(gray - gray.mean())))
    spectrum = np.log1p(spectrum)
    h, w = gray.shape
    yy, xx = np.indices((h, w))
    radius = np.sqrt((yy - h / 2) ** 2 + (xx - w / 2) ** 2)
    max_radius = radius.max()

    features = []
    for lo, hi in zip(np.linspace(0, max_radius, bins, endpoint=False), np.linspace(max_radius / bins, max_radius, bins)):
        mask = (radius >= lo) & (radius < hi)
        values = spectrum[mask]
        features.append(values.mean() if values.size else 0.0)
    features = np.asarray(features, dtype=np.float32)
    total = features.sum()
    return features / total if total else features


def dct_features(gray):
    coeff = dct(dct(gray, axis=0, norm="ortho"), axis=1, norm="ortho")
    low = np.abs(coeff[:16, :16]).ravel()
    high = np.abs(coeff[16:, 16:]).ravel()
    bands = [
        np.abs(coeff[:8, 8:32]).ravel(),
        np.abs(coeff[8:32, :8]).ravel(),
        np.abs(coeff[8:32, 8:32]).ravel(),
        high,
    ]
    features = []
    features.extend(np.log1p(low[1:65]))
    for band in bands:
        features.extend(
            [
                np.log1p(band.mean()),
                np.log1p(band.std()),
                np.log1p(np.quantile(band, 0.5)),
                np.log1p(np.quantile(band, 0.9)),
            ]
        )
    return np.asarray(features, dtype=np.float32)


def distribution_summary(values):
    values = np.asarray(values, dtype=np.float64).ravel()
    if values.size == 0:
        return np.zeros(5, dtype=np.float32)
    return np.asarray(
        [values.mean(), values.std(), *np.quantile(values, [0.25, 0.5, 0.9])],
        dtype=np.float32,
    )


def normalized_entropy(values):
    values = np.asarray(values, dtype=np.float64).ravel()
    total = values.sum()
    if total <= 0 or values.size <= 1:
        return 0.0
    probabilities = values / total
    probabilities = probabilities[probabilities > 0]
    return float(-(probabilities * np.log(probabilities)).sum() / np.log(values.size))


def residual_and_grid_features(gray):
    center = gray[1:-1, 1:-1]
    laplacian = np.abs(
        4.0 * center
        - gray[:-2, 1:-1]
        - gray[2:, 1:-1]
        - gray[1:-1, :-2]
        - gray[1:-1, 2:]
    )
    residual = distribution_summary(laplacian)
    residual_hist = normalized_hist(
        np.clip(laplacian, 0.0, 0.5), bins=12, value_range=(0.0, 0.5)
    )

    vertical = np.abs(np.diff(gray, axis=1)).mean(axis=0)
    horizontal = np.abs(np.diff(gray, axis=0)).mean(axis=1)
    grid_features = []
    for profile in (vertical, horizontal):
        for period in (4, 8, 16):
            boundary = np.arange(period - 1, profile.size, period)
            mask = np.ones(profile.size, dtype=bool)
            mask[boundary] = False
            boundary_mean = float(profile[boundary].mean()) if boundary.size else 0.0
            background_mean = float(profile[mask].mean()) if mask.any() else 0.0
            grid_features.extend(
                [boundary_mean, background_mean, boundary_mean / (background_mean + 1e-6)]
            )
    return np.concatenate(
        [residual, residual_hist, np.asarray(grid_features, dtype=np.float32)]
    )


def block_spectrum_features(gray):
    # Local spectra retain upsampling patterns that can cancel in a global FFT.
    sampled = np.asarray(
        Image.fromarray(np.uint8(np.clip(gray * 255.0, 0, 255))).resize(
            (128, 128), Image.Resampling.BILINEAR
        ),
        dtype=np.float32,
    ) / 255.0
    window = np.outer(np.hanning(32), np.hanning(32)).astype(np.float32)
    rows = []
    for row in range(4):
        for column in range(4):
            patch = sampled[row * 32:(row + 1) * 32, column * 32:(column + 1) * 32]
            power = np.abs(np.fft.rfft2((patch - patch.mean()) * window)) ** 2
            yy, xx = np.indices(power.shape)
            radius = np.sqrt((yy / 31.0) ** 2 + (xx / 16.0) ** 2)
            total = float(power.sum()) + 1e-12
            rows.append(
                [
                    float(power[radius < 0.25].sum() / total),
                    float(power[(radius >= 0.25) & (radius < 0.60)].sum() / total),
                    float(power[radius >= 0.60].sum() / total),
                    normalized_entropy(power),
                ]
            )
    rows = np.asarray(rows, dtype=np.float32)
    return np.concatenate(
        [distribution_summary(rows[:, index]) for index in range(rows.shape[1])]
    )


def frequency_forensics_features(gray, rgb):
    centered = gray - gray.mean()
    spectrum = np.abs(np.fft.fftshift(np.fft.fft2(centered)))
    power = spectrum ** 2
    log_spectrum = np.log1p(spectrum)
    h, w = gray.shape
    yy, xx = np.indices((h, w))
    dy = yy - h / 2
    dx = xx - w / 2
    radius = np.sqrt((dy / (h / 2)) ** 2 + (dx / (w / 2)) ** 2)
    angle = np.mod(np.arctan2(dy, dx), np.pi)

    features = []
    total_power = float(power.sum()) + 1e-12
    for lo, hi in ((0.0, 0.10), (0.10, 0.25), (0.25, 0.50), (0.50, 0.75), (0.75, 1.50)):
        features.append(float(power[(radius >= lo) & (radius < hi)].sum() / total_power))

    high_mask = (radius >= 0.35) & (radius <= 1.25)
    high_log = log_spectrum[high_mask]
    features.extend(distribution_summary(high_log))
    median = float(np.median(high_log)) + 1e-6
    features.extend(
        [
            float(np.quantile(high_log, 0.99) / median),
            float(np.quantile(high_log, 0.999) / median),
            normalized_entropy(power[high_mask]),
        ]
    )

    directional = []
    for lo in np.linspace(0.0, np.pi, 8, endpoint=False):
        mask = high_mask & (angle >= lo) & (angle < lo + np.pi / 8)
        directional.append(float(power[mask].sum() / total_power))
    directional = np.asarray(directional, dtype=np.float32)
    features.extend(directional)
    features.extend(
        [float(directional.std()), float(directional.max() / (directional.mean() + 1e-9))]
    )

    reduced = np.asarray(
        Image.fromarray(np.uint8(np.clip(rgb * 255.0, 0, 255))).resize(
            (96, 96), Image.Resampling.BILINEAR
        ),
        dtype=np.float32,
    ) / 255.0
    channel_spectra = []
    for channel in range(3):
        plane = reduced[:, :, channel] - reduced[:, :, channel].mean()
        channel_spectra.append(np.log1p(np.abs(np.fft.rfft2(plane))).ravel())
    for first, second in ((0, 1), (0, 2), (1, 2)):
        correlation = np.corrcoef(channel_spectra[first], channel_spectra[second])[0, 1]
        features.append(float(np.nan_to_num(correlation)))
        features.extend(distribution_summary(np.abs(channel_spectra[first] - channel_spectra[second])))

    return np.concatenate(
        [
            np.asarray(features, dtype=np.float32),
            residual_and_grid_features(gray),
            block_spectrum_features(gray),
        ]
    )


def metadata_features(width, height, byte_size):
    aspect_ratio = width / height if height else 0.0
    return np.asarray(
        [
            width / 1024.0,
            height / 1024.0,
            aspect_ratio,
            float(width == height),
            np.log1p(byte_size) / 12.0,
        ],
        dtype=np.float32,
    )


def extract_features_from_bytes(image_bytes, image_size=IMAGE_SIZE, include_metadata=False):
    with Image.open(io.BytesIO(image_bytes)) as image:
        image.load()
        width, height = image.size
        cleaned = preprocess_open_image(image, image_size=image_size)

    pixel_features = extract_features_from_image(cleaned)
    if not include_metadata:
        return pixel_features
    return np.concatenate(
        [pixel_features, metadata_features(width, height, len(image_bytes))]
    ).astype(np.float32)


def extract_features_from_file(image_path):
    with Image.open(image_path) as image:
        image.load()
        image = image.convert("RGB")
        return extract_features_from_image(image)


def read_cleaned_labeled_split(cleaned_split_dir):
    cleaned_split_dir = Path(cleaned_split_dir)
    manifest_path = cleaned_split_dir / "manifest.csv"
    manifest = pd.read_csv(manifest_path)

    xs = []
    ys = []
    source_classes = []
    row_sources = []

    for _, row in manifest.iterrows():
        image_path = cleaned_split_dir / row["image_path"]
        xs.append(extract_features_from_file(image_path))
        ys.append(int(row["label"]))
        source_classes.append(int(row["source_class"]))
        row_sources.append(str(image_path))

    return {
        "x": np.vstack(xs).astype(np.float32),
        "y": np.asarray(ys, dtype=np.int8),
        "source_class": np.asarray(source_classes, dtype=np.int8),
        "row_source": np.asarray(row_sources),
    }


def read_labeled_split(split_dir, image_size=IMAGE_SIZE):
    split_dir = Path(split_dir)
    xs = []
    ys = []
    source_classes = []
    row_sources = []

    for parquet_path in sorted(split_dir.glob("*.parquet")):
        frame = pd.read_parquet(parquet_path, columns=["image", "source_class"])
        for row_index, row in frame.iterrows():
            source_class = int(row["source_class"])
            xs.append(extract_features_from_bytes(row["image"], image_size=image_size))
            ys.append(binary_label(source_class))
            source_classes.append(source_class)
            row_sources.append(f"{parquet_path.name}:{int(row_index)}")

    return {
        "x": np.vstack(xs).astype(np.float32),
        "y": np.asarray(ys, dtype=np.int8),
        "source_class": np.asarray(source_classes, dtype=np.int8),
        "row_source": np.asarray(row_sources),
    }


def read_predict_split(split_dir, image_size=IMAGE_SIZE):
    split_dir = Path(split_dir)
    xs = []
    row_ids = []

    for parquet_path in sorted(split_dir.glob("*.parquet")):
        frame = pd.read_parquet(parquet_path, columns=["row_id", "image"])
        for _, row in frame.iterrows():
            xs.append(extract_features_from_bytes(row["image"], image_size=image_size))
            row_ids.append(int(row["row_id"]))

    return {
        "x": np.vstack(xs).astype(np.float32),
        "row_id": np.asarray(row_ids, dtype=np.int32),
    }


def save_npz(path, **arrays):
    ensure_dir(Path(path).parent)
    np.savez_compressed(path, **arrays)


def write_json(path, payload):
    ensure_dir(Path(path).parent)
    Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def find_threshold_for_max_fpr(scores, labels, max_fpr=0.20):
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels)
    real_scores = np.sort(scores[labels == 0])
    if len(real_scores) == 0:
        return 0.5

    thresholds = np.unique(np.r_[0.0, scores, 1.0 + 1e-12])
    best_threshold = thresholds[-1]
    for threshold in thresholds:
        fpr = np.mean(real_scores >= threshold)
        if fpr <= max_fpr:
            best_threshold = float(threshold)
            break
    return best_threshold


def binary_metrics(scores, labels, threshold):
    scores = np.asarray(scores)
    labels = np.asarray(labels)
    pred = (scores >= threshold).astype(np.int8)
    real = labels == 0
    ai = labels == 1
    return {
        "threshold": float(threshold),
        "accuracy": float(np.mean(pred == labels)),
        "fpr_real": float(np.mean(pred[real] == 1)) if real.any() else None,
        "recall_ai": float(np.mean(pred[ai] == 1)) if ai.any() else None,
        "precision_ai": float(np.mean(labels[pred == 1] == 1)) if (pred == 1).any() else None,
        "n": int(len(labels)),
        "n_real": int(real.sum()),
        "n_ai": int(ai.sum()),
    }
