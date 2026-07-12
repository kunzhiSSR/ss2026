import io
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from ml_utils import binary_label


CNN_IMAGE_SIZE = 272
CNN_INPUT_REPRESENTATION = "rgb_resized_padded"


class ReferenceCNN(nn.Module):
    def __init__(self, k=16, num_classes=2):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, k, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(k, 2 * k, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(2 * k, 4 * k, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(4 * k, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


class HighPassCNN(nn.Module):
    def __init__(self, k=24, dropout=0.35, num_classes=2):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(6, k, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(k),
            nn.ReLU(inplace=True),
            nn.Conv2d(k, k, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(k),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),

            nn.Conv2d(k, 2 * k, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(2 * k),
            nn.ReLU(inplace=True),
            nn.Conv2d(2 * k, 2 * k, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(2 * k),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),

            nn.Conv2d(2 * k, 4 * k, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(4 * k),
            nn.ReLU(inplace=True),
            nn.Conv2d(4 * k, 4 * k, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(4 * k),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),

            nn.Conv2d(4 * k, 6 * k, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(6 * k),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(6 * k, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


StrongCNN = HighPassCNN


def configure_torch(seed=0):
    torch.manual_seed(seed)
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    torch.set_num_interop_threads(1)


def image_bytes_to_tensor(image_bytes, image_size=CNN_IMAGE_SIZE):
    with Image.open(io.BytesIO(image_bytes)) as image:
        image.load()
        image = ImageOps.exif_transpose(image)
        image = image.convert("RGB")
        image.thumbnail((image_size, image_size), Image.Resampling.LANCZOS)

        canvas = Image.new("RGB", (image_size, image_size), (0, 0, 0))
        left = (image_size - image.width) // 2
        top = (image_size - image.height) // 2
        canvas.paste(image, (left, top))

    array = np.asarray(canvas, dtype=np.float32) / 255.0
    array = np.transpose(array, (2, 0, 1))
    return torch.from_numpy(array)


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


def image_file_to_tensor(image_path):
    with Image.open(image_path) as image:
        image.load()
        image = image.convert("RGB")
        array = np.asarray(image, dtype=np.float32) / 255.0
    array = np.transpose(array, (2, 0, 1))
    return torch.from_numpy(array)


def add_high_pass_channels(x):
    # The residual channels expose local high-frequency artifacts that are often
    # more informative for AI-image detection than RGB content alone.
    blurred = F.avg_pool2d(x.unsqueeze(0), kernel_size=5, stride=1, padding=2).squeeze(0)
    high_pass = torch.clamp(x - blurred + 0.5, 0.0, 1.0)
    return torch.cat([x, high_pass], dim=0)


def prepare_cnn_tensor(x, normalize=False, high_pass=False):
    if high_pass:
        x = add_high_pass_channels(x)
    if normalize:
        x = (x - 0.5) / 0.5
    return x


class BytesImageDataset(Dataset):
    def __init__(
        self,
        image_bytes,
        labels=None,
        image_size=CNN_IMAGE_SIZE,
        normalize=False,
        high_pass=False,
    ):
        self.image_bytes = image_bytes
        self.labels = labels
        self.image_size = image_size
        self.normalize = normalize
        self.high_pass = high_pass

    def __len__(self):
        return len(self.image_bytes)

    def __getitem__(self, index):
        x = image_bytes_to_tensor(self.image_bytes[index], self.image_size)
        x = prepare_cnn_tensor(x, normalize=self.normalize, high_pass=self.high_pass)
        if self.labels is None:
            return x
        return x, int(self.labels[index])


class PathImageDataset(Dataset):
    def __init__(self, image_paths, labels=None):
        self.image_paths = image_paths
        self.labels = labels

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):
        x = image_file_to_tensor(self.image_paths[index])
        if self.labels is None:
            return x
        return x, int(self.labels[index])


def read_cleaned_paths(cleaned_split_dir):
    cleaned_split_dir = Path(cleaned_split_dir)
    manifest = pd.read_csv(cleaned_split_dir / "manifest.csv")
    image_paths = [cleaned_split_dir / path for path in manifest["image_path"]]
    labels = manifest["label"].to_numpy(dtype=np.int64)
    return image_paths, labels


def read_labeled_bytes(split_dir):
    image_bytes = []
    labels = []
    for parquet_path in sorted(Path(split_dir).glob("*.parquet")):
        frame = pd.read_parquet(parquet_path, columns=["image", "source_class"])
        for _, row in frame.iterrows():
            image_bytes.append(row["image"])
            labels.append(binary_label(row["source_class"]))
    return image_bytes, np.asarray(labels, dtype=np.int64)


def read_predict_bytes(split_dir):
    image_bytes = []
    row_ids = []
    for parquet_path in sorted(Path(split_dir).glob("*.parquet")):
        frame = pd.read_parquet(parquet_path, columns=["row_id", "image"])
        for _, row in frame.iterrows():
            image_bytes.append(row["image"])
            row_ids.append(int(row["row_id"]))
    return image_bytes, np.asarray(row_ids, dtype=np.int32)


def balanced_subset(image_bytes, labels, seed=0):
    rng = np.random.default_rng(seed)
    real_idx = np.flatnonzero(labels == 0)
    ai_idx = np.flatnonzero(labels == 1)
    n = min(len(real_idx), len(ai_idx))
    selected = np.r_[real_idx, rng.choice(ai_idx, size=n, replace=False)]
    rng.shuffle(selected)
    return [image_bytes[i] for i in selected], labels[selected]


def balanced_sampler(labels, seed=0):
    labels = np.asarray(labels)
    class_counts = np.bincount(labels, minlength=2)
    weights = np.zeros_like(labels, dtype=np.float64)
    for label, count in enumerate(class_counts):
        if count:
            weights[labels == label] = 1.0 / count
    generator = torch.Generator()
    generator.manual_seed(seed)
    return WeightedRandomSampler(
        weights=torch.as_tensor(weights, dtype=torch.double),
        num_samples=len(labels),
        replacement=True,
        generator=generator,
    )


def cnn_scores_paths(model, image_paths, batch_size=128):
    model.eval()
    loader = DataLoader(
        PathImageDataset(image_paths),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )
    scores = []
    with torch.no_grad():
        for x in loader:
            logits = model(x)
            probs = torch.softmax(logits, dim=1)
            if probs.shape[1] == 2:
                probs = probs[:, 1]
            else:
                probs = 1.0 - probs[:, 0]
            scores.append(probs.cpu().numpy())
    return np.concatenate(scores)


def cnn_scores(
    model,
    image_bytes,
    image_size=CNN_IMAGE_SIZE,
    batch_size=128,
    normalize=False,
    high_pass=False,
):
    model.eval()
    loader = DataLoader(
        BytesImageDataset(
            image_bytes,
            image_size=image_size,
            normalize=normalize,
            high_pass=high_pass,
        ),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )
    scores = []
    with torch.no_grad():
        for x in loader:
            logits = model(x)
            probs = torch.softmax(logits, dim=1)[:, 1]
            scores.append(probs.cpu().numpy())
    return np.concatenate(scores)
