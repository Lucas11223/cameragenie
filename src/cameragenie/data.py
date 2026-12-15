"""src/cameragenie/data.py

Dataset class, transforms and DataLoaders for CCT20.

Concepts:
- A Dataset only has to answer two questions: how many items (__len__) and
  "give me item i" (__getitem__). Here item i = (image tensor, class index),
  read lazily from disk so 57k images never sit in memory at once.
- Training transforms add random augmentation (crop, flip, colour jitter)
  so the model sees a slightly different image each epoch; eval transforms
  are deterministic so metrics are repeatable.
- WeightedRandomSampler (optional) draws rare classes more often to fight
  class imbalance (Phase 3 ablation).

Images are 1024px wide. Decoding that on Colab's 2 CPU cores is the
bottleneck, so `resize_images` makes a one-off 320px copy (about 4x faster
loading, still above the 224px the model sees).
"""
from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageFile
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms

ImageFile.LOAD_TRUNCATED_IMAGES = True  # a few camera-trap JPEGs are truncated

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def load_splits(csv_path: str | Path, drop_classes: tuple[str, ...] = ()) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    if drop_classes:
        df = df[~df["category"].isin(drop_classes)].reset_index(drop=True)
    return df


def class_index(df: pd.DataFrame) -> dict[str, int]:
    """Alphabetical class -> index map, built from the training split only."""
    names = sorted(df.loc[df["split"] == "train", "category"].dropna().unique())
    return {n: i for i, n in enumerate(names)}


def build_transforms(img_size: int = 224, train: bool = False,
                     aug: dict[str, Any] | None = None) -> transforms.Compose:
    aug = aug or {}
    if train:
        t: list = []
        if aug.get("random_resized_crop", True):
            t.append(transforms.RandomResizedCrop(img_size, scale=(aug.get("crop_scale_min", 0.5), 1.0)))
        else:
            t.append(transforms.Resize((img_size, img_size)))
        if aug.get("hflip", True):
            t.append(transforms.RandomHorizontalFlip())
        cj = aug.get("color_jitter", 0.2)
        if cj:
            t.append(transforms.ColorJitter(cj, cj, cj))
        g = aug.get("random_grayscale", 0.0)
        if g:
            t.append(transforms.RandomGrayscale(p=g))  # mimics IR night shots
    else:
        t = [transforms.Resize(int(img_size * 256 / 224)), transforms.CenterCrop(img_size)]
    t += [transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    return transforms.Compose(t)


class CCTDataset(Dataset):
    """Rows of splits.csv -> (image, label). Rows whose class is unknown get label -1."""

    def __init__(self, df: pd.DataFrame, image_dir: str | Path, class_to_idx: dict[str, int],
                 transform=None):
        self.df = df.reset_index(drop=True)
        self.image_dir = Path(image_dir)
        self.class_to_idx = class_to_idx
        self.transform = transform
        self.labels = np.array([class_to_idx.get(c, -1) for c in self.df["category"]], dtype=np.int64)
        self.files = self.df["file_name"].tolist()

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, i: int):
        img = Image.open(self.image_dir / self.files[i]).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, int(self.labels[i])


def balanced_sampler(labels: np.ndarray) -> WeightedRandomSampler:
    """Each class gets equal total probability per epoch."""
    counts = np.bincount(labels, minlength=labels.max() + 1).astype(float)
    w = 1.0 / counts[labels]
    return WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), num_samples=len(labels),
                                 replacement=True)


def class_weights(labels: np.ndarray, num_classes: int) -> torch.Tensor:
    """Inverse-frequency weights for the loss, normalised to mean 1."""
    counts = np.bincount(labels, minlength=num_classes).astype(float)
    w = 1.0 / np.maximum(counts, 1)
    return torch.tensor(w / w.mean(), dtype=torch.float32)


def make_loader(df: pd.DataFrame, split: str, image_dir: str | Path, class_to_idx: dict[str, int],
                img_size: int = 224, batch_size: int = 64, num_workers: int = 2,
                train: bool = False, aug: dict | None = None, sampler: str | None = None) -> DataLoader:
    ds = CCTDataset(df[df["split"] == split], image_dir, class_to_idx,
                    build_transforms(img_size, train=train, aug=aug))
    smp = balanced_sampler(ds.labels) if (train and sampler == "balanced") else None
    return DataLoader(ds, batch_size=batch_size, shuffle=train and smp is None, sampler=smp,
                      num_workers=num_workers, pin_memory=torch.cuda.is_available(),
                      drop_last=train, persistent_workers=num_workers > 0)


# ---------- one-off resize for fast loading ----------

def _resize_one(args):
    src, dst, short_side = args
    if os.path.exists(dst):
        return 0
    try:
        img = Image.open(src)
        img.draft("RGB", (short_side, short_side))  # fast JPEG decode at reduced scale
        img = img.convert("RGB")
        w, h = img.size
        s = short_side / min(w, h)
        if s < 1:
            img = img.resize((round(w * s), round(h * s)), Image.BILINEAR)
        img.save(dst, quality=90)
        return 0
    except Exception:
        return 1


def resize_images(src_dir: str | Path, dst_dir: str | Path, short_side: int = 320,
                  workers: int | None = None) -> int:
    """Resize every jpg so its short side is `short_side`. Returns number of failures."""
    src_dir, dst_dir = Path(src_dir), Path(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(str(p), str(dst_dir / p.name), short_side) for p in src_dir.glob("*.jpg")]
    with ProcessPoolExecutor(max_workers=workers or os.cpu_count()) as ex:
        return sum(ex.map(_resize_one, jobs, chunksize=64))


def main(argv: list[str] | None = None) -> None:
    import argparse
    p = argparse.ArgumentParser(description="Resize CCT20 images for fast loading")
    p.add_argument("--src", required=True)
    p.add_argument("--dst", required=True)
    p.add_argument("--short-side", type=int, default=320)
    a = p.parse_args(argv)
    n_bad = resize_images(a.src, a.dst, a.short_side)
    print(f"Done. {n_bad} images failed to resize.")


if __name__ == "__main__":
    main()
