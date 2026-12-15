"""src/cameragenie/slices.py

Tag each image with the conditions we want to slice errors by:
- is_ir_gray: the image is grayscale (infrared flash). Detected from pixels: mean
  absolute difference between R, G and B channels below a threshold. On a
  2.2k-image sample the values were bimodal (under 1 for grayscale, over 3 for
  colour), so the default threshold of 2 is not sensitive.
- is_night_ts: timestamp hour before 06:00 or from 19:00 (a rough cross-check;
  camera clocks are sometimes wrong).
- is_empty: ground-truth label "empty".
- is_small: largest bounding box covers under 2% of the frame.
- is_edge: largest box touches the image border (likely cut off / occluded).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True

IR_THRESHOLD = 2.0
SMALL_FRAC = 0.02
EDGE_PX = 2


def channel_difference(path: str | Path, thumb: int = 128) -> float:
    img = Image.open(path).convert("RGB")
    img.thumbnail((thumb, thumb))
    a = np.asarray(img).astype(np.int16)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    return float((np.abs(r - g).mean() + np.abs(g - b).mean() + np.abs(r - b).mean()) / 3)


def add_pixel_tags(df: pd.DataFrame, image_dir: str | Path, threshold: float = IR_THRESHOLD) -> pd.DataFrame:
    image_dir = Path(image_dir)
    df = df.copy()
    df["channel_diff"] = [channel_difference(image_dir / f) for f in df["file_name"]]
    df["is_ir_gray"] = df["channel_diff"] < threshold
    return df


def add_metadata_tags(df: pd.DataFrame) -> pd.DataFrame:
    """Tags that need only splits.csv (no pixels)."""
    df = df.copy()
    hour = pd.to_datetime(df["datetime"], errors="coerce").dt.hour
    df["is_night_ts"] = (hour < 6) | (hour >= 19)
    df["is_empty"] = df["category"].eq("empty")
    area = df["bbox_w"] * df["bbox_h"]
    df["box_frac"] = area / (df["width"] * df["height"])
    df["is_small"] = df["box_frac"] < SMALL_FRAC
    df["is_edge"] = ((df["bbox_x"] <= EDGE_PX) | (df["bbox_y"] <= EDGE_PX)
                  | (df["bbox_x"] + df["bbox_w"] >= df["width"] - EDGE_PX)
                  | (df["bbox_y"] + df["bbox_h"] >= df["height"] - EDGE_PX))
    has_box = df["bbox_w"].notna()
    df.loc[~has_box, ["is_small", "is_edge"]] = False
    df["has_box"] = has_box
    return df
