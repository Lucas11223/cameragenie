"""tests/test_data_eval.py: Dataset, sampler, metrics and slice tags on tiny synthetic data."""
import numpy as np
import pandas as pd
import torch
from PIL import Image

from cameragenie.data import CCTDataset, balanced_sampler, build_transforms, class_index
from cameragenie.evaluate import summary_metrics
from cameragenie.slices import add_metadata_tags, channel_difference


def _df():
    return pd.DataFrame({
        "file_name": ["a.jpg", "b.jpg", "c.jpg"], "split": ["train", "train", "val"],
        "category": ["opossum", "bobcat", "empty"], "datetime": ["2012-01-01 02:00:00"] * 3,
        "width": [100] * 3, "height": [100] * 3,
        "bbox_x": [0, 40, np.nan], "bbox_y": [10, 40, np.nan], "bbox_w": [50, 10, np.nan],
        "bbox_h": [50, 10, np.nan]})


def test_dataset_and_unknown_class(tmp_path):
    for f in ("a.jpg", "b.jpg", "c.jpg"):
        Image.new("RGB", (120, 90), (120, 60, 30)).save(tmp_path / f)
    df = _df()
    c2i = class_index(df)
    assert c2i == {"bobcat": 0, "opossum": 1}  # built from train only, alphabetical
    ds = CCTDataset(df, tmp_path, c2i, build_transforms(64, train=True, aug={"random_grayscale": 0.5}))
    x, y = ds[0]
    assert x.shape == (3, 64, 64) and y == 1
    assert ds[2][1] == -1  # 'empty' is not a training class


def test_balanced_sampler_weights():
    labels = np.array([0] * 90 + [1] * 10)
    w = balanced_sampler(labels).weights
    assert torch.isclose(w[labels == 0].sum(), w[labels == 1].sum())


def test_macro_f1_uses_present_classes_only():
    m = summary_metrics(np.array([0, 0, 1, 1]), np.array([0, 0, 1, 2]))
    assert m["top1"] == 0.75
    assert 0 < m["macro_f1"] <= 1


def test_metadata_tags():
    t = add_metadata_tags(_df()).set_index("file_name")
    assert t.loc["a.jpg", "is_edge"] and not t.loc["a.jpg", "is_small"]
    assert t.loc["b.jpg", "is_small"]  # 100 px^2 / 10,000 = 1% of frame
    assert t.loc["c.jpg", "is_empty"] and t.loc["c.jpg", "is_night_ts"]


def test_ir_detection(tmp_path):
    Image.new("RGB", (50, 50), (90, 90, 90)).save(tmp_path / "gray.jpg")
    Image.new("RGB", (50, 50), (150, 90, 40)).save(tmp_path / "color.jpg")
    assert channel_difference(tmp_path / "gray.jpg") < 2
    assert channel_difference(tmp_path / "color.jpg") > 2
