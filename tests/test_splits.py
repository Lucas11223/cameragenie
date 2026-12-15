"""tests/test_splits.py

The most important test in the repo: no camera burst (seq_id) may appear in
two splits, and unseen-location splits must share no location with training.
Runs on a tiny synthetic dataset; set CCT20_ANN_DIR to also check the real one.
"""
import json
import os

import pandas as pd
import pytest

from cameragenie.splits import build_splits, check_no_leakage

CATS = [{"id": 1, "name": "opossum"}, {"id": 30, "name": "empty"}, {"id": 6, "name": "bobcat"}]


def _img(i, loc, seq):
    return {"id": f"img{i}", "file_name": f"img{i}.jpg", "location": loc, "seq_id": seq,
            "frame_num": 0, "seq_num_frames": 1, "date_captured": "2012-01-01 12:00:00",
            "width": 100, "height": 100}


def _write(tmp_path, name, images, anns):
    with open(tmp_path / f"{name}_annotations.json", "w") as f:
        json.dump({"images": images, "annotations": anns, "categories": CATS}, f)


@pytest.fixture
def ann_dir(tmp_path):
    # train: loc 1, seqs A,B ; img2 is multi-label (should be dropped)
    _write(tmp_path, "train",
           [_img(0, 1, "A"), _img(1, 1, "B"), _img(2, 1, "C")],
           [{"id": "a0", "image_id": "img0", "category_id": 1, "bbox": [0, 0, 10, 10]},
            {"id": "a1", "image_id": "img1", "category_id": 30},
            {"id": "a2", "image_id": "img2", "category_id": 1, "bbox": [0, 0, 5, 5]},
            {"id": "a3", "image_id": "img2", "category_id": 6, "bbox": [0, 0, 50, 50]}])
    # cis_val: img3 shares seq "A" with train -> must be moved to train
    _write(tmp_path, "cis_val", [_img(3, 1, "A"), _img(4, 1, "D")],
           [{"id": "a4", "image_id": "img3", "category_id": 1},
            {"id": "a5", "image_id": "img4", "category_id": 6}])
    _write(tmp_path, "cis_test", [_img(5, 1, "E")],
           [{"id": "a6", "image_id": "img5", "category_id": 6}])
    _write(tmp_path, "trans_val", [_img(6, 2, "F")],
           [{"id": "a7", "image_id": "img6", "category_id": 1}])
    _write(tmp_path, "trans_test", [_img(7, 3, "G")],
           [{"id": "a8", "image_id": "img7", "category_id": 30}])
    return tmp_path


def test_build_splits_fixes_leak_and_drops_multilabel(ann_dir):
    df, report = build_splits(ann_dir, event_gap_min=0)
    assert report["dropped_multilabel"] == 1
    assert report["val_images_moved_to_train"] == 1
    assert "img2" not in set(df["image_id"])
    assert df.set_index("image_id").loc["img3", "split"] == "train"
    check_no_leakage(df)


def _ts_img(i, loc, seq, t):
    d = _img(i, loc, seq)
    d["date_captured"] = t
    return d


def test_events_keep_a_visit_in_one_split(tmp_path):
    # img0 (train) and img1 (cis_val) are 20 s apart at the same camera but have
    # different seq_ids: one animal visit. They must end up in the same split.
    _write(tmp_path, "train", [_ts_img(0, 1, "A", "2012-01-01 12:00:00"),
                               _ts_img(2, 1, "C", "2012-03-01 08:00:00")],
           [{"id": "a0", "image_id": "img0", "category_id": 1},
            {"id": "a2", "image_id": "img2", "category_id": 6}])
    _write(tmp_path, "cis_val", [_ts_img(1, 1, "B", "2012-01-01 12:00:20")],
           [{"id": "a1", "image_id": "img1", "category_id": 1}])
    _write(tmp_path, "cis_test", [_ts_img(3, 1, "D", "2012-06-01 12:00:00")],
           [{"id": "a3", "image_id": "img3", "category_id": 6}])
    _write(tmp_path, "trans_val", [_ts_img(4, 2, "E", "2012-01-01 12:00:00")],
           [{"id": "a4", "image_id": "img4", "category_id": 1}])
    _write(tmp_path, "trans_test", [_ts_img(5, 3, "F", "2012-01-01 12:00:00")],
           [{"id": "a5", "image_id": "img5", "category_id": 1}])
    df, report = build_splits(tmp_path, event_gap_min=30)
    s = df.set_index("image_id")["split"]
    assert s["img0"] == s["img1"]
    assert df.set_index("image_id").loc["img0", "event_id"] == df.set_index("image_id").loc["img1", "event_id"]
    assert s["img3"] == "test_seen"
    check_no_leakage(df)


def test_no_sequence_in_two_splits(ann_dir):
    df, _ = build_splits(ann_dir)
    assert (df.groupby("seq_id")["split"].nunique() == 1).all()


def test_unseen_locations_are_unseen(ann_dir):
    df, _ = build_splits(ann_dir)
    seen = set(df[df.split.isin(["train", "val", "test_seen"])].location)
    unseen = set(df[df.split.isin(["val_unseen", "test_unseen"])].location)
    assert seen.isdisjoint(unseen)


def test_check_no_leakage_catches_a_leak():
    df = pd.DataFrame({"image_id": ["a", "b"], "seq_id": ["S", "S"],
                       "split": ["train", "val"], "location": [1, 1]})
    with pytest.raises(AssertionError):
        check_no_leakage(df)


def test_bbox_columns(ann_dir):
    df, _ = build_splits(ann_dir)
    row = df.set_index("image_id").loc["img0"]
    assert row["bbox_w"] == 10 and row["n_boxes"] == 1
    assert pd.isna(df.set_index("image_id").loc["img1", "bbox_w"])


@pytest.mark.skipif(not os.environ.get("CCT20_ANN_DIR"), reason="real CCT20 annotations not available")
def test_real_cct20_has_no_leakage():
    df, report = build_splits(os.environ["CCT20_ANN_DIR"])
    check_no_leakage(df)  # includes: no camera event in two seen splits
    assert len(report["locations_per_split"]["test_unseen"]) == 9
