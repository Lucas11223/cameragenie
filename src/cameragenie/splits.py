"""src/cameragenie/splits.py

Build location-aware train/val/test splits for CCT20 and save splits.csv.

CCT20 ships COCO-style JSONs (images, annotations, categories) for five
official splits:
    train, cis_val, cis_test      -> 10 "seen" camera locations
    trans_val                     -> 1 unseen location (125)
    trans_test                    -> 9 other unseen locations

We map them to our names:
    train        <- train
    val          <- cis_val      (model selection, seen locations)
    val_unseen   <- trans_val    (optional sanity check on a new camera)
    test_seen    <- cis_test
    test_unseen  <- trans_test   (the realistic, headline number)

Two fixes on top of the official files (logged in docs/DECISIONS.md):
1. Burst leakage: some sequences (bursts of near-identical frames) appear
   in both train and cis_val. Those val images are moved into train so no
   seq_id spans two splits.
2. Multi-label images: a handful of images carry 2+ different species.
   This is a single-label classifier, so they are dropped.

Usage:
    python -m cameragenie.splits --ann-dir /content/data/eccv_18_annotation_files \
        --out data/splits.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

OFFICIAL_TO_OURS = {
    "train": "train",
    "cis_val": "val",
    "trans_val": "val_unseen",
    "cis_test": "test_seen",
    "trans_test": "test_unseen",
}
SEEN_SPLITS = ("train", "val", "test_seen")
UNSEEN_SPLITS = ("val_unseen", "test_unseen")


def load_coco_split(json_path: str | Path, official_split: str) -> tuple[pd.DataFrame, dict[int, str]]:
    """One row per (image, annotation). Images with no annotation are kept with NaN category."""
    with open(json_path) as f:
        d = json.load(f)
    cats = {c["id"]: c["name"] for c in d["categories"]}
    imgs = pd.DataFrame(d["images"]).rename(columns={"id": "image_id", "date_captured": "datetime"})
    anns = pd.DataFrame(d["annotations"]).rename(columns={"id": "ann_id"})
    df = imgs.merge(anns[["image_id", "category_id"] + (["bbox"] if "bbox" in anns else [])],
                    on="image_id", how="left")
    df["official_split"] = official_split
    return df, cats


def collapse_to_images(df: pd.DataFrame, cats: dict[int, str]) -> tuple[pd.DataFrame, int]:
    """Reduce to one row per image. Returns (df, n_dropped_multilabel)."""
    n_cats = df.groupby("image_id")["category_id"].nunique()
    multi = set(n_cats[n_cats > 1].index)
    df = df[~df["image_id"].isin(multi)].copy()

    if "bbox" not in df:
        df["bbox"] = None
    has_box = df["bbox"].apply(lambda b: isinstance(b, (list, tuple)) and len(b) == 4)
    df["n_boxes"] = has_box.astype(int)
    agg = df.groupby("image_id", sort=False).agg(
        n_boxes=("n_boxes", "sum"),
        boxes=("bbox", lambda s: [list(b) for b in s if isinstance(b, (list, tuple)) and len(b) == 4]),
    )
    first = df.drop_duplicates("image_id").set_index("image_id").drop(columns=["bbox", "n_boxes"])
    out = first.join(agg).reset_index()
    out["category"] = out["category_id"].map(cats)
    # Largest box per image, for small-animal / occlusion slicing in Phase 4.
    def largest(boxes):
        return max(boxes, key=lambda b: b[2] * b[3]) if boxes else None
    big = out["boxes"].apply(largest)
    for i, name in enumerate(["bbox_x", "bbox_y", "bbox_w", "bbox_h"]):
        out[name] = big.apply(lambda b, i=i: b[i] if b else float("nan"))
    out = out.drop(columns=["boxes"])
    return out, len(multi)


def fix_sequence_leakage(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Move any val image whose seq_id also appears in train into train."""
    train_seqs = set(df.loc[df["split"] == "train", "seq_id"])
    leaked = (df["split"] == "val") & df["seq_id"].isin(train_seqs)
    df = df.copy()
    df.loc[leaked, "split"] = "train"
    return df, int(leaked.sum())


def check_no_leakage(df: pd.DataFrame) -> None:
    """Raise AssertionError if any burst or unseen location crosses splits."""
    seq_splits = df.groupby("seq_id")["split"].nunique()
    bad_seqs = seq_splits[seq_splits > 1]
    assert bad_seqs.empty, f"{len(bad_seqs)} sequences appear in more than one split"

    seen_locs = set(df.loc[df["split"].isin(SEEN_SPLITS), "location"])
    for s in UNSEEN_SPLITS:
        locs = set(df.loc[df["split"] == s, "location"])
        overlap = locs & seen_locs
        assert not overlap, f"{s} shares locations with seen splits: {sorted(overlap)}"
    vu = set(df.loc[df["split"] == "val_unseen", "location"])
    tu = set(df.loc[df["split"] == "test_unseen", "location"])
    assert not (vu & tu), f"val_unseen and test_unseen share locations: {sorted(vu & tu)}"

    dup = df["image_id"].duplicated()
    assert not dup.any(), f"{int(dup.sum())} images appear more than once"


def build_splits(ann_dir: str | Path) -> tuple[pd.DataFrame, dict]:
    ann_dir = Path(ann_dir)
    frames, report = [], {"dropped_multilabel": 0}
    for official, ours in OFFICIAL_TO_OURS.items():
        raw, cats = load_coco_split(ann_dir / f"{official}_annotations.json", official)
        imgs, n_multi = collapse_to_images(raw, cats)
        imgs["split"] = ours
        report["dropped_multilabel"] += n_multi
        frames.append(imgs)
    df = pd.concat(frames, ignore_index=True)
    df, n_moved = fix_sequence_leakage(df)
    report["val_images_moved_to_train"] = n_moved
    check_no_leakage(df)

    cols = ["image_id", "file_name", "split", "official_split", "location", "seq_id",
            "frame_num", "seq_num_frames", "datetime", "width", "height",
            "category_id", "category", "n_boxes", "bbox_x", "bbox_y", "bbox_w", "bbox_h"]
    df = df[[c for c in cols if c in df.columns]]
    report["images_per_split"] = df["split"].value_counts().to_dict()
    report["locations_per_split"] = {s: sorted(map(int, g["location"].unique()))
                                     for s, g in df.groupby("split")}
    return df, report


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Build CCT20 location-based splits")
    p.add_argument("--ann-dir", required=True, help="folder with the 5 *_annotations.json files")
    p.add_argument("--out", default="data/splits.csv")
    args = p.parse_args(argv)
    df, report = build_splits(args.ann_dir)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"Wrote {len(df)} rows to {args.out}")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
