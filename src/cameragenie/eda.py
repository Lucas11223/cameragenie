"""src/cameragenie/eda.py

Exploratory data analysis from splits.csv (metadata only, no pixels).
Writes tables to results/eda/ and figures to results/figures/.

    python -m cameragenie.eda --splits data/splits.csv --out results
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from cameragenie.slices import add_metadata_tags  # noqa: E402

SPLIT_ORDER = ["train", "val", "test_seen", "val_unseen", "test_unseen"]


def class_counts(df: pd.DataFrame) -> pd.DataFrame:
    ct = pd.crosstab(df["category"], df["split"]).reindex(columns=SPLIT_ORDER, fill_value=0)
    ct["total"] = ct.sum(axis=1)
    return ct.sort_values("total", ascending=False)


def split_summary(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("split").agg(
        images=("image_id", "size"), locations=("location", "nunique"),
        sequences=("seq_id", "nunique"), pct_empty=("is_empty", "mean"),
        pct_night_ts=("is_night_ts", "mean"), pct_with_box=("has_box", "mean"))
    boxed = df[df["has_box"]].groupby("split").agg(
        pct_small_of_boxed=("is_small", "mean"), pct_edge_of_boxed=("is_edge", "mean"))
    g = g.join(boxed).reindex(SPLIT_ORDER)
    for c in g.columns:
        if c.startswith("pct_"):
            g[c] = (100 * g[c]).round(1)
    return g


def plot_class_counts(ct: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    tr = ct["train"][ct["train"] > 0].sort_values()
    tr.plot.barh(ax=ax, color="#4c72b0")
    ax.set_xscale("log")
    ax.set_xlabel("training images (log scale)")
    ax.set_title("CCT20 training images per class: heavy imbalance, no 'empty' in train")
    for i, v in enumerate(tr):
        ax.text(v * 1.05, i, str(v), va="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_location_counts(df: pd.DataFrame, path: Path) -> None:
    loc = df.groupby(["location", "split"]).size().unstack(fill_value=0).reindex(columns=SPLIT_ORDER, fill_value=0)
    loc = loc.loc[loc.sum(axis=1).sort_values(ascending=False).index]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    loc.plot.bar(stacked=True, ax=ax, width=0.8,
                 color=["#4c72b0", "#8fa8d4", "#c7d3ea", "#dd8452", "#f0b98d"])
    ax.set_xlabel("camera location id")
    ax.set_ylabel("images")
    ax.set_title("Images per camera location (blue = seen locations, orange = unseen)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run(splits_csv: str | Path, out_dir: str | Path) -> dict:
    out = Path(out_dir)
    (out / "eda").mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    df = add_metadata_tags(pd.read_csv(splits_csv))
    ct, summ = class_counts(df), split_summary(df)
    ct.to_csv(out / "eda" / "class_counts.csv")
    summ.to_csv(out / "eda" / "split_summary.csv")
    plot_class_counts(ct, out / "figures" / "class_counts_train.png")
    plot_location_counts(df, out / "figures" / "images_per_location.png")
    facts = {
        "images": int(len(df)), "locations": int(df["location"].nunique()),
        "sequences": int(df["seq_id"].nunique()),
        "classes": int(df["category"].nunique()),
        "pct_empty": round(100 * df["is_empty"].mean(), 1),
        "pct_night_by_timestamp": round(100 * df["is_night_ts"].mean(), 1),
        "train_largest_class": [ct["train"].idxmax(), int(ct["train"].max())],
        "train_classes_under_50": ct.index[(ct["train"] < 50)].tolist(),
        "classes_absent_from_train": ct.index[ct["train"] == 0].tolist(),
    }
    (out / "eda" / "facts.json").write_text(json.dumps(facts, indent=2))
    return facts


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--splits", required=True)
    p.add_argument("--out", default="results")
    a = p.parse_args(argv)
    print(json.dumps(run(a.splits, a.out), indent=2))


if __name__ == "__main__":
    main()
