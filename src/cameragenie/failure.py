"""src/cameragenie/failure.py

Phase 4: failure analysis on saved predictions (no GPU needed).

Reads results/<run>/predictions_<split>.csv written by train_cct20, adds the
pixel-based infrared tag, and writes to results/failure/<run>/:
- slices.csv          accuracy and macro-F1 per slice, seen vs unseen cameras
- empty_rates.csv     false "animal" rate on empty frames, false "empty" rate on animals
- per_location.csv    accuracy per camera
- top_confusions.csv  the most frequent true -> predicted mistakes
- worst_mistakes_<split>.png   grid of the most confident wrong predictions

    python -m cameragenie.failure --results results --run p3_convnext_tiny --images /content/data/cct20_320
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

from cameragenie.evaluate import summary_metrics  # noqa: E402
from cameragenie.slices import add_pixel_tags  # noqa: E402

TEST_SPLITS = {"test_seen": "seen cameras", "test_unseen": "unseen cameras"}
SLICES = {
    "is_ir_gray": "infrared (grayscale pixels)",
    "is_night_ts": "night (timestamp)",
    "is_small": "small animal (box < 2% of frame)",
    "is_edge": "box touches frame edge",
}


def load_predictions(results_dir: str | Path, run: str, split: str) -> pd.DataFrame:
    return pd.read_csv(Path(results_dir) / run / f"predictions_{split}.csv")


def slice_table(pred: pd.DataFrame, split: str) -> pd.DataFrame:
    """Top-1 and macro-F1 inside / outside each slice. Empty frames are their own slice."""
    rows = []
    labelled = pred[pred["label"] >= 0]
    rows.append({"split": split, "slice": "all", "value": True, "n": len(labelled),
                 **_metrics(labelled)})
    animals = labelled[labelled["category"] != "empty"]
    for col, desc in SLICES.items():
        if col not in animals:
            continue
        for val in (True, False):
            sub = animals[animals[col].astype(bool) == val]
            if len(sub):
                rows.append({"split": split, "slice": desc, "value": val, "n": len(sub), **_metrics(sub)})
    return pd.DataFrame(rows)


def _metrics(df: pd.DataFrame) -> dict:
    m = summary_metrics(df["label"].to_numpy(), df["pred"].to_numpy())
    return {"top1": round(m["top1"], 4), "macro_f1": round(m["macro_f1"], 4)}


def empty_rates(pred: pd.DataFrame, split: str) -> dict:
    is_empty = pred["category"].eq("empty")
    pred_empty = pred["pred_name"].eq("empty")
    animals = ~is_empty & (pred["label"] >= 0)
    return {"split": split,
            "n_empty": int(is_empty.sum()),
            "false_animal_rate_on_empty": round(float((~pred_empty[is_empty]).mean()), 4) if is_empty.any() else None,
            "n_animal": int(animals.sum()),
            "false_empty_rate_on_animals": round(float(pred_empty[animals].mean()), 4) if animals.any() else None}


def per_location(pred: pd.DataFrame, split: str) -> pd.DataFrame:
    lab = pred[pred["label"] >= 0]
    g = lab.groupby("location").agg(n=("correct", "size"), top1=("correct", "mean"),
                                    pct_ir=("is_ir_gray", "mean") if "is_ir_gray" in lab else ("correct", "size"),
                                    pct_empty=("category", lambda c: (c == "empty").mean()))
    g.insert(0, "split", split)
    return g.reset_index().sort_values("top1").round(4)


def top_confusions(pred: pd.DataFrame, split: str, k: int = 12) -> pd.DataFrame:
    lab = pred[(pred["label"] >= 0) & ~pred["correct"].astype(bool)]
    n_true = pred[pred["label"] >= 0].groupby("category").size()
    c = lab.groupby(["category", "pred_name"]).size().rename("n").reset_index()
    c["pct_of_true_class"] = (c["n"] / c["category"].map(n_true)).round(4)
    c.insert(0, "split", split)
    return c.sort_values("n", ascending=False).head(k)


def worst_mistakes_grid(pred: pd.DataFrame, image_dir: str | Path, path: str | Path,
                        title: str, n: int = 20) -> pd.DataFrame:
    wrong = pred[(pred["label"] >= 0) & ~pred["correct"].astype(bool)]
    worst = wrong.sort_values("confidence", ascending=False).head(n)
    cols = 5
    rows = int(np.ceil(len(worst) / cols)) or 1
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 2.9 * rows))
    for ax in np.atleast_1d(axes).ravel():
        ax.axis("off")
    for ax, (_, r) in zip(np.atleast_1d(axes).ravel(), worst.iterrows()):
        try:
            ax.imshow(Image.open(Path(image_dir) / r["file_name"]).convert("RGB"))
        except OSError:
            pass
        ax.set_title(f"true {r['category']}\npred {r['pred_name']} ({r['confidence']:.2f}) · cam {r['location']}",
                     fontsize=8)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return worst


def run(results_dir: str | Path, run_name: str, image_dir: str | Path, out_dir: str | Path | None = None) -> dict:
    out = Path(out_dir or Path(results_dir) / "failure" / run_name)
    out.mkdir(parents=True, exist_ok=True)
    slices, empties, locs, confs = [], [], [], []
    for split, desc in TEST_SPLITS.items():
        pred = add_pixel_tags(load_predictions(results_dir, run_name, split), image_dir)
        slices.append(slice_table(pred, split))
        empties.append(empty_rates(pred, split))
        locs.append(per_location(pred, split))
        confs.append(top_confusions(pred, split))
        worst_mistakes_grid(pred, image_dir, out / f"worst_mistakes_{split}.png",
                            f"{run_name}: 20 most confident mistakes, {desc}")
    tables = {"slices": pd.concat(slices), "empty_rates": pd.DataFrame(empties),
              "per_location": pd.concat(locs), "top_confusions": pd.concat(confs)}
    for name, t in tables.items():
        t.to_csv(out / f"{name}.csv", index=False)
    summary = {k: v.to_dict("records") for k, v in tables.items() if k != "per_location"}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    return tables


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Failure analysis on saved predictions")
    p.add_argument("--results", default="results")
    p.add_argument("--run", required=True)
    p.add_argument("--images", required=True)
    p.add_argument("--out", default=None)
    a = p.parse_args(argv)
    tables = run(a.results, a.run, a.images, a.out)
    with pd.option_context("display.width", 160, "display.max_columns", 20):
        for name, t in tables.items():
            print(f"\n== {name}\n{t.to_string(index=False)}")


if __name__ == "__main__":
    main()
