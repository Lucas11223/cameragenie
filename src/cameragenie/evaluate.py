"""src/cameragenie/evaluate.py

Metrics, confusion matrices and slice tables.

Why macro-F1: CCT20 is heavily imbalanced (2,742 opossum vs 3 badger training
images). A model that only learns the big classes can still score high
top-1 accuracy. Macro-F1 averages F1 over classes, so every species counts
equally and ignoring rare ones is penalised.

Macro-F1 is computed over the classes that actually occur in the split
being evaluated (a class with no test images has no defined recall).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,  # noqa: E402
                             precision_recall_fscore_support)


def summary_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    present = np.unique(y_true)
    return {
        "top1": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0)),
        "n": int(len(y_true)),
    }


def torch_metrics(logits: torch.Tensor, labels: torch.Tensor) -> dict[str, float]:
    """Adapter for train.fit(val_metrics=...)."""
    m = summary_metrics(labels.numpy(), logits.argmax(1).numpy())
    return {"macro_f1": m["macro_f1"], "top1": m["top1"]}


def per_class_table(y_true: np.ndarray, y_pred: np.ndarray, class_names: list[str]) -> pd.DataFrame:
    labels = np.arange(len(class_names))
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    t = pd.DataFrame({"class": class_names, "precision": p, "recall": r, "f1": f, "support": s})
    return t[t["support"] > 0].sort_values("support", ascending=False).reset_index(drop=True)


def plot_confusion(y_true: np.ndarray, y_pred: np.ndarray, class_names: list[str],
                   path: str | Path, title: str) -> np.ndarray:
    """Row-normalised confusion matrix (each row = recall breakdown of one true class)."""
    labels = np.arange(len(class_names))
    cm = confusion_matrix(y_true, y_pred, labels=labels).astype(float)
    rows = cm.sum(1) > 0
    cmn = cm[rows] / cm[rows].sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(cmn, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1, ax=ax,
                xticklabels=class_names, yticklabels=np.array(class_names)[rows],
                annot_kws={"size": 7}, cbar_kws={"label": "fraction of true class"})
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return cmn


def predictions_frame(df_split: pd.DataFrame, logits: torch.Tensor, labels: torch.Tensor,
                      class_names: list[str]) -> pd.DataFrame:
    probs = torch.softmax(logits.float(), 1)
    conf, pred = probs.max(1)
    top3 = probs.topk(min(3, probs.shape[1]), dim=1).indices.numpy()
    out = df_split.reset_index(drop=True).copy()
    out["label"] = labels.numpy()
    out["pred"] = pred.numpy()
    out["pred_name"] = [class_names[i] for i in pred.numpy()]
    out["confidence"] = conf.numpy()
    out["top3"] = [",".join(class_names[j] for j in row) for row in top3]
    out["correct"] = out["label"] == out["pred"]
    return out


def slice_table(pred: pd.DataFrame, slice_cols: list[str]) -> pd.DataFrame:
    """Top-1 accuracy on animal images inside / outside each boolean slice."""
    animals = pred[pred["label"] >= 0]
    rows = []
    for c in slice_cols:
        if c not in animals:
            continue
        for val in (True, False):
            sub = animals[animals[c] == val]
            if len(sub):
                rows.append({"slice": c, "value": val, "n": len(sub), "top1": sub["correct"].mean()})
    return pd.DataFrame(rows)


def empty_report(pred: pd.DataFrame) -> dict[str, float]:
    """The baseline cannot predict 'empty' (no empty images in train).

    Report how confident it is on empty frames vs animal frames: if empties
    get clearly lower confidence, a threshold (or MegaDetector, Phase 3)
    could filter them.
    """
    emp = pred[pred["category"] == "empty"]
    ani = pred[pred["label"] >= 0]
    if emp.empty:
        return {}
    return {"n_empty": int(len(emp)),
            "mean_conf_empty": float(emp["confidence"].mean()),
            "mean_conf_animal": float(ani["confidence"].mean()),
            "empty_pred_top_classes": emp["pred_name"].value_counts(normalize=True).head(3).round(3).to_dict()}
