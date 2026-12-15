"""src/cameragenie/train_cct20.py

Phase 2: train a pretrained backbone on CCT20, then evaluate on every split.

Two stages (both resumable, checkpoints under --ckpt-root/<name>/<stage>/):
1. Linear probe: freeze the pretrained backbone, train only the new final
   layer. Fast, and shows how good ImageNet features are out of the box.
2. Full fine-tune: unfreeze everything, start from the best probe weights,
   use a 10x lower learning rate so the pretrained features are adjusted,
   not destroyed.

New concepts:
- requires_grad=False freezes a parameter: no gradient, no update.
- A learning-rate scheduler changes the LR during training. Cosine decays it
  smoothly from the start value to ~0, which usually ends in a better minimum.
- timm.create_model gives hundreds of pretrained backbones by name, so
  swapping ResNet-50 for EfficientNet or ConvNeXt is a one-line config change.

Usage (Colab):
    python -m cameragenie.train_cct20 --config configs/resnet50_baseline.yaml \
        --splits /content/drive/MyDrive/cameragenie/splits.csv \
        --images /content/data/cct20_320 \
        --ckpt-root /content/drive/MyDrive/cameragenie/checkpoints \
        --out results
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import timm
import torch
from torch import nn

from cameragenie.config import load_config
from cameragenie.data import class_index, class_weights, load_splits, make_loader
from cameragenie.evaluate import (empty_report, per_class_table, plot_confusion,
                                  predictions_frame, slice_table, summary_metrics, torch_metrics)
from cameragenie.slices import add_metadata_tags
from cameragenie.train import fit, predict
from cameragenie.utils import get_device, seed_everything

EVAL_SPLITS = ["val", "val_unseen", "test_seen", "test_unseen"]


def build_model(name: str, num_classes: int, pretrained: bool = True) -> nn.Module:
    return timm.create_model(name, pretrained=pretrained, num_classes=num_classes)


def set_backbone_trainable(model: nn.Module, trainable: bool) -> None:
    for p in model.parameters():
        p.requires_grad = trainable
    for p in model.get_classifier().parameters():
        p.requires_grad = True


def run_stage(stage: str, model, cfg, loaders, criterion, device, ckpt_dir: Path):
    epochs = int(cfg[f"{stage}_epochs"])
    if epochs <= 0:
        return []
    set_backbone_trainable(model, trainable=(stage == "finetune"))
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=float(cfg[f"{stage}_lr"]),
                            weight_decay=float(cfg.get("weight_decay", 0.05)))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    print(f"\n=== {stage}: {epochs} epochs, {sum(p.numel() for p in params):,} trainable params ===")
    return fit(model, loaders["train"], loaders["val"], criterion, opt, device, epochs,
               ckpt_dir / stage, scheduler=sched, use_amp=cfg.get("amp", True),
               val_metrics=torch_metrics, select_by=cfg.get("select_by", "val_macro_f1"))


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description="Train + evaluate on CCT20")
    p.add_argument("--config", required=True)
    p.add_argument("--splits", required=True)
    p.add_argument("--images", required=True, help="folder of CCT20 jpgs (resized copy recommended)")
    p.add_argument("--ckpt-root", default="checkpoints")
    p.add_argument("--out", default="results")
    p.add_argument("--limit", type=int, default=0, help="debug: use only N images per split")
    p.add_argument("--no-pretrained", action="store_true")
    p.add_argument("--allow-cpu", action="store_true",
                   help="train even without a GPU (a full run on CPU takes many hours)")
    a = p.parse_args(argv)

    cfg = load_config(a.config)
    seed_everything(int(cfg.get("seed", 42)))
    device = get_device()
    if device.type == "cpu" and not (a.allow_cpu or a.limit):
        raise SystemExit("No GPU found. On Colab: Runtime -> Change runtime type -> T4 GPU. "
                         "If no GPU is offered, the free-tier GPU quota is used up for now; try again later. "
                         "(Pass --allow-cpu to train on CPU anyway.)")
    name = cfg["name"]
    ckpt_dir = Path(a.ckpt_root) / name
    out_dir = Path(a.out) / name
    out_dir.mkdir(parents=True, exist_ok=True)

    df = add_metadata_tags(load_splits(a.splits, tuple(cfg.get("drop_classes", []))))
    if a.limit:
        df = df.groupby("split").head(a.limit).reset_index(drop=True)
    c2i = class_index(df)
    class_names = list(c2i)
    print(f"Device {device} | {len(class_names)} classes: {class_names}")

    common = dict(image_dir=a.images, class_to_idx=c2i, img_size=int(cfg.get("img_size", 224)),
                  batch_size=int(cfg.get("batch_size", 64)), num_workers=int(cfg.get("num_workers", 2)))
    loaders = {"train": make_loader(df, "train", train=True, aug=cfg.get("augment"),
                                    sampler=cfg.get("sampler"), **common),
               "val": make_loader(df, "val", **common)}

    weight = None
    if cfg.get("loss") == "weighted_ce":
        weight = class_weights(loaders["train"].dataset.labels, len(class_names)).to(device)
    criterion = nn.CrossEntropyLoss(weight=weight, ignore_index=-1,
                                    label_smoothing=float(cfg.get("label_smoothing", 0.0)))

    model = build_model(cfg["model"], len(class_names), pretrained=cfg.get("pretrained", True)
                        and not a.no_pretrained).to(device)
    history = {"probe": run_stage("probe", model, cfg, loaders, criterion, device, ckpt_dir)}
    probe_best = ckpt_dir / "probe" / "best.pt"
    if probe_best.exists() and not (ckpt_dir / "finetune" / "last.pt").exists():
        model.load_state_dict(torch.load(probe_best, map_location=device)["model"])
    history["finetune"] = run_stage("finetune", model, cfg, loaders, criterion, device, ckpt_dir)

    # ---- evaluate the best checkpoint of the last stage that ran ----
    for stage in ("finetune", "probe"):
        best = ckpt_dir / stage / "best.pt"
        if best.exists():
            model.load_state_dict(torch.load(best, map_location=device)["model"])
            print(f"\nEvaluating {best}")
            break

    metrics = {"name": name, "config": cfg, "classes": class_names, "splits": {}}
    slice_cols = ["is_night_ts", "is_small", "is_edge"]
    for split in EVAL_SPLITS:
        if not (df["split"] == split).any():
            continue
        loader = make_loader(df, split, **common)
        logits, labels = predict(model, loader, device, cfg.get("amp", True))
        pred = predictions_frame(loader.dataset.df, logits, labels, class_names)
        pred.drop(columns=[c for c in ("bbox_x", "bbox_y", "bbox_w", "bbox_h") if c in pred]).to_csv(
            out_dir / f"predictions_{split}.csv", index=False)
        animals = pred[pred["label"] >= 0]
        m = summary_metrics(animals["label"].to_numpy(), animals["pred"].to_numpy())
        m["per_class"] = per_class_table(animals["label"].to_numpy(), animals["pred"].to_numpy(),
                                         class_names).round(4).to_dict("records")
        m["slices"] = slice_table(pred, slice_cols).round(4).to_dict("records")
        m["empty"] = empty_report(pred)
        metrics["splits"][split] = m
        if split.startswith("test"):
            plot_confusion(animals["label"].to_numpy(), animals["pred"].to_numpy(), class_names,
                           out_dir / f"confusion_{split}.png",
                           f"{name} | {split} | top-1 {m['top1']:.3f}, macro-F1 {m['macro_f1']:.3f}")
        print(f"{split:12s} n={m['n']:6d} top1={m['top1']:.4f} macro_f1={m['macro_f1']:.4f}")

    metrics["history"] = history
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str))

    def fmt(s, k):
        v = metrics["splits"].get(s, {}).get(k)
        return "TBD" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.3f}"
    print("\nresults.md row:")
    print(f"| ? | DATE | {Path(a.config).name} | CHANGE | {fmt('val', 'macro_f1')} | {fmt('test_seen', 'top1')} | "
          f"{fmt('test_seen', 'macro_f1')} | {fmt('test_unseen', 'top1')} | {fmt('test_unseen', 'macro_f1')} | |")
    return metrics


if __name__ == "__main__":
    main()
