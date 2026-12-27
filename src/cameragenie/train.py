"""src/cameragenie/train.py

Generic training loop with mixed precision and checkpoint/resume.

Key PyTorch ideas used here (short version):
- model.train() / model.eval(): switch layers like dropout and batch-norm
  between training and inference behaviour.
- optimizer.zero_grad() -> loss.backward() -> optimizer.step(): the three
  steps of one gradient update (clear old gradients, compute new ones,
  move the weights).
- torch.autocast + GradScaler: "mixed precision". Most maths runs in
  float16 on the GPU (about 2x faster on a T4, half the memory); the scaler
  stops tiny float16 gradients from rounding to zero.
- Checkpoint = a dict with model weights, optimizer state, scheduler state,
  scaler state and the epoch number. Saving all of it (not just the
  weights) is what lets a disconnected Colab run resume exactly.

Phase 2 builds the real CCT20 training on top of these functions.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable

import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: torch.amp.GradScaler | None = None,
    use_amp: bool = True,
) -> dict[str, float]:
    model.train()
    amp_on = use_amp and device.type == "cuda"
    total_loss, correct, seen = 0.0, 0, 0
    for images, labels in tqdm(loader, desc="train", leave=False):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_on):
            logits = model(images)
            loss = criterion(logits, labels)
        if scaler is not None and amp_on:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        total_loss += loss.item() * labels.size(0)
        correct += (logits.argmax(1) == labels).sum().item()
        seen += labels.size(0)
    return {"loss": total_loss / max(seen, 1), "acc": correct / max(seen, 1)}


@torch.no_grad()
def predict(
    model: nn.Module, loader: DataLoader, device: torch.device, use_amp: bool = True
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (logits, labels) for a whole loader, on CPU."""
    model.eval()
    amp_on = use_amp and device.type == "cuda"
    all_logits, all_labels = [], []
    for images, labels in tqdm(loader, desc="eval", leave=False):
        images = images.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_on):
            logits = model(images)
        all_logits.append(logits.float().cpu())
        all_labels.append(labels)
    return torch.cat(all_logits), torch.cat(all_labels)


def save_checkpoint(path: str | Path, state: dict[str, Any]) -> None:
    """Write atomically: save to a temp file, then rename.

    If Colab dies mid-write, the previous checkpoint is still intact.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def load_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any | None = None,
    scaler: torch.amp.GradScaler | None = None,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    model.load_state_dict(ckpt["model"])
    if optimizer is not None and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    if scheduler is not None and ckpt.get("scheduler") is not None:
        scheduler.load_state_dict(ckpt["scheduler"])
    # A checkpoint saved without a GPU holds an empty scaler state; loading that
    # into an enabled GradScaler raises, so keep the fresh scaler instead.
    if scaler is not None and ckpt.get("scaler"):
        scaler.load_state_dict(ckpt["scaler"])
    return ckpt


def fit(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader | None,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epochs: int,
    ckpt_dir: str | Path,
    scheduler: Any | None = None,
    use_amp: bool = True,
    resume: bool = True,
    val_metrics: Callable[[torch.Tensor, torch.Tensor], dict[str, float]] | None = None,
    select_by: str | None = None,
) -> list[dict[str, float]]:
    """Train for `epochs`, saving `last.pt` every epoch and resuming from it.

    `ckpt_dir` should be on Google Drive in Colab so it survives disconnects.
    If `select_by` names a validation metric (e.g. "val_macro_f1"), the weights
    of the best epoch so far are also saved to `best.pt`.
    Labels of -1 (e.g. "empty" when it is not a training class) are ignored
    in validation accuracy; give the criterion ignore_index=-1 as well.
    """
    ckpt_dir = Path(ckpt_dir)
    last_path = ckpt_dir / "last.pt"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and device.type == "cuda")
    model.to(device)

    start_epoch, history, best = 0, [], float("-inf")
    if resume and last_path.exists():
        ckpt = load_checkpoint(last_path, model, optimizer, scheduler, scaler, map_location=device)
        start_epoch = ckpt["epoch"] + 1
        history = ckpt.get("history", [])
        best = ckpt.get("best", best)
        print(f"Resumed from {last_path} at epoch {start_epoch}")

    for epoch in range(start_epoch, epochs):
        t0 = time.time()
        row = {"epoch": epoch}
        row.update({f"train_{k}": v for k, v in
                    train_one_epoch(model, train_loader, criterion, optimizer,
                                    device, scaler, use_amp).items()})
        if val_loader is not None:
            logits, labels = predict(model, val_loader, device, use_amp)
            keep = labels >= 0
            row["val_loss"] = criterion(logits[keep], labels[keep]).item()
            row["val_acc"] = (logits[keep].argmax(1) == labels[keep]).float().mean().item()
            if val_metrics is not None:
                row.update({f"val_{k}": v for k, v in val_metrics(logits[keep], labels[keep]).items()})
        if scheduler is not None:
            scheduler.step()
        row["seconds"] = round(time.time() - t0, 1)
        history.append(row)
        print({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()})
        if select_by and row.get(select_by, float("-inf")) > best:
            best = row[select_by]
            save_checkpoint(ckpt_dir / "best.pt", {"epoch": epoch, "model": model.state_dict(),
                                                   select_by: best})
            print(f"  new best {select_by}={best:.4f} -> best.pt")
        save_checkpoint(last_path, {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict() if scheduler is not None else None,
            "scaler": scaler.state_dict(),
            "history": history,
            "best": best,
        })
    return history
