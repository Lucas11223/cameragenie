"""src/cameragenie/sanity.py

Phase 0 "hello world": train a pretrained ResNet-18 for 1 epoch on 100
images to prove the whole stack works (GPU, Drive checkpointing, resume).

By default it uses torchvision's FakeData (random images, no download), so
it runs before CCT20 is on your Drive. Pass --image-dir to use any folder
laid out as <image-dir>/<class_name>/*.jpg instead.

Concepts introduced:
- Dataset: an object with __len__ and __getitem__(i) -> (image, label).
- DataLoader: wraps a Dataset to give shuffled mini-batches, loading images
  in background worker processes.
- transforms: the preprocessing pipeline applied to each image (resize,
  convert to tensor, normalise with ImageNet mean/std because the
  pretrained weights expect that).
- Transfer learning: load ImageNet weights, replace the final layer
  (model.fc) with one sized for our classes.

Usage:
    python -m cameragenie.sanity --ckpt-dir /content/drive/MyDrive/cameragenie/checkpoints/sanity
"""
from __future__ import annotations

import argparse

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms

from cameragenie.train import fit
from cameragenie.utils import get_device, seed_everything

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_dataset(image_dir: str | None, n_images: int, img_size: int, num_classes: int):
    tfm = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    if image_dir:
        ds = datasets.ImageFolder(image_dir, transform=tfm)
        g = torch.Generator().manual_seed(0)
        idx = torch.randperm(len(ds), generator=g)[:n_images].tolist()
        return Subset(ds, idx), len(ds.classes)
    ds = datasets.FakeData(size=n_images, image_size=(3, img_size, img_size),
                           num_classes=num_classes, transform=tfm, random_offset=0)
    return ds, num_classes


def build_model(num_classes: int, pretrained: bool = True) -> nn.Module:
    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def main(argv: list[str] | None = None) -> list[dict]:
    p = argparse.ArgumentParser(description="ResNet-18 sanity check")
    p.add_argument("--ckpt-dir", default="checkpoints/sanity")
    p.add_argument("--image-dir", default=None)
    p.add_argument("--n-images", type=int, default=100)
    p.add_argument("--num-classes", type=int, default=5)
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--no-pretrained", action="store_true")
    p.add_argument("--no-resume", action="store_true")
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args(argv)

    seed_everything(42)
    device = get_device()
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    ds, num_classes = build_dataset(args.image_dir, args.n_images, args.img_size, args.num_classes)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                        num_workers=args.workers, pin_memory=device.type == "cuda")
    model = build_model(num_classes, pretrained=not args.no_pretrained)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    history = fit(model, loader, loader, nn.CrossEntropyLoss(), optimizer, device,
                  epochs=args.epochs, ckpt_dir=args.ckpt_dir, resume=not args.no_resume)
    print("Sanity check finished OK.")
    return history


if __name__ == "__main__":
    main()
