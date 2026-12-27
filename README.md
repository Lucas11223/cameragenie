# CameraGenie 🦝📷

**A wildlife camera-trap species classifier (PyTorch, transfer learning), evaluated honestly on camera locations it has never seen.**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Lucas11223/cameragenie/blob/main/notebooks/00_colab_setup.ipynb)

> Status: Phase 3 done; ConvNeXt-Tiny is the best model. Phase 4 (failure analysis) in progress: run `notebooks/03_failure_analysis.ipynb`.

Camera traps produce millions of images, and most of the work for ecologists is sorting them. Models trained on one set of
cameras often fail on new ones because they learn the background instead of the animal. CameraGenie trains a classifier
on the [CCT20](https://beerys.github.io/CaltechCameraTraps/) benchmark (Caltech Camera Traps, 57,786 images, 20 locations,
14 animal classes plus car and empty), and measures how much accuracy drops at unseen locations, at night, and on small or occluded animals.

## Results so far (full log in [results.md](results.md))

| Model | Splits | Test, seen cameras: top-1 / macro-F1 | Test, unseen cameras: top-1 / macro-F1 |
|---|---|---|---|
| ResNet-50 baseline (probe + fine-tune) | v1 | 0.703 / 0.565 | 0.571 / 0.382 |
| **ResNet-50 baseline (reference)** | v2 | 0.659 / 0.525 | 0.535 / 0.358 |
| **ConvNeXt-Tiny (best)** | v2 | 0.714 / 0.625 | **0.552 / 0.391** |

Phase 3 ablations (one change each vs the v2 baseline): ConvNeXt-Tiny +1.8 pts / +0.032 macro-F1 at unseen cameras;
class-balanced sampling and grayscale augmentation gave no gain at unseen cameras. Details in [results.md](results.md).

v2 is the honest baseline: its validation set no longer leaks, and it also scores empty frames as a 16th class, so
its numbers are lower than v1. At unseen cameras top-1 drops 12 points and macro-F1 drops 0.17 vs seen cameras.
The model still falls back to "opossum", the largest class, for rodents (66%) and skunks (34%).

![Confusion matrix, unseen cameras (ConvNeXt-Tiny)](results/p3_convnext_tiny/confusion_test_unseen.png)

## Dataset at a glance (from the metadata)

![Training images per class](results/figures/class_counts_train.png)

Heavy imbalance (2,796 opossum vs 3 badger training images in splits v2). The official splits had two leaks, both
fixed: shared bursts between train and val, and single animal visits split across train and val (40% of val images
were within 60 s of a training image). See [docs/DECISIONS.md](docs/DECISIONS.md).

## Repo layout

```
configs/                 one YAML per experiment
src/cameragenie/
  splits.py              location-based splits; burst and camera-event leak fixes (v2)
  train.py               training loop, mixed precision, checkpoint/resume
  data.py                Dataset, transforms, balanced sampler, one-off 320px resize
  slices.py              night (IR pixels / timestamp), empty, small and edge-touching animals
  eda.py                 class/location/slice statistics and figures
  train_cct20.py         Phase 2+: linear probe -> fine-tune -> evaluate every split
  evaluate.py            top-1, macro-F1, per-class table, confusion matrix, slice table
  sanity.py              Phase 0 ResNet-18 sanity check
  config.py, utils.py    config loading, seeding, device
notebooks/
  00_colab_setup.ipynb   mount Drive, install, GPU check, sanity run, data download
  01_eda.ipynb           EDA + IR-vs-timestamp check + example images
  02_train_colab.ipynb   train + evaluate a config (resumes after disconnects)
scripts/download_cct20.sh
results/                 metrics JSON and figures (committed)
tests/                   pytest: no split leakage, checkpoint resume
docs/                    roadmap, phase guides, decisions log
```

## Quickstart (Google Colab)

Open `notebooks/00_colab_setup.ipynb` in Colab with a T4 GPU and run all cells. Locally:

```bash
pip install -e ".[dev]"
pytest -q
python -m cameragenie.sanity --epochs 1
```

## Roadmap

See [docs/ROADMAP.md](docs/ROADMAP.md). Phases: 0 setup · 1 data and splits · 2 ResNet-50 baseline · 3 improvements
(EfficientNet/ConvNeXt, class balance, night augmentation, MegaDetector crops) · 4 failure analysis · 5 Ontario
extension (optional) · 6 ship.

## Data and credits

CCT20 is part of [Caltech Camera Traps](https://lila.science/datasets/caltech-camera-traps), hosted by
[LILA BC](https://lila.science) under the Community Data License Agreement (permissive). Images courtesy of the
USGS and NPS. Beery, Van Horn and Perona, *Recognition in Terra Incognita*, ECCV 2018.

## Limitations

To be finished with final results. Known so far: CCT20 covers the American Southwest, so species and habitats differ
from Ontario; fox, badger and deer have 3-30 training images and are not learnable; the v1 numbers were selected on a
leaky val (fixed in v2, see [docs/DECISIONS.md](docs/DECISIONS.md)).
