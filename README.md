# CameraGenie 🦝📷

**A wildlife camera-trap species classifier (PyTorch, transfer learning), evaluated honestly on camera locations it has never seen.**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Lucas11223/cameragenie/blob/main/notebooks/00_colab_setup.ipynb)

> Status: Phase 0 done; Phase 1 metadata EDA done; Phase 2 baseline code ready to run on Colab. Results below are placeholders until real runs exist.

Camera traps produce millions of images, and most of the work for ecologists is sorting them. Models trained on one set of
cameras often fail on new ones because they learn the background instead of the animal. CameraGenie trains a classifier
on the [CCT20](https://beerys.github.io/CaltechCameraTraps/) benchmark (Caltech Camera Traps, 57,786 images, 20 locations,
14 animal classes plus car and empty), and measures how much accuracy drops at unseen locations, at night, and on small or occluded animals.

## Results (placeholders, filled in from `results.md`)

| Model | Test (seen locations) top-1 / macro-F1 | Test (unseen locations) top-1 / macro-F1 |
|---|---|---|
| ResNet-50 baseline | TBD | TBD |
| Best model | TBD | TBD |

## Dataset at a glance (from the metadata)

![Training images per class](results/figures/class_counts_train.png)

Heavy imbalance (2,742 opossum vs 3 badger training images), and no empty frames in the training split even though
7.6% of unseen-location test images are empty. See [docs/DECISIONS.md](docs/DECISIONS.md).

## Repo layout

```
configs/                 one YAML per experiment
src/cameragenie/
  splits.py              location-based splits from CCT20 metadata (+ burst-leak fix)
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

To be written with real results. Known from the start: CCT20 covers the American Southwest, so species and habitats
differ from Ontario; the official splits contain burst leakage between train and validation, which this repo removes
(see [docs/DECISIONS.md](docs/DECISIONS.md)).
