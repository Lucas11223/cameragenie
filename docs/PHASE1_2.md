# Phases 1-2: data, EDA and the ResNet-50 baseline

## Phase 1: Data and EDA (days 2-3)

**Goal:** understand CCT20 and lock in leak-free, location-based splits.
**You'll have at the end:** `splits.csv` on Drive, EDA tables and figures in `results/`, and the split tests passing on
the real data.
**Time:** about 1 hour of Colab, mostly the one-off resize and the IR check.

Already done from the metadata (real counts, in `results/eda/`): class counts, images per location, % empty,
% night by timestamp, small/edge-box rates. The big findings are in `docs/DECISIONS.md`: no `empty` images in train,
three classes too rare to learn, and burst leakage in the official val split (fixed).

**Steps:** open `notebooks/01_eda.ipynb` in Colab (CPU runtime is fine), *Run all*. The first run also builds the
320px image copy (`cct20_320.tar` on Drive) and `splits.csv`, which Phase 2 reuses.

## Phase 2: Baseline (days 4-6)

**Goal:** first honest numbers: ResNet-50, linear probe then full fine-tune.
**You'll have at the end:** `results/resnet50_baseline/metrics.json`, predictions per split, confusion matrices, and
the first real rows in `results.md`.
**Time:** roughly 30-60 minutes of T4 time, unattended.

**Steps:** open `notebooks/02_train_colab.ipynb`, set *T4 GPU*, *Run all*. If Colab disconnects, *Run all* again; it
resumes from the last finished epoch in each stage.

### New PyTorch concepts in Phase 2 (short)
- **Freezing** (`requires_grad = False`): no gradients for those weights, so only the new head learns (linear probe).
- **Fine-tuning**: unfreeze everything and train with a 10x lower LR so the pretrained features shift a little.
- **Cosine LR schedule**: decays the LR smoothly to ~0 over the stage.
- **timm**: pretrained backbones by name; Phase 3 swaps `resnet50.tv_in1k` for `efficientnet_b0` or
  `convnext_tiny` in a new config file.
- **ignore_index=-1**: `empty` frames carry label -1 and are skipped by the loss and the accuracy.
- **best.pt vs last.pt**: `last.pt` is for resuming; `best.pt` is the epoch with the best val macro-F1, which is what
  gets evaluated.

### What gets reported
For val, val_unseen, test_seen and test_unseen: top-1 and macro-F1 on animal images, a per-class
precision/recall/F1 table, accuracy by slice (night by timestamp, small box, edge box), and the model's confidence on
empty frames vs animal frames. The headline number is **test_unseen macro-F1**.
