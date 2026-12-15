# Decisions and results log

Running log of choices and why, to turn into the README and resume bullets later.

## 2026-12-15 · Phase 0

- **Dataset: CCT20, 1024px-wide images (6.5 GB)** from the LILA public GCS bucket
  (`eccv_18_all_images_sm.tar.gz`, MD5 `8143c17aa2a12872b66f284ff211531f`). The full-resolution archive is 22 GB and
  would not fit comfortably on free Drive; 1024px is far more than the 224px the model sees.
- **Keep images as one tarball on Drive, extract to Colab local disk each session.** Drive is slow with ~57k small
  files; extracting takes a few minutes and makes data loading much faster.
- **Use the official CCT20 splits, mapped to:** train, val (cis_val), val_unseen (trans_val, location 125),
  test_seen (cis_test), test_unseen (trans_test, 9 locations).
- **Found and fixed burst leakage in the official splits.** Checking the metadata showed 224 sequences (camera bursts of
  near-identical frames) present in both `train` and `cis_val`. Left alone, validation scores would be inflated and
  model selection biased. `splits.py` moves those 270 val images into train (3,484 → 3,214 val images); a pytest test asserts no `seq_id` spans two
  splits and no unseen location appears in a seen split.
- **Drop multi-label images** (78 images with 2+ different species, 0.13% of the data) because this is a
  single-label classifier.
- **Keep `car` as a class.** (`empty` was revisited in Phase 1, below.)
- **Repo made public in Phase 0** so Colab can clone it without a token (no secrets or data are committed).

## Resume bullet (draft, placeholders)

CameraGenie: Camera-Trap Species Classifier (Python, PyTorch) | In progress
- Building a transfer-learning classifier (ResNet/EfficientNet) for 14 species on 57k Caltech camera-trap images, with
  location-based splits to test on unseen cameras; found and removed burst leakage between the benchmark's official
  train and validation splits.

## 2026-12-15 · Phase 1 (data and EDA)

Facts from the CCT20 metadata (`results/eda/`): 57,786 images after cleaning, 20 camera locations,
22,699 sequences (median 3 frames), 16 categories. 53.6% of images are timestamped between 19:00 and 06:00.

- **`empty` has zero training images.** CCT20's train split contains no empty frames, but empties are 7.5% of
  test_seen, 7.6% of test_unseen and 31% of val. Decision: the classifier covers the **15 classes present in train**
  (14 animals + car). Empty frames are kept in the prediction files and reported separately (how confident the model
  is on them). Detecting empties is a Phase 3 job for MegaDetector, which mirrors real camera-trap pipelines
  (detector first, species classifier second).
- **Three classes are too rare to learn**: fox (5 training images), badger (3), deer (45). Kept in, expected near-zero
  recall, stated in the results. Macro-F1 is computed over the classes present in each evaluated split.
- **Severe imbalance**: opossum 2,742 vs badger 3 training images. Balanced sampling and class-weighted loss are
  Phase 3 ablations (config knobs `sampler`, `loss`).
- **Night detection**: grayscale (IR) is detected from pixels as mean R/G/B channel difference < 2. On a 2.2k-image
  sample the value was bimodal (≈0 for grayscale, >3 for colour). Timestamp-night and grayscale disagreed on 16% of
  that sample (grayscale images at daytime hours and vice versa), so slices use pixels, with timestamps as a
  cross-check. The sample was the first images in the archive, not random; `01_eda.ipynb` repeats it on a random 3k.
- **Small / occluded animals**: 33.8% of boxed images have the largest box under 2% of the frame; 15.4% have a box
  touching the image edge.
- **Resize once to 320px** (short side) for training: Colab has 2 CPU cores and decoding 1024px JPEGs is the
  bottleneck. The resized set (~2 GB) is kept as `cct20_320.tar` on Drive.

### 2026-12-15 · First 01_eda run on Colab
- Built `cct20_320.tar` on Drive: 2,047,191,040 bytes (≈2.05 GB), in line with the ~2 GB estimate.
- `splits.csv` on Drive is byte-for-byte the same size (12,734,070 bytes) as the locally verified file
  (57,786 rows, leakage test passing).
- The EDA cells wrote nothing: the notebook imported `cameragenie` in the same kernel that ran `pip install -e`,
  which a running kernel does not pick up. Fixed by adding `src/` to `sys.path` in the setup cell (commit 4ed6951).
  The metadata EDA in `results/eda/` is unaffected; only the random-sample IR check is still to run.

## 2026-12-15 · Phase 2 (baseline code, not yet run)

- ResNet-50 with torchvision ImageNet weights (`resnet50.tv_in1k` via timm), 224px, AdamW (weight decay 0.05),
  cosine LR, mixed precision, batch 64.
- Stage 1 linear probe: 3 epochs, LR 1e-3, backbone frozen. Stage 2 full fine-tune: 12 epochs, LR 1e-4, starting
  from the best probe weights.
- Best epoch chosen by **val macro-F1** (seen-location val). Unseen-location splits are never used for selection.
