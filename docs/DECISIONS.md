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
- **Keep `car` and `empty` as classes** (16 total) for now. Revisit in Phase 3/4: the empty-frame false-positive rate
  is one of the failure-analysis slices.
- **Repo made public in Phase 0** so Colab can clone it without a token (no secrets or data are committed).

## Resume bullet (draft, placeholders)

CameraGenie: Camera-Trap Species Classifier (Python, PyTorch) | In progress
- Building a transfer-learning classifier (ResNet/EfficientNet) for 15 species on 57k Caltech camera-trap images, with
  location-based splits to test on unseen cameras; found and removed burst leakage between the benchmark's official
  train and validation splits.
