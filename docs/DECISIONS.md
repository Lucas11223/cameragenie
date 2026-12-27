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

## 2026-12-15 · Run 2 evaluated (ResNet-50 baseline, splits v1)

Results: test_seen top-1 0.703 / macro-F1 0.565; test_unseen top-1 0.571 / macro-F1 0.382. Full notes in `results.md`.

- **Found a second leak, in validation.** Val scored 0.876 top-1 but test_seen only 0.703 at the same cameras.
  Measuring time gaps showed why: 40.2% of val images were within 60 s of a training image at the same camera
  (median gap 12 minutes). One animal visit triggers several sequences, and CCT20's seq_ids don't always match the
  bursts in time, so the burst fix alone missed it. Official test_seen is clean (median gap 19 days, 0.1% within 30
  minutes). The test numbers above stand; only model selection was biased.
- **Splits v2 (default from now on).** Images at a seen camera are joined into an event when consecutive images are
  at most 30 minutes apart or share a seq_id (union-find). Each event goes wholly to the split with most of its
  images (9 test_seen images moved to train). A fresh val is a random 15% of train+val events (seed 0). After the
  fix, 0% of val images are within 30 minutes of a training image. A test enforces that no event spans two splits.
- **Consequence: `empty` is now trainable.** The official val held 995 empty frames; redrawing val by events moves
  801 of them into train. The v2 model has 16 classes and can predict "empty" directly, which makes the empty-frame
  analysis a real measurement instead of a confidence proxy.
- v2 sizes: train 14,450, val 2,551, test_seen 15,855, val_unseen 1,664, test_unseen 23,266.
- **Next: run 3** re-trains the same baseline on v2 (`configs/resnet50_baseline_v2.yaml`, new checkpoint folder) so
  every Phase 3 ablation compares against a baseline selected on a leak-free val.

## 2026-12-15 · Run 3 evaluated (ResNet-50 baseline, splits v2) and Phase 3 plan

Results: val 0.737 / 0.640; test_seen 0.659 / 0.525; test_unseen 0.535 / 0.358 (top-1 / macro-F1, 16 classes).
Notes in `results.md`.

- **Run 3 replaces run 2 as the baseline.** Its val is leak-free (val-to-test_seen gap 8 points instead of 17), so its
  model selection can be trusted. Run 2 stays in the log for transparency; the two are not directly comparable
  because v2 also scores the empty class.
- **Phase 3 ablations, one change each vs run 3** (configs `p3_*.yaml`):
    1. `p3_balanced_sampler`: class-balanced sampling, targets macro-F1 and the rare classes.
    2. `p3_grayscale_aug`: random grayscale p=0.3, tests whether removing colour cues helps at new cameras.
    3. `p3_convnext_tiny`: a stronger, ImageNet-22k-pretrained backbone (ConvNeXt-Tiny).
  MegaDetector crops are the planned fourth ablation; it needs a detection pass over all ~58k images first, so it
  waits until these three are in.
- Epoch count unchanged (3 probe + 12 fine-tune) for comparability, even though val loss suggests fewer epochs would do.

## 2026-12-27 · Phase 3 status: grayscale done, two runs to finish

- **Grayscale augmentation (run 5) is not adopted.** It helped seen cameras (+2.2 pts top-1) but not unseen cameras
  (−0.7 pts top-1, macro-F1 unchanged). Single seed, so treat 1-2 point differences as noise.
- **Balanced-sampler run crashed on resume.** Its first epoch was trained on a Colab session with no GPU, which saves an
  empty mixed-precision scaler state; loading that into a GPU run raises an error. The notebook loop kept going, so the
  failure was easy to miss. Fixed: `load_checkpoint` skips an empty scaler state (with a test), the trainer refuses to
  start without a GPU, and the notebook now prints which runs failed.
- **ConvNeXt-Tiny finished training** but the Colab session ended during evaluation. Re-running only redoes the
  evaluation, since both training stages are complete.

## 2026-12-27 · Phase 3 closed: ConvNeXt-Tiny adopted

- All three ablations are in (table in `results.md`). **ConvNeXt-Tiny is the model going forward**: the only change that
  helped at unseen cameras (+1.8 pts top-1, +0.032 macro-F1).
- Balanced sampling and grayscale augmentation are dropped. Balanced sampling's seen-camera macro-F1 gain (+0.067) is
  recorded as a finding: rebalancing helps rare classes in-domain but not under a camera shift.
- **MegaDetector crops are deferred, not dropped.** They need a detection pass over ~58k images (roughly 1-1.5 h of T4
  time, a big share of the free daily quota) and the build plan warns to ship analysis before fancier models. Phase 4
  (failure analysis) comes first; crops are the first item of future work.
