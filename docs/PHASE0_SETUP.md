# Phase 0: Setup (day 1) and Phase 1 data download

**Goal:** a working repo and a Colab environment that can train a model, save checkpoints to Drive, and resume.
**You'll have at the end:** this repo cloned in Colab, a ResNet-18 sanity run that wrote `last.pt` to Drive and
resumed from it, and CCT20 downloaded to your Drive.
**Time:** about 1-2 hours, plus 10-20 minutes of unattended download.

## What's in the repo after Phase 0

| File | What it does |
|---|---|
| `pyproject.toml` | Makes `src/cameragenie` an installable package, so `pip install -e .` lets notebooks `import cameragenie`. `-e` (editable) means code edits take effect without reinstalling. |
| `requirements.txt` | Pinned-minimum dependencies. |
| `.gitignore` | Keeps data, tarballs and checkpoints (`*.pt`) out of git; `results/` is committed. |
| `src/cameragenie/train.py` | Training loop with mixed precision and checkpoint/resume. Reused by every later phase. |
| `src/cameragenie/sanity.py` | ResNet-18, 100 images, 1 epoch. |
| `src/cameragenie/splits.py` | (Phase 1, written early) builds `splits.csv` from the CCT20 metadata. |
| `tests/` | `test_splits.py` (no leakage), `test_train.py` (resume works). |
| `notebooks/00_colab_setup.ipynb` | Thin wrapper: GPU check, Drive, install, sanity run, download, splits. |
| `scripts/download_cct20.sh` | Downloads CCT20 from LILA's Google Cloud mirror to Drive. |

## PyTorch concepts introduced in Phase 0 (short)

- **Tensor**: a NumPy-like array that can live on the GPU and track gradients.
- **Dataset / DataLoader**: a Dataset returns one `(image, label)` by index; a DataLoader batches and shuffles it and
  loads images in parallel worker processes.
- **transforms**: per-image preprocessing (resize, to-tensor, normalise with ImageNet mean/std).
- **Transfer learning**: start from ImageNet weights, replace the last layer (`model.fc`) with one sized for our classes.
- **Training step**: `zero_grad()` → forward → `loss.backward()` → `optimizer.step()`.
- **AdamW**: the optimizer; Adam with decoupled weight decay. A good default for fine-tuning.
- **Mixed precision** (`torch.autocast` + `GradScaler`): run most maths in float16 on the T4 for ~2x speed.
- **Checkpoint**: save model + optimizer + scheduler + scaler + epoch, so a disconnected run resumes exactly where it
  stopped. `train.py` writes `last.pt` atomically every epoch.

## Steps

1. **Open the notebook in Colab.** Go to colab.research.google.com → *GitHub* tab → sign in → pick
   `Lucas11223/cameragenie` → `notebooks/00_colab_setup.ipynb`. Set *Runtime → Change runtime type → T4 GPU*.
2. **Add a GitHub token** (needed while the repo is private): GitHub → Settings → Developer settings → Fine-grained
   tokens → new token with *Contents: read* on `cameragenie`. In Colab, 🔑 Secrets → add `GH_TOKEN`, toggle notebook access.
3. **Run sections 1-4.** Success looks like: GPU name `Tesla T4`; the sanity run prints one epoch row and
   `Sanity check finished OK.`; the resume cell prints `Resumed from .../last.pt at epoch 1`.
   Accuracy will be near chance (the images are random noise); that's expected.
4. Record "Phase 0 sanity check passed" with the date in `results.md` (row 0).

## Phase 1 prep: download CCT20 into Drive

Source: LILA BC public Google Cloud bucket (`gs://public-datasets-lila/caltechcameratraps/`).

| File | Size | Contents |
|---|---|---|
| `eccv_18_annotations.tar.gz` | 3 MB | 5 COCO-style JSONs: `train`, `cis_val`, `cis_test`, `trans_val`, `trans_test` |
| `eccv_18_all_images_sm.tar.gz` | 6.5 GB | ~57k JPGs resized to 1024px wide |

1. Make sure Google Drive has **at least 7 GB free** (free tier is 15 GB).
2. In the notebook, run section 5's first cell: `!bash scripts/download_cct20.sh {DATA_DRIVE}`.
   It uses `wget -c`, so if Colab disconnects, re-run it and it resumes. At the end it prints the MD5; it should be
   `8143c17aa2a12872b66f284ff211531f`.
3. Run the extract cell (every session). You should see ~57,864 images in `/content/data/eccv_18_all_images_sm`.
4. Run the splits cell. Expected output: 13,816 train, 3,214 val, 15,826 test_seen, 1,664 val_unseen,
   23,266 test_unseen (57,786 total), with 78 multi-label images dropped and 270 val images moved to train because of burst leakage.
5. Run the tests cell; all tests should pass, including `test_real_cct20_has_no_leakage`.

Manual alternative (no notebook): the same files can be fetched in a browser from
`https://storage.googleapis.com/public-datasets-lila/caltechcameratraps/eccv_18_all_images_sm.tar.gz` and uploaded
to Drive, but uploading 6.5 GB from a laptop is much slower than letting Colab pull it directly.
