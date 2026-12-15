# Results log

Only real numbers from real runs go here. `TBD` means not run yet.
Headline metric: **macro-F1 on test_unseen** (unseen camera locations). Accuracy alone is misleading on this imbalanced set.
Top-1 and macro-F1 are on labelled images of the classes the model was trained on.

| # | Date | Config | Splits | Change vs previous | val macro-F1 | test_seen top-1 | test_seen macro-F1 | test_unseen top-1 | test_unseen macro-F1 | Notes |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 2026-12-15 | sanity.yaml | n/a | Phase 0 pipeline check (FakeData) | n/a | n/a | n/a | n/a | n/a | passed on Colab T4; checkpoint written to Drive |
| 1 | 2026-12-15 | resnet50_baseline.yaml | v1 | ResNet-50 linear probe, 3 epochs | 0.554 | not evaluated | not evaluated | not evaluated | not evaluated | best probe epoch; fine-tune started from it |
| 2 | 2026-12-15 | resnet50_baseline.yaml | v1 | + full fine-tune, 12 epochs | 0.788 (inflated, see note) | 0.703 | 0.565 | 0.571 | 0.382 | 15 classes; val leaks by time, so val is optimistic |
| 3 | TBD | resnet50_baseline_v2.yaml | v2 | same model, leak-free val, empty is a class | TBD | TBD | TBD | TBD | TBD | |

## Run 2 notes (ResNet-50 baseline, splits v1)

- **The seen-to-unseen drop is large:** top-1 falls 13.2 points (0.703 → 0.571) and macro-F1 falls 0.18 (0.565 → 0.382)
  on cameras the model never saw.
- **Validation was optimistic:** val top-1 0.876 against test_seen 0.703 at the same 10 cameras. 40.2% of val images
  were within 60 seconds of a training image at the same camera (one animal visit split across sequence ids),
  while test_seen images are a median 19 days from the nearest training image. Fixed in splits v2.
- **Fine-tuning matters:** the linear probe peaked at val macro-F1 0.554; full fine-tuning reached 0.788 on the same
  (leaky) val. Train accuracy reached 0.975 by epoch 12, so the model overfits; val loss bottomed at epoch 7.
- **"Opossum" is the fallback guess at new cameras.** On test_unseen, 90% of rodents, 35% of rabbits, 34% of skunks
  and 27% of bobcats were predicted as opossum, the largest training class.
- **Weakest classes on test_unseen (F1):** rodent 0.09 (recall 0.05), bird 0.14, rabbit 0.21 (precision 0.15),
  bobcat 0.32 (recall 0.22 on 2,329 images). Badger and fox were never predicted correctly (3-5 training images).
  Strongest: car 0.93, opossum 0.70, raccoon 0.66.
- **Expected confusions appear:** bobcat → cat 15% (test_unseen); coyote → bobcat 17% (test_seen); squirrel → rabbit
  22-32%; deer → rabbit 33% (test_seen).
- **Night was not harder:** top-1 at night (by timestamp) was higher than by day on every split (test_unseen 0.600 vs
  0.527). A likely reason, not yet tested: IR frames look alike across cameras, while daytime colour and background
  vary more. Phase 4 will check this with the pixel-based IR tag.
- **Small or edge-touching animals were not clearly harder** at this stage (test_unseen small 0.596 vs 0.560 not small).
- **Empty frames cannot be filtered by confidence:** mean top-class confidence was 0.72 on empty frames vs 0.81 on
  animal frames (test_unseen), too close to threshold.
- Training time on the T4: about 95 s per probe epoch and 113 s per fine-tune epoch.
