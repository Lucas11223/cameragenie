# Results log

Only real numbers from real runs go here. `TBD` means not run yet.
Headline metric: **macro-F1 on test_unseen** (unseen camera locations). Accuracy alone is misleading on this imbalanced set.
Top-1 and macro-F1 are on labelled images of the classes the model was trained on.

| # | Date | Config | Splits | Change vs previous | val macro-F1 | test_seen top-1 | test_seen macro-F1 | test_unseen top-1 | test_unseen macro-F1 | Notes |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 2026-12-15 | sanity.yaml | n/a | Phase 0 pipeline check (FakeData) | n/a | n/a | n/a | n/a | n/a | passed on Colab T4; checkpoint written to Drive |
| 1 | 2026-12-15 | resnet50_baseline.yaml | v1 | ResNet-50 linear probe, 3 epochs | 0.554 | not evaluated | not evaluated | not evaluated | not evaluated | best probe epoch; fine-tune started from it |
| 2 | 2026-12-15 | resnet50_baseline.yaml | v1 | + full fine-tune, 12 epochs | 0.788 (inflated, see note) | 0.703 | 0.565 | 0.571 | 0.382 | 15 classes; val leaks by time, so val is optimistic |
| 3 | 2026-12-15 | resnet50_baseline_v2.yaml | v2 | same model, leak-free val, empty is a 16th class | 0.640 | 0.659 | 0.525 | 0.535 | 0.358 | **reference baseline for Phase 3**; animals only: test_unseen top-1 0.553, macro-F1 0.362 |
| 4 | 2026-12-27 | p3_balanced_sampler.yaml | v2 | class-balanced sampling | 0.674 | 0.647 | 0.593 | 0.533 | 0.351 | macro-F1 +0.067 at seen cameras, none at unseen |
| 5 | 2026-12-16 | p3_grayscale_aug.yaml | v2 | random grayscale p=0.3 | 0.636 | 0.681 | 0.549 | 0.527 | 0.358 | +2.2 pts at seen cameras, no gain at unseen cameras |
| 6 | 2026-12-27 | p3_convnext_tiny.yaml | v2 | ConvNeXt-Tiny backbone | 0.730 | 0.714 | 0.625 | **0.552** | **0.391** | **best so far**: +1.8 pts / +0.032 at unseen cameras |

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

## Run 3 notes (ResNet-50 baseline, splits v2)

- **Validation is now honest.** Val top-1 0.737 vs test_seen 0.659 (gap 8 points, down from 17 with the leaky v1 val).
- **Run 3 is the reference for every Phase 3 ablation:** test_unseen top-1 0.535, macro-F1 0.358 (16 classes).
- **Why it's lower than run 2 (0.571 / 0.382):** v2 also scores 1,778 empty frames as a class (empty F1 0.31 on
  test_unseen), and the model now labels 5.6% of animal images "empty" (1,201 of 21,488). On animal images only,
  top-1 is 0.553 vs 0.571 and macro-F1 over animal classes 0.362 vs 0.382. Rows 2 and 3 are not directly comparable;
  row 3 is the honest one.
- **Empty is the hardest new class:** recall 0.41 at seen cameras, 0.31 at unseen. Empties are mostly predicted as
  rabbit (19%), opossum (18%) or squirrel (13%). A detector stage (MegaDetector) is still the likely fix.
- **The opossum fallback weakened** at unseen cameras: rodent → opossum 66% (was 90%), rabbit → opossum 20% (was
  35%). Skunk → opossum stayed at 34%.
- **Night still beats day:** test_unseen 0.560 at night vs 0.501 by day (timestamp).
- **Overfitting is clear:** val loss was lowest after fine-tune epoch 1 (0.874) and rose to 1.239 by epoch 12, while
  val macro-F1 crept up to its best at epoch 9 (0.640). Train accuracy reached 0.967.

## Run 5 notes (grayscale augmentation, vs run 3)

- **No gain where it matters.** test_unseen top-1 0.527 vs 0.535 (−0.7 pts), macro-F1 0.358 vs 0.358 (no change).
- **A small gain at seen cameras:** test_seen top-1 0.681 vs 0.659 (+2.2 pts), macro-F1 0.549 vs 0.525 (+0.024), with
  every common class up 0.01-0.07 F1 except rodent.
- **Night vs day gap unchanged** at unseen cameras (0.549 night vs 0.498 day; run 3: 0.560 vs 0.500), so removing colour
  did not make daytime frames generalise better.
- One seed per run, so differences of 1-2 points may be noise. Verdict: not adopted as the default; colour cues are not
  the main reason the model fails at new cameras.

## Phase 3 ablation summary (all vs run 3, one change each, one seed each)

| Change | Unseen cameras: Δ top-1 / Δ macro-F1 | Seen cameras: Δ top-1 / Δ macro-F1 | Verdict |
|---|---|---|---|
| ConvNeXt-Tiny backbone (run 6) | **+1.8 pts / +0.032** | +5.5 pts / +0.100 | **adopted** as the model going forward |
| Class-balanced sampling (run 4) | −0.1 pts / −0.007 | −1.2 pts / +0.067 | helps rare classes at seen cameras only; not adopted |
| Grayscale augmentation (run 5) | −0.7 pts / +0.000 | +2.2 pts / +0.024 | not adopted |

- **Only the backbone helped at new cameras, and it helped seen cameras three times as much**, so the seen-to-unseen
  gap grew from 12.4 to 16.2 points. Better features mostly fit the familiar backgrounds better.
- ConvNeXt-Tiny gains at unseen cameras: skunk F1 +0.18, dog +0.05, bobcat +0.05, rabbit +0.05; badger gets its first
  correct predictions (F1 0.13). Rodent stays at 0 (84% predicted as opossum); bird stays at 0.08 (42% → squirrel).
- Its validation macro-F1 plateaued at ~0.73 from fine-tune epoch 2, so 12 epochs is more than it needs.
- Balanced sampling lifted seen-camera rare classes (macro-F1 0.525 → 0.593) at the cost of common-class accuracy, but
  none of that carried to unseen cameras: rebalancing doesn't fix a domain shift.
- Empty frames remain unsolved by every variant (test_unseen empty F1 0.31-0.32).
