# Results log

Only real numbers from real runs go here. `TBD` means not run yet.
Headline metric: **macro-F1 on test_unseen** (unseen camera locations). Accuracy alone is misleading on this imbalanced set.

| # | Date | Config | Change vs previous | val macro-F1 | test_seen top-1 | test_seen macro-F1 | test_unseen top-1 | test_unseen macro-F1 | Notes |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 2026-12-15 | sanity.yaml | Phase 0 pipeline check (FakeData) | n/a | n/a | n/a | n/a | n/a | passed on Colab T4; checkpoint written to Drive |
| 1 | TBD | resnet50_baseline.yaml | linear probe | TBD | TBD | TBD | TBD | TBD | |
| 2 | TBD | resnet50_baseline.yaml | full fine-tune | TBD | TBD | TBD | TBD | TBD | |
