# Roadmap

| Phase | Days | Goal | Deliverable | Status |
|---|---|---|---|---|
| 0 Setup | 1 | Repo, environment, Colab + Drive working | ResNet-18 sanity run with checkpoint/resume | ✅ done (verified on Colab 2026-12-15) |
| 1 Data and EDA | 2-3 | Load CCT20, explore it, build leak-free splits | `splits.csv`, `01_eda.ipynb`, split tests | ✅ code + metadata EDA done; run `01_eda.ipynb` for the pixel checks |
| 2 Baseline | 4-6 | ResNet-50 linear probe, then full fine-tune | First results row | ✅ run 3 (splits v2) is the reference |
| 3 Improvements | 7-10 | 2-3 single-change ablations | Ablation table | ✅ ConvNeXt-Tiny adopted (+1.8 pts unseen); others no gain at unseen cameras |
| 4 Failure analysis | 11-13 | Metrics, confusion matrix, night/empty/small slices | `03_failure_analysis.ipynb`, figures | 🔄 notebook ready (CPU only); waiting on run 7 |
| 5 Ontario (optional) | 14-15 | Zero-shot and fine-tuned test on Ontario photos | README section | ☐ |
| 6 Ship | 16-18 | README, demo, public repo | Pinned public repo | ☐ |

Phase guides: [Phase 0 setup and data download](PHASE0_SETUP.md) · [Phases 1-2: EDA and baseline](PHASE1_2.md).
