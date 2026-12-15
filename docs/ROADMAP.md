# Roadmap

| Phase | Days | Goal | Deliverable | Status |
|---|---|---|---|---|
| 0 Setup | 1 | Repo, environment, Colab + Drive working | ResNet-18 sanity run with checkpoint/resume | ✅ code done, run it in Colab |
| 1 Data and EDA | 2-3 | Load CCT20, explore it, build leak-free splits | `splits.csv`, `01_eda.ipynb`, split tests | ⏳ splits.py done, EDA next |
| 2 Baseline | 4-6 | ResNet-50 linear probe, then full fine-tune | First results row | ☐ |
| 3 Improvements | 7-10 | 2-3 single-change ablations | Ablation table | ☐ |
| 4 Failure analysis | 11-13 | Metrics, confusion matrix, night/empty/small slices | `03_failure_analysis.ipynb`, figures | ☐ |
| 5 Ontario (optional) | 14-15 | Zero-shot and fine-tuned test on Ontario photos | README section | ☐ |
| 6 Ship | 16-18 | README, demo, public repo | Pinned public repo | ☐ |

Phase guides: [Phase 0 and Phase 1 data steps](PHASE0_SETUP.md).
