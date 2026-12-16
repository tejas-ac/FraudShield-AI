# FraudShield AI — Model Benchmark Report (`ulb`)

- **Generated (UTC):** `2026-12-16T08:45:55Z`
- **Untouched Test Set:** `42,557` transactions (`52` confirmed frauds)

## 1. Champion Highlights (Untouched Test Split)

- **Top Test PR-AUC:** `calibrated_hybrid_ensemble` (**`0.76919`**)
- **Top Precision@100:** **`0.4000`** (`catboost_hybrid`, `logistic_regression_baseline`)
- **Lowest (Best) Test Brier Score:** `calibrated_hybrid_ensemble` (**`0.000423`**)
- **Fastest Single-Row Inference:** `lightgbm_hybrid` (**`0.1394 ms`**)

## 2. Full Model Leaderboard

| Rank | Model | Val PR-AUC | Test PR-AUC | ROC-AUC | P@100 | Recall@1%FPR | Test F1 | Brier Score | FP / FN | Train (s) | Latency (ms) |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `calibrated_hybrid_ensemble` | 0.86081 | **0.76919** | 0.97903 | 0.3900 | 0.84615 | **0.80000** | **0.000423** | 5 / 14 | 6.52 | 7.7120 |
| 2 | `xgboost_hybrid` | 0.86090 | 0.76730 | 0.97786 | 0.3900 | 0.84615 | **0.80000** | 0.000547 | 5 / 14 | 13.67 | 0.6427 |
| 3 | `catboost_hybrid` | 0.83356 | 0.76021 | 0.96844 | **0.4000** | 0.80769 | 0.79121 | 0.007480 | 3 / 16 | 6.36 | 0.7169 |
| 4 | `logistic_regression_baseline` | 0.84008 | 0.72858 | 0.98015 | **0.4000** | 0.80769 | 0.75862 | 0.035986 | 2 / 19 | 4.05 | 0.6906 |
| 5 | `lightgbm_hybrid` | 0.66277 | 0.57856 | 0.88333 | 0.3900 | 0.78846 | 0.71264 | 0.010177 | 4 / 21 | 2.54 | **0.1394** |
| 6 | `pytorch_autoencoder_unsupervised` | 0.02386 | 0.04476 | 0.94619 | 0.0600 | 0.50000 | 0.11468 | 0.071199 | 359 / 27 | 8.40 | 0.5083 |

## 3. Probability Calibration & Blending Summary

- **Validation-Optimal Simplex Weights:** `lgbm=0.0000` (`isotonic`), `xgb=0.9478` (`platt`), `catboost=0.0522` (`platt`)
- **Ensemble Brier Score Reduction:** Val `0.000362` -> **`0.000299`** | Test `0.000575` -> **`0.000423`**
