# FraudShield AI — Model Benchmark Report (`sparkov`)

- **Generated (UTC):** `2026-12-15T14:21:46Z`
- **Untouched Test Set:** `277,859` transactions (`924` confirmed frauds)

## 1. Champion Highlights (Untouched Test Split)

- **Top Test PR-AUC:** `calibrated_hybrid_ensemble` (**`0.98330`**)
- **Top Precision@100:** **`1.0000`** (`calibrated_hybrid_ensemble`, `lightgbm_hybrid`, `xgboost_hybrid`, `catboost_hybrid`, `lightgbm_smote_ablation`)
- **Lowest (Best) Test Brier Score:** `calibrated_hybrid_ensemble` (**`0.000223`**)
- **Fastest Single-Row Inference:** `lightgbm_smote_ablation` (**`0.4501 ms`**)

## 2. Full Model Leaderboard

| Rank | Model | Val PR-AUC | Test PR-AUC | ROC-AUC | P@100 | Recall@1%FPR | Test F1 | Brier Score | FP / FN | Train (s) | Latency (ms) |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `calibrated_hybrid_ensemble` | 0.98230 | **0.98330** | 0.99941 | **1.0000** | 0.99134 | **0.95960** | **0.000223** | 16 / 57 | 28.09 | 3.5309 |
| 2 | `lightgbm_hybrid` | 0.98154 | 0.98203 | 0.99943 | **1.0000** | 0.99134 | 0.95845 | 0.000228 | 16 / 59 | 164.89 | 1.3777 |
| 3 | `xgboost_hybrid` | 0.98243 | 0.98166 | 0.99936 | **1.0000** | 0.99026 | 0.95619 | 0.000270 | 29 / 51 | 251.19 | 1.6862 |
| 4 | `catboost_hybrid` | 0.97350 | 0.97419 | 0.99872 | **1.0000** | 0.98918 | 0.93206 | 0.001589 | 27 / 94 | 182.01 | 0.7264 |
| 5 | `lightgbm_smote_ablation` | 0.96416 | 0.96733 | 0.99763 | **1.0000** | 0.98268 | 0.92845 | 0.000428 | 42 / 87 | 36.69 | **0.4501** |
| 6 | `pytorch_autoencoder_unsupervised` | 0.56266 | 0.47725 | 0.93166 | 0.9500 | 0.64177 | 0.47064 | N/A | 691 / 427 | 49.85 | 0.6704 |
| 7 | `logistic_regression_baseline` | 0.42295 | 0.38316 | 0.98016 | 0.5400 | 0.83550 | 0.51436 | N/A | 783 / 333 | 14.64 | 25.9637 |

## 3. Probability Calibration & Blending Summary

- **Validation-Optimal Simplex Weights:** `lgbm=0.4222` (`isotonic`), `xgb=0.4755` (`isotonic`), `catboost=0.1023` (`isotonic`)
- **Ensemble Brier Score Reduction:** Val `0.000340` -> **`0.000309`** | Test `0.000245` -> **`0.000223`**

## 4. Class-Weighting vs. SMOTE Ablation (Chawla et al., 2002)

- `lightgbm_hybrid` (full-train class weighting) vs. `lightgbm_smote_ablation` (stratified `<=200k` train subsample + `SMOTE(0.1)`): **`+0.01470` Test PR-AUC** and **`+0.03000` Test F1** (`FP/FN`: `16/59` vs. `42/87`).
