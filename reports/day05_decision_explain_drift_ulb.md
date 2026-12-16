# FraudShield AI — Day 05 Decision, Explainability & Drift Report (`ulb`)

## 1. Cost-Sensitive 3-Tier Decision Policy

- **Review threshold:** `0.070000`  |  **Block threshold:** `0.072441` (selected on `val` only)
- **Cost assumptions (illustrative):** investigation ₹150, false-block friction ₹300, review recovery 85%, FX ×84, review cap 5%

| Split | APPROVE | REVIEW | BLOCK | Review rate | Fraud capture | False-block rate | Baseline loss (₹) | Policy cost (₹) | Savings (₹) | Savings % |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `val` | 42,498 | 0 | 62 | 0.00% | 83.64% | 0.0376% | 705,273 | 18,641 | 686,633 | 97.36% |
| `test` | 42,486 | 0 | 71 | 0.00% | 75.00% | 0.0753% | 518,186 | 208,882 | 309,304 | 59.69% |

> Savings are relative to a do-nothing baseline under an illustrative INR cost matrix.

## 2. Top 10 Global SHAP Fraud Drivers (`lightgbm_hybrid`, 5,000 stratified `val` rows)

| Rank | Feature | Label | Mean \|SHAP\| |
| ---: | :--- | :--- | ---: |
| 1 | `V14` | V14 | 0.4015 |
| 2 | `V4` | V4 | 0.1883 |
| 3 | `V12` | V12 | 0.1768 |
| 4 | `amount` | Transaction Amount | 0.1607 |
| 5 | `ae_anomaly_score` | Autoencoder Behavioural Anomaly Score | 0.1265 |
| 6 | `global_amt_mean_6h` | Global Amt Mean 6H | 0.1048 |
| 7 | `V10` | V10 | 0.0994 |
| 8 | `global_txn_count_6h` | Global Txn Count 6H | 0.0814 |
| 9 | `V3` | V3 | 0.0803 |
| 10 | `V2` | V2 | 0.0717 |

- Additivity check: **PASS** (max abs error `1.07e-14`)

## 3. Top 10 Features by Train-vs-Test PSI

| Rank | Feature | PSI | Status |
| ---: | :--- | ---: | :--- |
| 1 | `global_amt_mean_24h` | 12.4338 | 🔴 SIGNIFICANT_DRIFT |
| 2 | `txn_dayofweek` | 10.7417 | 🔴 SIGNIFICANT_DRIFT |
| 3 | `dow_sin` | 10.7417 | 🔴 SIGNIFICANT_DRIFT |
| 4 | `dow_cos` | 10.7417 | 🔴 SIGNIFICANT_DRIFT |
| 5 | `global_txn_count_24h` | 9.5956 | 🔴 SIGNIFICANT_DRIFT |
| 6 | `txn_hour` | 8.5349 | 🔴 SIGNIFICANT_DRIFT |
| 7 | `global_amt_mean_1h` | 7.5454 | 🔴 SIGNIFICANT_DRIFT |
| 8 | `global_txn_count_6h` | 6.7233 | 🔴 SIGNIFICANT_DRIFT |
| 9 | `hour_cos` | 6.6317 | 🔴 SIGNIFICANT_DRIFT |
| 10 | `hour_sin` | 6.4692 | 🔴 SIGNIFICANT_DRIFT |

- **Train-vs-val summary:** {'STABLE': 19, 'MODERATE_DRIFT': 10, 'SIGNIFICANT_DRIFT': 19}
- **Train-vs-test summary:** {'STABLE': 19, 'MODERATE_DRIFT': 9, 'SIGNIFICANT_DRIFT': 20}
- **Score drift (`fraud_prob`, val → test):** PSI `0.0114` — 🟢 STABLE
- Bands: `<0.10` STABLE, `0.10–0.25` MODERATE_DRIFT, `>=0.25` SIGNIFICANT_DRIFT.
