# FraudShield AI — Day 05 Decision, Explainability & Drift Report (`sparkov`)

## 1. Cost-Sensitive 3-Tier Decision Policy

- **Review threshold:** `0.006225`  |  **Block threshold:** `0.095859` (selected on `val` only)
- **Cost assumptions (illustrative):** investigation ₹150, false-block friction ₹300, review recovery 85%, FX ×84, review cap 5%

| Split | APPROVE | REVIEW | BLOCK | Review rate | Fraud capture | False-block rate | Baseline loss (₹) | Policy cost (₹) | Savings (₹) | Savings % |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `val` | 275,260 | 1,226 | 1,373 | 0.44% | 98.85% | 0.0662% | 54,598,206 | 390,972 | 54,207,234 | 99.28% |
| `test` | 275,709 | 1,095 | 1,055 | 0.39% | 99.03% | 0.0571% | 40,601,067 | 383,650 | 40,217,417 | 99.06% |

> Savings are relative to a do-nothing baseline under an illustrative INR cost matrix.

## 2. Top 10 Global SHAP Fraud Drivers (`lightgbm_hybrid`, 5,000 stratified `val` rows)

| Rank | Feature | Label | Mean \|SHAP\| |
| ---: | :--- | :--- | ---: |
| 1 | `amount` | Transaction Amount | 3.7993 |
| 2 | `category` | Merchant Category | 1.7882 |
| 3 | `hour_cos` | Hour Cos | 1.0001 |
| 4 | `city_pop` | City Population | 0.9634 |
| 5 | `prev_amount` | Previous Transaction Amount | 0.9502 |
| 6 | `amt_mean_24h` | Amt Mean 24H | 0.9185 |
| 7 | `txn_hour` | Transaction Hour | 0.8924 |
| 8 | `ae_anomaly_score` | Autoencoder Behavioural Anomaly Score | 0.8137 |
| 9 | `category_fraud_rate` | Category Historical Fraud Rate | 0.7689 |
| 10 | `cardholder_age` | Cardholder Age | 0.7642 |

- Additivity check: **PASS** (max abs error `2.01e-13`)

## 3. Top 10 Features by Train-vs-Test PSI

| Rank | Feature | PSI | Status |
| ---: | :--- | ---: | :--- |
| 1 | `category_fraud_rate` | 1.2470 | 🔴 SIGNIFICANT_DRIFT |
| 2 | `is_new_merchant_for_user` | 0.5664 | 🔴 SIGNIFICANT_DRIFT |
| 3 | `txn_count_7d` | 0.2021 | 🟠 MODERATE_DRIFT |
| 4 | `merchant_fraud_rate` | 0.1795 | 🟠 MODERATE_DRIFT |
| 5 | `merchant_txn_count_24h` | 0.1686 | 🟠 MODERATE_DRIFT |
| 6 | `txn_count_24h` | 0.1230 | 🟠 MODERATE_DRIFT |
| 7 | `amt_sum_7d` | 0.1185 | 🟠 MODERATE_DRIFT |
| 8 | `amt_sum_24h` | 0.0753 | 🟢 STABLE |
| 9 | `txn_dayofweek` | 0.0555 | 🟢 STABLE |
| 10 | `dow_sin` | 0.0555 | 🟢 STABLE |

- **Train-vs-val summary:** {'STABLE': 41, 'MODERATE_DRIFT': 1, 'SIGNIFICANT_DRIFT': 2}
- **Train-vs-test summary:** {'STABLE': 37, 'MODERATE_DRIFT': 5, 'SIGNIFICANT_DRIFT': 2}
- **Score drift (`fraud_prob`, val → test):** PSI `0.0059` — 🟢 STABLE
- Bands: `<0.10` STABLE, `0.10–0.25` MODERATE_DRIFT, `>=0.25` SIGNIFICANT_DRIFT.
