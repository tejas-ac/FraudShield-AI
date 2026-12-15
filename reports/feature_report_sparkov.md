# FraudShield AI — Day 02 Feature Engineering Report (`sparkov`)

- **Generated (UTC):** `2026-12-15T10:09:57Z`
- **Total Model Features:** **45** (`42` numeric + `3` categorical)
- **Null / NaN / Inf Verification:** **PASS**
- **Offline Build Runtime:** `40.602 s`
- **Total Feature Parquet Footprint:** `236.297 MB`

## 1. Split Hygiene & Storage Summary

| Split | Rows | File Size (MB) | Nulls | NaNs | Infs | Status |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `train` | 1,296,676 | 168.540 | 0 | 0 | 0 | **PASS** |
| `val` | 277,859 | 33.705 | 0 | 0 | 0 | **PASS** |
| `test` | 277,859 | 34.052 | 0 | 0 | 0 | **PASS** |

## 2. Top 15 Features Ranked by Fraud Separation on `train`

Ranked by absolute point-biserial correlation $|r_{pb}|$ between feature and `target` on `train`:

| Rank | Feature | $r_{pb}$ | $|r_{pb}|$ | Mean (`target=0`) | Mean (`target=1`) | Median (`target=0`) | Median (`target=1`) | Mean Lift (`1/0`) |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `amt_sum_1h` | +0.3153 | 0.3153 | 12.2357 | 413.6924 | 0.0000 | 0.0000 | 33.810x |
| 2 | `amt_sum_6h` | +0.3112 | 0.3112 | 70.9296 | 956.5362 | 9.1200 | 590.9350 | 13.486x |
| 3 | `amt_sum_24h` | +0.2970 | 0.2970 | 265.6337 | 1,923.9357 | 171.1400 | 1,674.1550 | 7.243x |
| 4 | `amt_mean_24h` | +0.2627 | 0.2627 | 62.5402 | 425.7192 | 50.5650 | 438.7702 | 6.807x |
| 5 | `amt_max_1h` | +0.2584 | 0.2584 | 11.5751 | 289.8621 | 0.0000 | 0.0000 | 25.042x |
| 6 | `amt_mean_1h` | +0.2533 | 0.2533 | 10.6781 | 257.0218 | 0.0000 | 0.0000 | 24.070x |
| 7 | `amt_mean_7d` | +0.2332 | 0.2332 | 69.1963 | 213.5495 | 60.8211 | 175.5533 | 3.086x |
| 8 | `amt_mean_6h` | +0.2320 | 0.2320 | 38.8674 | 391.9526 | 7.5900 | 308.9950 | 10.084x |
| 9 | `amount` | +0.2194 | 0.2194 | 67.6671 | 531.3201 | 47.2800 | 396.5050 | 7.852x |
| 10 | `amt_max_6h` | +0.2027 | 0.2027 | 54.4614 | 505.5636 | 8.3200 | 356.5900 | 9.283x |
| 11 | `prev_amount` | +0.1927 | 0.1927 | 67.9025 | 474.7698 | 47.2600 | 327.5450 | 6.992x |
| 12 | `amt_max_24h` | +0.1574 | 0.1574 | 136.8504 | 746.3397 | 90.7000 | 907.6400 | 5.454x |
| 13 | `log_amount` | +0.1204 | 0.1204 | 3.5216 | 5.5687 | 3.8770 | 5.9852 | 1.581x |
| 14 | `amt_sum_7d` | +0.0869 | 0.0869 | 1,744.7811 | 3,341.0590 | 1,414.3800 | 3,089.2800 | 1.915x |
| 15 | `txn_count_1h` | +0.0807 | 0.0807 | 0.1867 | 0.6781 | 0.0000 | 0.0000 | 3.632x |

## 3. Frozen Entity-Risk Coverage & Cold-Start Fallback Rates

- **Frozen Train Global Fraud Prior (`p0`):** `0.005789` (Laplace smoothing `m = 20.0`)

| Entity | Split | Known in `train` | Distinct in Split | Distinct Seen (%) | Txn Coverage (%) | Cold-Start Fallback (%) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `merchant` | `val` | 693 | 693 | 100.00% | 100.00% | 0.0000% |
| `merchant` | `test` | 693 | 693 | 100.00% | 100.00% | 0.0000% |
| `category` | `val` | 14 | 14 | 100.00% | 100.00% | 0.0000% |
| `category` | `test` | 14 | 14 | 100.00% | 100.00% | 0.0000% |
