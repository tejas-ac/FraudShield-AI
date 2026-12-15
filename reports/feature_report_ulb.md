# FraudShield AI — Day 02 Feature Engineering Report (`ulb`)

- **Generated (UTC):** `2026-12-15T10:10:00Z`
- **Total Model Features:** **46** (`46` numeric + `0` categorical)
- **Null / NaN / Inf Verification:** **PASS**
- **Offline Build Runtime:** `N/A`
- **Total Feature Parquet Footprint:** `71.520 MB`

## 1. Split Hygiene & Storage Summary

| Split | Rows | File Size (MB) | Nulls | NaNs | Infs | Status |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `train` | 198,609 | 50.125 | 0 | 0 | 0 | **PASS** |
| `val` | 42,560 | 10.669 | 0 | 0 | 0 | **PASS** |
| `test` | 42,557 | 10.726 | 0 | 0 | 0 | **PASS** |

## 2. Top 15 Features Ranked by Fraud Separation on `train`

Ranked by absolute point-biserial correlation $|r_{pb}|$ between feature and `target` on `train`:

| Rank | Feature | $r_{pb}$ | $|r_{pb}|$ | Mean (`target=0`) | Mean (`target=1`) | Median (`target=0`) | Median (`target=1`) | Mean Lift (`1/0`) |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `V17` | -0.3685 | 0.3685 | 0.0411 | -7.5349 | -0.0331 | -6.2908 | -183.530x |
| 2 | `V14` | -0.3146 | 0.3146 | 0.0647 | -7.0038 | 0.0763 | -6.7650 | -108.317x |
| 3 | `V12` | -0.2655 | 0.2655 | -0.0583 | -6.7954 | 0.1136 | -6.2604 | 116.622x |
| 4 | `V10` | -0.2435 | 0.2435 | -0.0011 | -6.1140 | -0.0993 | -4.9253 | 5526.044x |
| 5 | `V3` | -0.2301 | 0.2301 | 0.3374 | -7.3688 | 0.4948 | -4.8683 | -21.838x |
| 6 | `V16` | -0.2222 | 0.2222 | 0.0041 | -4.5668 | 0.0641 | -3.9831 | -1113.544x |
| 7 | `V7` | -0.2186 | 0.2186 | -0.0372 | -6.1766 | -0.0085 | -3.5049 | 165.999x |
| 8 | `V11` | +0.1637 | 0.1637 | 0.1189 | 4.0847 | 0.0635 | 3.7797 | 34.350x |
| 9 | `V4` | +0.1418 | 0.1418 | 0.0644 | 4.6842 | 0.0720 | 4.2788 | 72.695x |
| 10 | `V18` | -0.1326 | 0.1326 | -0.0296 | -2.6226 | -0.0358 | -2.2052 | 88.594x |
| 11 | `V1` | -0.1209 | 0.1209 | -0.0895 | -5.3855 | -0.0840 | -2.7482 | 60.175x |
| 12 | `V5` | -0.1194 | 0.1194 | -0.1030 | -3.8820 | -0.1677 | -2.0461 | 37.705x |
| 13 | `V2` | +0.1053 | 0.1053 | -0.0078 | 3.9604 | 0.0785 | 2.8370 | -508.442x |
| 14 | `V9` | -0.1027 | 0.1027 | 0.0119 | -2.6974 | -0.0739 | -2.3403 | -227.229x |
| 15 | `V6` | -0.0491 | 0.0491 | 0.0478 | -1.4542 | -0.2192 | -1.4166 | -30.395x |

## 3. Frozen Entity-Risk Coverage & Cold-Start Fallback Rates

- *No discrete entity risk columns (`merchant` / `category`) in this dataset schema.*
