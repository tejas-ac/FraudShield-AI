# FraudShield AI — Data Audit Report (`sparkov`)

- **Generated (UTC):** `2026-12-14T15:51:33Z`
- **Sample Mode:** `True`
- **Temporal Leakage Assertion:** **PASS**

## 1. Ingestion & Hygiene Summary

| Metric | Value |
| :--- | ---: |
| Raw Row Count | 5,003 |
| Exact Duplicates Dropped | 3 |
| Quarantined Rows (Total) | 4 |
| Clean Rows Retained | 4,996 |

### Dropped Columns
- **Dropped PII / Leaky Columns:** `first`, `last`, `street`, `trans_num`, `cc_num`
- **Dropped Unnamed Index Columns:** `''`

### Quarantined Rows by Reason

| Quarantine Reason | Row Count |
| :--- | ---: |
| `null_target` | 0 |
| `non_binary_target` | 1 |
| `null_amount` | 0 |
| `nan_amount` | 1 |
| `inf_amount` | 1 |
| `negative_amount` | 1 |

## 2. Chronological Split Summary (70 / 15 / 15)

| Split | Rows | % of Total | Start (UTC) | End (UTC) | Fraud Count | Fraud Rate (%) |
| :--- | ---: | ---: | :--- | :--- | ---: | ---: |
| `train` | 3,497 | 70.00% | 2019-01-01 00:00:00 UTC | 2019-01-13 23:06:40 UTC | 67 | 1.9159% |
| `val` | 750 | 15.01% | 2019-01-13 23:15:51 UTC | 2019-01-16 06:40:54 UTC | 8 | 1.0667% |
| `test` | 749 | 14.99% | 2019-01-16 06:46:57 UTC | 2019-01-18 13:35:40 UTC | 15 | 2.0027% |

### Temporal Leakage Verification
- **Result:** **PASS**
- `max(train.unix_time)` (`1547420800`) < `min(val.unix_time)` (`1547421351`): `True`
- `max(val.unix_time)` (`1547620854`) < `min(test.unix_time)` (`1547621217`): `True`

## 3. Amount Distribution by Target Class

| Class | Count | Min | Median | P95 | P99 | Max |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `target=0` | 4,906 | 0.97 | 32.97 | 150.00 | 301.41 | 738.08 |
| `target=1` | 90 | 222.22 | 826.78 | 1,393.63 | 1,441.13 | 1,446.68 |

## 4. Null Counts per Column

| Column | Null Count |
| :--- | ---: |
| `event_timestamp` | 0 |
| `unix_time` | 0 |
| `account_id` | 0 |
| `amount` | 0 |
| `target` | 0 |
| `merchant` | 0 |
| `category` | 0 |
| `lat` | 0 |
| `long` | 0 |
| `merch_lat` | 0 |
| `merch_long` | 0 |
| `city_pop` | 0 |
| `dob` | 0 |
| `gender` | 0 |
| `state` | 0 |
| `zip` | 0 |
