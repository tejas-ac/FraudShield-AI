# FraudShield AI — Data Audit Report (`sparkov`)

- **Generated (UTC):** `2026-12-15T09:39:45Z`
- **Sample Mode:** `False`
- **Temporal Leakage Assertion:** **PASS**

## 1. Ingestion & Hygiene Summary

| Metric | Value |
| :--- | ---: |
| Raw Row Count | 1,852,394 |
| Exact Duplicates Dropped | 0 |
| Quarantined Rows (Total) | 0 |
| Clean Rows Retained | 1,852,394 |

### Dropped Columns
- **Dropped PII / Leaky Columns:** `first`, `last`, `street`, `trans_num`, `cc_num`
- **Dropped Unnamed Index Columns:** `''`

### Quarantined Rows by Reason

| Quarantine Reason | Row Count |
| :--- | ---: |
| `null_target` | 0 |
| `non_binary_target` | 0 |
| `null_amount` | 0 |
| `nan_amount` | 0 |
| `inf_amount` | 0 |
| `negative_amount` | 0 |

## 2. Chronological Split Summary (70 / 15 / 15)

| Split | Rows | % of Total | Start (UTC) | End (UTC) | Fraud Count | Fraud Rate (%) |
| :--- | ---: | ---: | :--- | :--- | ---: | ---: |
| `train` | 1,296,676 | 70.00% | 2019-01-01 00:00:18 UTC | 2020-06-21 12:14:25 UTC | 7,506 | 0.5789% |
| `val` | 277,859 | 15.00% | 2020-06-21 12:14:33 UTC | 2020-10-03 00:59:48 UTC | 1,221 | 0.4394% |
| `test` | 277,859 | 15.00% | 2020-10-03 00:59:59 UTC | 2020-12-31 23:59:34 UTC | 924 | 0.3325% |

### Temporal Leakage Verification
- **Result:** **PASS**
- `max(train.unix_time)` (`1592741665`) < `min(val.unix_time)` (`1592741673`): `True`
- `max(val.unix_time)` (`1601686788`) < `min(test.unix_time)` (`1601686799`): `True`

## 3. Amount Distribution by Target Class

| Class | Count | Min | Median | P95 | P99 | Max |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `target=0` | 1,842,743 | 1.00 | 47.24 | 189.59 | 484.91 | 28,948.90 |
| `target=1` | 9,651 | 1.06 | 390.00 | 1,084.09 | 1,175.85 | 1,376.04 |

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
