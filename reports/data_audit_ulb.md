# FraudShield AI — Data Audit Report (`ulb`)

- **Generated (UTC):** `2026-12-15T09:06:29Z`
- **Sample Mode:** `False`
- **Temporal Leakage Assertion:** **PASS**

## 1. Ingestion & Hygiene Summary

| Metric | Value |
| :--- | ---: |
| Raw Row Count | 284,807 |
| Exact Duplicates Dropped | 1,081 |
| Quarantined Rows (Total) | 0 |
| Clean Rows Retained | 283,726 |

### Dropped Columns
- **Dropped PII / Leaky Columns:** None
- **Dropped Unnamed Index Columns:** None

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
| `train` | 198,609 | 70.00% | 1970-01-01 00:00:00 UTC | 1970-01-02 12:55:06 UTC | 366 | 0.1843% |
| `val` | 42,560 | 15.00% | 1970-01-02 12:55:07 UTC | 1970-01-02 18:02:00 UTC | 55 | 0.1292% |
| `test` | 42,557 | 15.00% | 1970-01-02 18:02:01 UTC | 1970-01-02 23:59:52 UTC | 52 | 0.1222% |

### Temporal Leakage Verification
- **Result:** **PASS**
- `max(train.unix_time)` (`132906`) < `min(val.unix_time)` (`132907`): `True`
- `max(val.unix_time)` (`151320`) < `min(test.unix_time)` (`151321`): `True`

## 3. Amount Distribution by Target Class

| Class | Count | Min | Median | P95 | P99 | Max |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `target=0` | 283,253 | 0.00 | 22.00 | 365.00 | 1,018.06 | 25,691.16 |
| `target=1` | 473 | 0.00 | 9.82 | 655.82 | 1,364.14 | 2,125.87 |

## 4. Null Counts per Column

| Column | Null Count |
| :--- | ---: |
| `event_timestamp` | 0 |
| `unix_time` | 0 |
| `amount` | 0 |
| `target` | 0 |
| `V1` | 0 |
| `V2` | 0 |
| `V3` | 0 |
| `V4` | 0 |
| `V5` | 0 |
| `V6` | 0 |
| `V7` | 0 |
| `V8` | 0 |
| `V9` | 0 |
| `V10` | 0 |
| `V11` | 0 |
| `V12` | 0 |
| `V13` | 0 |
| `V14` | 0 |
| `V15` | 0 |
| `V16` | 0 |
| `V17` | 0 |
| `V18` | 0 |
| `V19` | 0 |
| `V20` | 0 |
| `V21` | 0 |
| `V22` | 0 |
| `V23` | 0 |
| `V24` | 0 |
| `V25` | 0 |
| `V26` | 0 |
| `V27` | 0 |
| `V28` | 0 |
