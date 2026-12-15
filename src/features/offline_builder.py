"""Offline feature engineering at million-row scale using out-of-core DuckDB SQL.

Implements Day 02 (Part A) of FraudShield AI:
1. Temporal & Periodic features (Bahnsen et al., 2016)
2. Strict trailing velocity / RFM windows over concatenated unsupervised history
   (`RANGE BETWEEN <w> PRECEDING AND 1 PRECEDING`)
3. Sequential lag & impossible-travel Haversine geospatial features (Jurgovsky et al., 2018)
4. Leakage-free APATE Laplace-smoothed entity risk features (`m = 20.0`, prior `p0` from
   `train` ONLY; strictly expanding `< unix_time` inside `train`; frozen lookup joined to
   `val` & `test`) plus unsupervised `merchant_txn_count_24h`.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb
import polars as pl

from src.config import DatasetName, Settings, get_logger, get_settings

logger = get_logger(__name__)

EARTH_RADIUS_KM: float = 6371.0088
LAPLACE_SMOOTHING_M: float = 20.0
RATIO_EPSILON: float = 1e-5
MAX_SECONDS_SINCE_LAST_TXN: float = 999_999.0
MAX_TRAVEL_SPEED_KMH: float = 10_000.0

SPARKOV_VELOCITY_WINDOWS: tuple[tuple[str, int], ...] = (
    ("1h", 3_600),
    ("6h", 21_600),
    ("24h", 86_400),
    ("7d", 604_800),
)

ULB_VELOCITY_WINDOWS: tuple[tuple[str, int], ...] = (
    ("1h", 3_600),
    ("6h", 21_600),
    ("24h", 86_400),
)

SPARKOV_NUMERIC_FEATURES: tuple[str, ...] = (
    # Raw numeric base features
    "amount",
    "city_pop",
    # Group 1: Temporal, periodic, demographic & amount transforms
    "txn_hour",
    "txn_dayofweek",
    "is_weekend",
    "is_night_txn",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "cardholder_age",
    "log_amount",
    "amount_cents_is_round",
    # Group 2: Strict trailing velocity / RFM (1h, 6h, 24h, 7d) + ratios
    "txn_count_1h",
    "amt_sum_1h",
    "amt_mean_1h",
    "amt_max_1h",
    "txn_count_6h",
    "amt_sum_6h",
    "amt_mean_6h",
    "amt_max_6h",
    "txn_count_24h",
    "amt_sum_24h",
    "amt_mean_24h",
    "amt_max_24h",
    "txn_count_7d",
    "amt_sum_7d",
    "amt_mean_7d",
    "amt_max_7d",
    "amt_to_24h_mean_ratio",
    "amt_to_7d_mean_ratio",
    # Group 3: Sequential lag & impossible-travel geospatial
    "is_first_txn",
    "seconds_since_last_txn",
    "prev_amount",
    "amt_diff_from_prev",
    "is_new_merchant_for_user",
    "home_to_merch_km",
    "prev_merch_to_curr_merch_km",
    "implied_travel_speed_kmh",
    # Group 4: Leakage-free entity risk & merchant spike
    "merchant_fraud_rate",
    "category_fraud_rate",
    "merchant_txn_count_24h",
)

SPARKOV_CATEGORICAL_FEATURES: tuple[str, ...] = (
    "category",
    "gender",
    "state",
)

SPARKOV_METADATA_COLUMNS: tuple[str, ...] = (
    "event_timestamp",
    "unix_time",
    "account_id",
    "merchant",
)

ULB_NUMERIC_FEATURES: tuple[str, ...] = (
    "amount",
    *(f"V{i}" for i in range(1, 29)),
    "txn_hour",
    "txn_dayofweek",
    "is_weekend",
    "is_night_txn",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "log_amount",
    "amount_cents_is_round",
    "global_txn_count_1h",
    "global_amt_mean_1h",
    "global_txn_count_6h",
    "global_amt_mean_6h",
    "global_txn_count_24h",
    "global_amt_mean_24h",
    "amt_to_global_24h_mean_ratio",
)


@dataclass(slots=True)
class OfflineFeatureBuildResult:
    """Paths and summary metrics emitted by `build_offline_features`."""

    dataset: DatasetName
    train_features_path: Path
    val_features_path: Path
    test_features_path: Path
    feature_schema_path: Path
    feature_state_parquet_path: Path
    feature_state_json_path: Path
    train_rows: int
    val_rows: int
    test_rows: int
    feature_count: int
    global_prior_p0: float
    elapsed_seconds: float


def _sql_quote_path(path: Path) -> str:
    """Return a single-quoted forward-slash path safe for DuckDB SQL literals."""
    escaped = path.resolve().as_posix().replace("'", "''")
    return f"'{escaped}'"


def _haversine_sql(lat1: str, lon1: str, lat2: str, lon2: str) -> str:
    """Return DuckDB SQL expression computing spherical Haversine distance in km."""
    return f"""
    (
        2.0 * {EARTH_RADIUS_KM} * ASIN(
            LEAST(
                1.0,
                SQRT(
                    POWER(SIN(RADIANS({lat2} - {lat1}) / 2.0), 2)
                    + COS(RADIANS({lat1})) * COS(RADIANS({lat2}))
                    * POWER(SIN(RADIANS({lon2} - {lon1}) / 2.0), 2)
                )
            )
        )
    )
    """.strip()


def _configure_duckdb(
    db_file: Path,
    spill_dir: Path,
    *,
    memory_limit: str,
    threads: int,
) -> duckdb.DuckDBPyConnection:
    """Open an out-of-core DuckDB connection pinned to UTC with disk spilling enabled."""
    spill_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(database=str(db_file))
    con.execute("SET TimeZone = 'UTC';")
    con.execute(f"SET memory_limit = '{memory_limit}';")
    con.execute(f"SET threads = {int(threads)};")
    con.execute(f"SET temp_directory = {_sql_quote_path(spill_dir)};")
    return con


def _load_splits_into_duckdb(
    con: duckdb.DuckDBPyConnection,
    *,
    train_in: Path,
    val_in: Path,
    test_in: Path,
    sample: bool,
    sample_rows_per_split: int,
) -> tuple[int, int, int]:
    """Load Day 01 Parquet splits, assert temporal ordering, and isolate target labels."""
    if sample:
        train_subquery = f"""
            SELECT * FROM (
                SELECT * FROM read_parquet({_sql_quote_path(train_in)})
                ORDER BY unix_time DESC
                LIMIT {int(sample_rows_per_split)}
            )
            ORDER BY unix_time ASC
        """
        eval_limit = max(1, int(sample_rows_per_split // 4))
        val_subquery = f"""
            SELECT * FROM read_parquet({_sql_quote_path(val_in)})
            ORDER BY unix_time ASC
            LIMIT {eval_limit}
        """
        test_subquery = f"""
            SELECT * FROM read_parquet({_sql_quote_path(test_in)})
            ORDER BY unix_time ASC
            LIMIT {eval_limit}
        """
    else:
        train_subquery = f"SELECT * FROM read_parquet({_sql_quote_path(train_in)})"
        val_subquery = f"SELECT * FROM read_parquet({_sql_quote_path(val_in)})"
        test_subquery = f"SELECT * FROM read_parquet({_sql_quote_path(test_in)})"

    con.execute(
        f"""
        CREATE TABLE raw_train AS
        SELECT
            ROW_NUMBER() OVER () AS split_seq,
            'train'::VARCHAR AS __split,
            1::TINYINT AS __split_ord,
            *
        FROM ({train_subquery});
        """
    )
    con.execute(
        f"""
        CREATE TABLE raw_val AS
        SELECT
            ROW_NUMBER() OVER () AS split_seq,
            'val'::VARCHAR AS __split,
            2::TINYINT AS __split_ord,
            *
        FROM ({val_subquery});
        """
    )
    con.execute(
        f"""
        CREATE TABLE raw_test AS
        SELECT
            ROW_NUMBER() OVER () AS split_seq,
            'test'::VARCHAR AS __split,
            3::TINYINT AS __split_ord,
            *
        FROM ({test_subquery});
        """
    )

    stats = con.execute(
        """
        SELECT
            (SELECT COUNT(*) FROM raw_train) AS n_train,
            (SELECT COUNT(*) FROM raw_val)   AS n_val,
            (SELECT COUNT(*) FROM raw_test)  AS n_test,
            (SELECT MAX(unix_time) FROM raw_train) AS train_max_ts,
            (SELECT MIN(unix_time) FROM raw_val)   AS val_min_ts,
            (SELECT MAX(unix_time) FROM raw_val)   AS val_max_ts,
            (SELECT MIN(unix_time) FROM raw_test)  AS test_min_ts;
        """
    ).fetchone()
    assert stats is not None
    n_train, n_val, n_test, train_max_ts, val_min_ts, val_max_ts, test_min_ts = stats

    if n_train == 0 or n_val == 0 or n_test == 0:
        raise ValueError(
            f"All splits must be non-empty; got train={n_train}, val={n_val}, test={n_test}."
        )
    if not (int(train_max_ts) < int(val_min_ts) and int(val_max_ts) < int(test_min_ts)):
        raise AssertionError(
            f"Input splits violate chronological order: "
            f"max(train)={train_max_ts}, min(val)={val_min_ts}, "
            f"max(val)={val_max_ts}, min(test)={test_min_ts}"
        )

    # Separate ground-truth labels so unsupervised history physically lacks `target`
    con.execute(
        """
        CREATE TABLE split_labels AS
        SELECT __split, split_seq, CAST(target AS TINYINT) AS target FROM raw_train
        UNION ALL
        SELECT __split, split_seq, CAST(target AS TINYINT) AS target FROM raw_val
        UNION ALL
        SELECT __split, split_seq, CAST(target AS TINYINT) AS target FROM raw_test;
        """
    )

    con.execute(
        """
        CREATE TABLE unlabeled_events AS
        SELECT
            ROW_NUMBER() OVER (
                ORDER BY unix_time ASC, __split_ord ASC, split_seq ASC
            ) AS global_seq,
            *
        FROM (
            SELECT * EXCLUDE (target) FROM raw_train
            UNION ALL
            SELECT * EXCLUDE (target) FROM raw_val
            UNION ALL
            SELECT * EXCLUDE (target) FROM raw_test
        );
        """
    )
    return int(n_train), int(n_val), int(n_test)


def _build_sparkov_features_sql(
    con: duckdb.DuckDBPyConnection,
) -> tuple[float, float, list[dict[str, Any]], list[dict[str, Any]]]:
    """Execute the 4 research-backed feature groups for Sparkov inside DuckDB."""
    # Train-only global prior p0 and valid cardholder_age fallback median
    prior_row = con.execute(
        """
        SELECT
            COALESCE(AVG(CAST(target AS DOUBLE)), 0.005) AS p0,
            COALESCE(
                MEDIAN(
                    CASE
                        WHEN TRY_CAST(dob AS DATE) IS NOT NULL
                             AND (DATE_DIFF('day', TRY_CAST(dob AS DATE), CAST(event_timestamp AS DATE)) / 365.25)
                                 BETWEEN 10.0 AND 120.0
                        THEN GREATEST(
                            18.0,
                            LEAST(
                                100.0,
                                DATE_DIFF('day', TRY_CAST(dob AS DATE), CAST(event_timestamp AS DATE)) / 365.25
                            )
                        )
                        ELSE NULL
                    END
                ),
                40.0
            ) AS train_median_age
        FROM raw_train;
        """
    ).fetchone()
    assert prior_row is not None
    global_prior_p0 = float(prior_row[0])
    train_median_age = float(prior_row[1])
    m = LAPLACE_SMOOTHING_M

    # Step 1: Group 1 (Temporal/Periodic/Age/Amount) + Group 2 (Account trailing velocity)
    #         + Group 3 account lag primitives (PARTITION BY account_id)
    vel_selects: list[str] = []
    vel_windows: list[str] = []
    for label, seconds in SPARKOV_VELOCITY_WINDOWS:
        win_name = f"w_acct_{label}"
        vel_windows.append(
            f"{win_name} AS (PARTITION BY account_id ORDER BY unix_time ASC "
            f"RANGE BETWEEN {seconds} PRECEDING AND 1 PRECEDING)"
        )
        vel_selects.extend(
            [
                f"CAST(COUNT(amount) OVER {win_name} AS BIGINT) AS txn_count_{label}",
                f"COALESCE(SUM(amount) OVER {win_name}, 0.0) AS amt_sum_{label}",
                f"COALESCE(AVG(amount) OVER {win_name}, 0.0) AS amt_mean_{label}",
                f"COALESCE(MAX(amount) OVER {win_name}, 0.0) AS amt_max_{label}",
            ]
        )

    vel_select_sql = ",\n            ".join(vel_selects)
    vel_window_sql = ",\n            ".join(vel_windows)
    home_merch_haversine = _haversine_sql("lat", "long", "merch_lat", "merch_long")

    con.execute(
        f"""
        CREATE TABLE stage1_account AS
        SELECT
            global_seq,
            __split,
            __split_ord,
            split_seq,
            event_timestamp,
            unix_time,
            account_id,
            merchant,
            COALESCE(category, 'UNKNOWN') AS category,
            COALESCE(gender, 'U') AS gender,
            COALESCE(state, 'UNK') AS state,
            amount,
            CAST(COALESCE(city_pop, 0) AS DOUBLE) AS city_pop,
            lat,
            long,
            merch_lat,
            merch_long,

            -- Group 1: Temporal & Periodic (UTC)
            CAST(EXTRACT(HOUR FROM event_timestamp) AS TINYINT) AS txn_hour,
            CAST(EXTRACT(ISODOW FROM event_timestamp) - 1 AS TINYINT) AS txn_dayofweek,
            CAST(CASE WHEN EXTRACT(ISODOW FROM event_timestamp) IN (6, 7) THEN 1 ELSE 0 END AS TINYINT) AS is_weekend,
            CAST(CASE WHEN EXTRACT(HOUR FROM event_timestamp) BETWEEN 0 AND 5 THEN 1 ELSE 0 END AS TINYINT) AS is_night_txn,
            SIN(2.0 * PI() * EXTRACT(HOUR FROM event_timestamp) / 24.0) AS hour_sin,
            COS(2.0 * PI() * EXTRACT(HOUR FROM event_timestamp) / 24.0) AS hour_cos,
            SIN(2.0 * PI() * (EXTRACT(ISODOW FROM event_timestamp) - 1.0) / 7.0) AS dow_sin,
            COS(2.0 * PI() * (EXTRACT(ISODOW FROM event_timestamp) - 1.0) / 7.0) AS dow_cos,
            GREATEST(
                18.0,
                LEAST(
                    100.0,
                    CASE
                        WHEN TRY_CAST(dob AS DATE) IS NOT NULL
                             AND (DATE_DIFF('day', TRY_CAST(dob AS DATE), CAST(event_timestamp AS DATE)) / 365.25)
                                 BETWEEN 10.0 AND 120.0
                        THEN DATE_DIFF('day', TRY_CAST(dob AS DATE), CAST(event_timestamp AS DATE)) / 365.25
                        ELSE {train_median_age}
                    END
                )
            ) AS cardholder_age,
            LN(1.0 + amount) AS log_amount,
            CAST(CASE WHEN ABS(amount - ROUND(amount)) < 1e-6 THEN 1 ELSE 0 END AS TINYINT) AS amount_cents_is_round,

            -- Group 2: Strict trailing velocity windows
            {vel_select_sql},

            -- Group 3: Sequential lag primitives per account_id
            LAG(unix_time)  OVER w_acct_seq AS __prev_unix_time,
            LAG(amount)     OVER w_acct_seq AS __prev_amount_raw,
            LAG(merch_lat)  OVER w_acct_seq AS __prev_merch_lat,
            LAG(merch_long) OVER w_acct_seq AS __prev_merch_long,
            COALESCE({home_merch_haversine}, 0.0) AS home_to_merch_km
        FROM unlabeled_events
        WINDOW
            {vel_window_sql},
            w_acct_seq AS (PARTITION BY account_id ORDER BY unix_time ASC, global_seq ASC);
        """
    )

    # Free unlabeled_events early to keep memory & disk footprint compact
    con.execute("DROP TABLE unlabeled_events;")

    # Step 2: Account-merchant novelty & unsupervised merchant 24h spike
    prev_curr_haversine = _haversine_sql(
        "__prev_merch_lat", "__prev_merch_long", "merch_lat", "merch_long"
    )
    con.execute(
        f"""
        CREATE TABLE stage2_unsupervised AS
        WITH derived AS (
            SELECT
                *,
                CASE
                    WHEN txn_count_24h = 0 THEN 1.0
                    ELSE amount / (amt_mean_24h + {RATIO_EPSILON})
                END AS amt_to_24h_mean_ratio,
                CASE
                    WHEN txn_count_7d = 0 THEN 1.0
                    ELSE amount / (amt_mean_7d + {RATIO_EPSILON})
                END AS amt_to_7d_mean_ratio,
                CAST(CASE WHEN __prev_unix_time IS NULL THEN 1 ELSE 0 END AS TINYINT) AS is_first_txn,
                CASE
                    WHEN __prev_unix_time IS NULL THEN {MAX_SECONDS_SINCE_LAST_TXN}
                    ELSE LEAST(
                        GREATEST(CAST(unix_time - __prev_unix_time AS DOUBLE), 0.0),
                        {MAX_SECONDS_SINCE_LAST_TXN}
                    )
                END AS seconds_since_last_txn,
                COALESCE(__prev_amount_raw, 0.0) AS prev_amount,
                CASE
                    WHEN __prev_unix_time IS NULL THEN 0.0
                    ELSE amount - __prev_amount_raw
                END AS amt_diff_from_prev,
                CASE
                    WHEN __prev_unix_time IS NULL
                         OR __prev_merch_lat IS NULL
                         OR __prev_merch_long IS NULL
                         OR merch_lat IS NULL
                         OR merch_long IS NULL
                    THEN 0.0
                    ELSE COALESCE({prev_curr_haversine}, 0.0)
                END AS prev_merch_to_curr_merch_km,
                CAST(
                    CASE
                        WHEN COUNT(*) OVER (
                            PARTITION BY account_id, merchant
                            ORDER BY unix_time ASC
                            RANGE BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
                        ) = 0
                        THEN 1
                        ELSE 0
                    END AS TINYINT
                ) AS is_new_merchant_for_user,
                CAST(
                    COUNT(*) OVER (
                        PARTITION BY merchant
                        ORDER BY unix_time ASC
                        RANGE BETWEEN 86400 PRECEDING AND 1 PRECEDING
                    ) AS BIGINT
                ) AS merchant_txn_count_24h
            FROM stage1_account
        )
        SELECT
            * EXCLUDE (__prev_unix_time, __prev_amount_raw, __prev_merch_lat, __prev_merch_long, lat, long, merch_lat, merch_long),
            CASE
                WHEN is_first_txn = 1 THEN 0.0
                ELSE LEAST(
                    prev_merch_to_curr_merch_km / GREATEST(seconds_since_last_txn / 3600.0, 1.0 / 60.0),
                    {MAX_TRAVEL_SPEED_KMH}
                )
            END AS implied_travel_speed_kmh
        FROM derived;
        """
    )
    con.execute("DROP TABLE stage1_account;")

    # Step 3: Group 4 — Leakage-Free Supervised Entity Risk (strictly raw_train ONLY!)
    # Inside train: strictly past rows (< unix_time) via RANGE BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING.
    con.execute(
        f"""
        CREATE TABLE train_entity_risk AS
        SELECT
            split_seq,
            (
                COALESCE(
                    SUM(CAST(target AS DOUBLE)) OVER (
                        PARTITION BY COALESCE(merchant, 'UNKNOWN')
                        ORDER BY unix_time ASC
                        RANGE BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
                    ),
                    0.0
                ) + {m} * {global_prior_p0}
            ) / (
                CAST(
                    COUNT(target) OVER (
                        PARTITION BY COALESCE(merchant, 'UNKNOWN')
                        ORDER BY unix_time ASC
                        RANGE BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
                    ) AS DOUBLE
                ) + {m}
            ) AS merchant_fraud_rate,
            (
                COALESCE(
                    SUM(CAST(target AS DOUBLE)) OVER (
                        PARTITION BY COALESCE(category, 'UNKNOWN')
                        ORDER BY unix_time ASC
                        RANGE BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
                    ),
                    0.0
                ) + {m} * {global_prior_p0}
            ) / (
                CAST(
                    COUNT(target) OVER (
                        PARTITION BY COALESCE(category, 'UNKNOWN')
                        ORDER BY unix_time ASC
                        RANGE BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
                    ) AS DOUBLE
                ) + {m}
            ) AS category_fraud_rate
        FROM raw_train;
        """
    )

    # Frozen end-of-train entity risk lookup tables for val, test, and Day 02 Part B online scoring
    con.execute(
        f"""
        CREATE TABLE frozen_merchant_risk AS
        SELECT
            COALESCE(merchant, 'UNKNOWN') AS entity_key,
            COUNT(*)::BIGINT AS train_count,
            SUM(CAST(target AS BIGINT))::BIGINT AS train_frauds,
            (SUM(CAST(target AS DOUBLE)) + {m} * {global_prior_p0})
                / (COUNT(*)::DOUBLE + {m}) AS smoothed_rate
        FROM raw_train
        GROUP BY COALESCE(merchant, 'UNKNOWN');
        """
    )
    con.execute(
        f"""
        CREATE TABLE frozen_category_risk AS
        SELECT
            COALESCE(category, 'UNKNOWN') AS entity_key,
            COUNT(*)::BIGINT AS train_count,
            SUM(CAST(target AS BIGINT))::BIGINT AS train_frauds,
            (SUM(CAST(target AS DOUBLE)) + {m} * {global_prior_p0})
                / (COUNT(*)::DOUBLE + {m}) AS smoothed_rate
        FROM raw_train
        GROUP BY COALESCE(category, 'UNKNOWN');
        """
    )

    # Assemble final feature table joining train expanding risk for train, frozen train LUTs for val/test
    con.execute(
        f"""
        CREATE TABLE engineered_features AS
        SELECT
            u.__split,
            u.split_seq,
            u.event_timestamp,
            u.unix_time,
            u.account_id,
            u.merchant,
            u.category,
            u.gender,
            u.state,
            u.amount,
            u.city_pop,
            u.txn_hour,
            u.txn_dayofweek,
            u.is_weekend,
            u.is_night_txn,
            u.hour_sin,
            u.hour_cos,
            u.dow_sin,
            u.dow_cos,
            u.cardholder_age,
            u.log_amount,
            u.amount_cents_is_round,
            u.txn_count_1h,
            u.amt_sum_1h,
            u.amt_mean_1h,
            u.amt_max_1h,
            u.txn_count_6h,
            u.amt_sum_6h,
            u.amt_mean_6h,
            u.amt_max_6h,
            u.txn_count_24h,
            u.amt_sum_24h,
            u.amt_mean_24h,
            u.amt_max_24h,
            u.txn_count_7d,
            u.amt_sum_7d,
            u.amt_mean_7d,
            u.amt_max_7d,
            u.amt_to_24h_mean_ratio,
            u.amt_to_7d_mean_ratio,
            u.is_first_txn,
            u.seconds_since_last_txn,
            u.prev_amount,
            u.amt_diff_from_prev,
            u.is_new_merchant_for_user,
            u.home_to_merch_km,
            u.prev_merch_to_curr_merch_km,
            u.implied_travel_speed_kmh,
            CASE
                WHEN u.__split = 'train' THEN tr.merchant_fraud_rate
                ELSE COALESCE(fm.smoothed_rate, {global_prior_p0})
            END AS merchant_fraud_rate,
            CASE
                WHEN u.__split = 'train' THEN tr.category_fraud_rate
                ELSE COALESCE(fc.smoothed_rate, {global_prior_p0})
            END AS category_fraud_rate,
            u.merchant_txn_count_24h,
            lbl.target
        FROM stage2_unsupervised u
        INNER JOIN split_labels lbl
            ON u.__split = lbl.__split AND u.split_seq = lbl.split_seq
        LEFT JOIN train_entity_risk tr
            ON u.__split = 'train' AND u.split_seq = tr.split_seq
        LEFT JOIN frozen_merchant_risk fm
            ON u.__split <> 'train' AND COALESCE(u.merchant, 'UNKNOWN') = fm.entity_key
        LEFT JOIN frozen_category_risk fc
            ON u.__split <> 'train' AND u.category = fc.entity_key;
        """
    )
    con.execute("DROP TABLE stage2_unsupervised;")

    merchant_lut = [
        {
            "entity_key": str(r[0]),
            "train_count": int(r[1]),
            "train_frauds": int(r[2]),
            "smoothed_rate": float(r[3]),
        }
        for r in con.execute(
            "SELECT entity_key, train_count, train_frauds, smoothed_rate "
            "FROM frozen_merchant_risk ORDER BY entity_key;"
        ).fetchall()
    ]
    category_lut = [
        {
            "entity_key": str(r[0]),
            "train_count": int(r[1]),
            "train_frauds": int(r[2]),
            "smoothed_rate": float(r[3]),
        }
        for r in con.execute(
            "SELECT entity_key, train_count, train_frauds, smoothed_rate "
            "FROM frozen_category_risk ORDER BY entity_key;"
        ).fetchall()
    ]
    return global_prior_p0, train_median_age, merchant_lut, category_lut


def _build_ulb_features_sql(con: duckdb.DuckDBPyConnection) -> float:
    """Execute lightweight compatible temporal, amount, and trailing activity path for ULB."""
    prior_row = con.execute(
        "SELECT COALESCE(AVG(CAST(target AS DOUBLE)), 0.0017) FROM raw_train;"
    ).fetchone()
    assert prior_row is not None
    global_prior_p0 = float(prior_row[0])

    v_cols_sql = ",\n            ".join(f"u.V{i}" for i in range(1, 29))
    vel_selects: list[str] = []
    vel_windows: list[str] = []
    for label, seconds in ULB_VELOCITY_WINDOWS:
        win_name = f"w_glob_{label}"
        vel_windows.append(
            f"{win_name} AS (ORDER BY unix_time ASC RANGE BETWEEN {seconds} PRECEDING AND 1 PRECEDING)"
        )
        vel_selects.extend(
            [
                f"CAST(COUNT(amount) OVER {win_name} AS BIGINT) AS global_txn_count_{label}",
                f"COALESCE(AVG(amount) OVER {win_name}, 0.0) AS global_amt_mean_{label}",
            ]
        )

    con.execute(
        f"""
        CREATE TABLE stage_ulb AS
        SELECT
            __split,
            split_seq,
            event_timestamp,
            unix_time,
            amount,
            {", ".join(f"V{i}" for i in range(1, 29))},
            CAST(EXTRACT(HOUR FROM event_timestamp) AS TINYINT) AS txn_hour,
            CAST(EXTRACT(ISODOW FROM event_timestamp) - 1 AS TINYINT) AS txn_dayofweek,
            CAST(CASE WHEN EXTRACT(ISODOW FROM event_timestamp) IN (6, 7) THEN 1 ELSE 0 END AS TINYINT) AS is_weekend,
            CAST(CASE WHEN EXTRACT(HOUR FROM event_timestamp) BETWEEN 0 AND 5 THEN 1 ELSE 0 END AS TINYINT) AS is_night_txn,
            SIN(2.0 * PI() * EXTRACT(HOUR FROM event_timestamp) / 24.0) AS hour_sin,
            COS(2.0 * PI() * EXTRACT(HOUR FROM event_timestamp) / 24.0) AS hour_cos,
            SIN(2.0 * PI() * (EXTRACT(ISODOW FROM event_timestamp) - 1.0) / 7.0) AS dow_sin,
            COS(2.0 * PI() * (EXTRACT(ISODOW FROM event_timestamp) - 1.0) / 7.0) AS dow_cos,
            LN(1.0 + amount) AS log_amount,
            CAST(CASE WHEN ABS(amount - ROUND(amount)) < 1e-6 THEN 1 ELSE 0 END AS TINYINT) AS amount_cents_is_round,
            {", ".join(vel_selects)}
        FROM unlabeled_events
        WINDOW {", ".join(vel_windows)};
        """
    )
    con.execute("DROP TABLE unlabeled_events;")

    con.execute(
        f"""
        CREATE TABLE engineered_features AS
        SELECT
            u.__split,
            u.split_seq,
            u.event_timestamp,
            u.unix_time,
            u.amount,
            {v_cols_sql},
            u.txn_hour,
            u.txn_dayofweek,
            u.is_weekend,
            u.is_night_txn,
            u.hour_sin,
            u.hour_cos,
            u.dow_sin,
            u.dow_cos,
            u.log_amount,
            u.amount_cents_is_round,
            u.global_txn_count_1h,
            u.global_amt_mean_1h,
            u.global_txn_count_6h,
            u.global_amt_mean_6h,
            u.global_txn_count_24h,
            u.global_amt_mean_24h,
            CASE
                WHEN u.global_txn_count_24h = 0 THEN 1.0
                ELSE u.amount / (u.global_amt_mean_24h + {RATIO_EPSILON})
            END AS amt_to_global_24h_mean_ratio,
            lbl.target
        FROM stage_ulb u
        INNER JOIN split_labels lbl
            ON u.__split = lbl.__split AND u.split_seq = lbl.split_seq;
        """
    )
    con.execute("DROP TABLE stage_ulb;")
    return global_prior_p0


def _compute_train_imputation_medians(
    con: duckdb.DuckDBPyConnection,
    numeric_features: tuple[str, ...],
) -> dict[str, float]:
    """Compute train-only medians across every numeric model feature."""
    exprs = ", ".join(
        f"COALESCE(CAST(MEDIAN({col}) AS DOUBLE), 0.0) AS {col}" for col in numeric_features
    )
    row = con.execute(
        f"SELECT {exprs} FROM engineered_features WHERE __split = 'train';"
    ).fetchone()
    assert row is not None
    return {col: round(float(val), 8) for col, val in zip(numeric_features, row, strict=True)}


def _export_splits_and_artifacts(
    con: duckdb.DuckDBPyConnection,
    *,
    dataset: DatasetName,
    cfg: Settings,
    sample: bool,
    numeric_features: tuple[str, ...],
    categorical_features: tuple[str, ...],
    metadata_columns: tuple[str, ...],
    global_prior_p0: float,
    train_median_age: float | None,
    merchant_lut: list[dict[str, Any]],
    category_lut: list[dict[str, Any]],
    expected_counts: tuple[int, int, int],
    start_perf_counter: float,
) -> tuple[Path, Path, Path, Path, Path, Path, float]:
    """Write Snappy Parquet splits, feature_schema.json, and feature_state.{parquet,json}."""
    out_dir = cfg.features_dataset_dir(dataset)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg.FEATURE_ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    train_out = out_dir / "train_features.parquet"
    val_out = out_dir / "val_features.parquet"
    test_out = out_dir / "test_features.parquet"

    imputation_medians = _compute_train_imputation_medians(con, numeric_features)

    # Build clean SELECT projection with train-median fallback for numeric features
    ordered_output_cols: list[str] = [
        *metadata_columns,
        *[
            f"COALESCE({col}, {imputation_medians[col]}) AS {col}"
            if col not in ("txn_hour", "txn_dayofweek", "is_weekend", "is_night_txn",
                           "amount_cents_is_round", "is_first_txn", "is_new_merchant_for_user",
                           "txn_count_1h", "txn_count_6h", "txn_count_24h", "txn_count_7d",
                           "merchant_txn_count_24h", "global_txn_count_1h",
                           "global_txn_count_6h", "global_txn_count_24h")
            else col
            for col in numeric_features
        ],
        *categorical_features,
        "target",
    ]
    projection_sql = ",\n                ".join(ordered_output_cols)

    for split_name, target_path in (
        ("train", train_out),
        ("val", val_out),
        ("test", test_out),
    ):
        con.execute(
            f"""
            COPY (
                SELECT
                    {projection_sql}
                FROM engineered_features
                WHERE __split = '{split_name}'
                ORDER BY unix_time ASC, split_seq ASC
            )
            TO {_sql_quote_path(target_path)}
            (FORMAT PARQUET, COMPRESSION SNAPPY);
            """
        )

    # Verify written Parquet schemas, row counts, and strict temporal boundaries via Polars
    t_lf = pl.scan_parquet(train_out)
    v_lf = pl.scan_parquet(val_out)
    te_lf = pl.scan_parquet(test_out)

    n_tr = int(t_lf.select(pl.len()).collect().item())
    n_va = int(v_lf.select(pl.len()).collect().item())
    n_te = int(te_lf.select(pl.len()).collect().item())
    if (n_tr, n_va, n_te) != expected_counts:
        raise AssertionError(
            f"Feature split row counts {(n_tr, n_va, n_te)} != input counts {expected_counts}"
        )

    tr_max = int(t_lf.select(pl.col("unix_time").max()).collect().item())
    va_min = int(v_lf.select(pl.col("unix_time").min()).collect().item())
    va_max = int(v_lf.select(pl.col("unix_time").max()).collect().item())
    te_min = int(te_lf.select(pl.col("unix_time").min()).collect().item())
    if not (tr_max < va_min and va_max < te_min):
        raise AssertionError(
            f"Temporal leakage detected in output feature splits: "
            f"train_max={tr_max}, val_min={va_min}, val_max={va_max}, test_min={te_min}"
        )

    polars_schema = t_lf.collect_schema()
    all_model_features = [*numeric_features, *categorical_features]
    elapsed_seconds = round(time.perf_counter() - start_perf_counter, 3)

    schema_payload: dict[str, Any] = {
        "dataset": dataset,
        "generated_at_utc": datetime.now(tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "is_sample": sample,
        "build_elapsed_seconds": elapsed_seconds,
        "target_column": "target",
        "metadata_columns": list(metadata_columns),
        "numeric_features": list(numeric_features),
        "categorical_features": list(categorical_features),
        "all_model_features": all_model_features,
        "feature_count": len(all_model_features),
        "feature_dtypes": {col: str(polars_schema[col]) for col in all_model_features},
        "parquet_schema": {col: str(dtype) for col, dtype in polars_schema.items()},
    }

    schema_path = cfg.FEATURE_ARTIFACTS_DIR / f"{dataset}_feature_schema.json"
    schema_path.write_text(json.dumps(schema_payload, indent=2), encoding="utf-8")

    # Build tidy Parquet + JSON frozen online state for Day 02 Part B
    state_records: list[dict[str, Any]] = [
        {
            "state_type": "prior",
            "entity_key": "global_prior_p0",
            "numeric_value": global_prior_p0,
            "train_count": expected_counts[0],
            "train_frauds": None,
        },
        {
            "state_type": "hyperparameter",
            "entity_key": "laplace_smoothing_m",
            "numeric_value": LAPLACE_SMOOTHING_M,
            "train_count": None,
            "train_frauds": None,
        },
        {
            "state_type": "cutoff",
            "entity_key": "train_max_unix_time",
            "numeric_value": float(tr_max),
            "train_count": None,
            "train_frauds": None,
        },
    ]
    if train_median_age is not None:
        state_records.append(
            {
                "state_type": "demographic_fallback",
                "entity_key": "cardholder_age_median",
                "numeric_value": train_median_age,
                "train_count": None,
                "train_frauds": None,
            }
        )
    for feat_name, med_val in imputation_medians.items():
        state_records.append(
            {
                "state_type": "imputation_median",
                "entity_key": feat_name,
                "numeric_value": med_val,
                "train_count": None,
                "train_frauds": None,
            }
        )
    for m_row in merchant_lut:
        state_records.append(
            {
                "state_type": "merchant_fraud_rate",
                "entity_key": m_row["entity_key"],
                "numeric_value": m_row["smoothed_rate"],
                "train_count": m_row["train_count"],
                "train_frauds": m_row["train_frauds"],
            }
        )
    for c_row in category_lut:
        state_records.append(
            {
                "state_type": "category_fraud_rate",
                "entity_key": c_row["entity_key"],
                "numeric_value": c_row["smoothed_rate"],
                "train_count": c_row["train_count"],
                "train_frauds": c_row["train_frauds"],
            }
        )

    state_parquet_path = cfg.FEATURE_ARTIFACTS_DIR / f"{dataset}_feature_state.parquet"
    pl.DataFrame(
        state_records,
        schema={
            "state_type": pl.String,
            "entity_key": pl.String,
            "numeric_value": pl.Float64,
            "train_count": pl.Int64,
            "train_frauds": pl.Int64,
        },
    ).write_parquet(state_parquet_path, compression="snappy")

    state_json_payload: dict[str, Any] = {
        "dataset": dataset,
        "generated_at_utc": schema_payload["generated_at_utc"],
        "is_sample": sample,
        "build_elapsed_seconds": elapsed_seconds,
        "global_prior_p0": global_prior_p0,
        "laplace_smoothing_m": LAPLACE_SMOOTHING_M,
        "train_max_unix_time": tr_max,
        "cardholder_age_median": train_median_age,
        "imputation_medians": imputation_medians,
        "merchant_fraud_rates": {
            r["entity_key"]: r["smoothed_rate"] for r in merchant_lut
        },
        "category_fraud_rates": {
            r["entity_key"]: r["smoothed_rate"] for r in category_lut
        },
    }
    state_json_path = cfg.FEATURE_ARTIFACTS_DIR / f"{dataset}_feature_state.json"
    state_json_path.write_text(json.dumps(state_json_payload, indent=2), encoding="utf-8")

    return (
        train_out,
        val_out,
        test_out,
        schema_path,
        state_parquet_path,
        state_json_path,
        elapsed_seconds,
    )


def build_offline_features(
    dataset: DatasetName = "sparkov",
    *,
    sample: bool = False,
    sample_rows_per_split: int = 20_000,
    memory_limit: str | None = None,
    threads: int | None = None,
    settings: Settings | None = None,
) -> OfflineFeatureBuildResult:
    """Execute Day 02 (Part A) out-of-core DuckDB offline feature engineering over Parquet."""
    if dataset not in ("sparkov", "ulb"):
        raise ValueError(
            f"Day 02 offline feature builder currently supports 'sparkov' and 'ulb'; got {dataset!r}"
        )

    t0 = time.perf_counter()
    cfg = settings or get_settings()
    cfg.ensure_directories(dataset)

    processed_dir = cfg.processed_dataset_dir(dataset)
    train_in = processed_dir / "train.parquet"
    val_in = processed_dir / "val.parquet"
    test_in = processed_dir / "test.parquet"

    for p in (train_in, val_in, test_in):
        if not p.exists():
            raise FileNotFoundError(
                f"Missing Day 01 processed Parquet file: {p}. "
                f"Run `python -m src.data.ingest --dataset {dataset}` first."
            )

    out_dir = cfg.features_dataset_dir(dataset)
    work_dir = out_dir / "_duckdb_tmp"
    if work_dir.exists():
        shutil.rmtree(work_dir, ignore_errors=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    db_file = work_dir / "offline_builder.duckdb"
    spill_dir = work_dir / "spill"

    mem = memory_limit or cfg.DUCKDB_MEMORY_LIMIT
    n_threads = threads or cfg.DUCKDB_THREADS

    logger.info(
        "Starting DuckDB offline feature engineering",
        extra={
            "dataset": dataset,
            "sample": sample,
            "memory_limit": mem,
            "threads": n_threads,
            "processed_dir": str(processed_dir),
            "output_dir": str(out_dir),
        },
    )

    con: duckdb.DuckDBPyConnection | None = None
    try:
        con = _configure_duckdb(db_file, spill_dir, memory_limit=mem, threads=n_threads)
        n_train, n_val, n_test = _load_splits_into_duckdb(
            con,
            train_in=train_in,
            val_in=val_in,
            test_in=test_in,
            sample=sample,
            sample_rows_per_split=sample_rows_per_split,
        )

        if dataset == "sparkov":
            p0, med_age, merch_lut, cat_lut = _build_sparkov_features_sql(con)
            numeric_feats = SPARKOV_NUMERIC_FEATURES
            cat_feats = SPARKOV_CATEGORICAL_FEATURES
            meta_cols = SPARKOV_METADATA_COLUMNS
        else:
            p0 = _build_ulb_features_sql(con)
            med_age = None
            merch_lut = []
            cat_lut = []
            numeric_feats = ULB_NUMERIC_FEATURES
            cat_feats = ()
            meta_cols = ("event_timestamp", "unix_time")

        (
            train_out,
            val_out,
            test_out,
            schema_path,
            state_parquet_path,
            state_json_path,
            elapsed,
        ) = _export_splits_and_artifacts(
            con,
            dataset=dataset,
            cfg=cfg,
            sample=sample,
            numeric_features=numeric_feats,
            categorical_features=cat_feats,
            metadata_columns=meta_cols,
            global_prior_p0=p0,
            train_median_age=med_age,
            merchant_lut=merch_lut,
            category_lut=cat_lut,
            expected_counts=(n_train, n_val, n_test),
            start_perf_counter=t0,
        )

        total_features = len(numeric_feats) + len(cat_feats)

        logger.info(
            "Completed DuckDB offline feature engineering",
            extra={
                "dataset": dataset,
                "sample": sample,
                "train_rows": n_train,
                "val_rows": n_val,
                "test_rows": n_test,
                "feature_count": total_features,
                "global_prior_p0": round(p0, 6),
                "merchant_lut_size": len(merch_lut),
                "category_lut_size": len(cat_lut),
                "elapsed_seconds": elapsed,
                "schema_path": str(schema_path),
                "state_parquet_path": str(state_parquet_path),
            },
        )
        return OfflineFeatureBuildResult(
            dataset=dataset,
            train_features_path=train_out,
            val_features_path=val_out,
            test_features_path=test_out,
            feature_schema_path=schema_path,
            feature_state_parquet_path=state_parquet_path,
            feature_state_json_path=state_json_path,
            train_rows=n_train,
            val_rows=n_val,
            test_rows=n_test,
            feature_count=total_features,
            global_prior_p0=p0,
            elapsed_seconds=elapsed,
        )
    finally:
        if con is not None:
            try:
                con.close()
            except Exception:
                pass
        shutil.rmtree(work_dir, ignore_errors=True)


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI parser for `python -m src.features.offline_builder`."""
    parser = argparse.ArgumentParser(
        prog="python -m src.features.offline_builder",
        description="FraudShield AI Day 02 (Part A) DuckDB offline feature engineering.",
    )
    parser.add_argument(
        "--dataset",
        choices=["sparkov", "ulb"],
        default=None,
        help="Dataset to engineer features for (defaults to PRIMARY_DATASET / 'sparkov').",
    )
    parser.add_argument(
        "--sample",
        action="store_true",
        help="Run on a fast chronological subset of Day 01 Parquet splits.",
    )
    parser.add_argument(
        "--memory-limit",
        default=None,
        help="Override DuckDB memory_limit (default from Settings: '4GB').",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        help="Override DuckDB worker thread count (default from Settings: 4).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for `python -m src.features.offline_builder`."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    settings = get_settings()
    dataset: DatasetName = args.dataset or settings.PRIMARY_DATASET
    build_offline_features(
        dataset=dataset,
        sample=bool(args.sample),
        memory_limit=args.memory_limit,
        threads=args.threads,
        settings=settings,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
