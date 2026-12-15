"""Unit & integration tests for Day 02 (Part A) DuckDB offline feature builder."""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from pathlib import Path

import polars as pl
import pytest

from src.config import Settings
from src.features.offline_builder import (
    LAPLACE_SMOOTHING_M,
    MAX_SECONDS_SINCE_LAST_TXN,
    MAX_TRAVEL_SPEED_KMH,
    build_offline_features,
)


def _make_settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        PRIMARY_DATASET="sparkov",
        BASE_DIR=tmp_path,
        DUCKDB_MEMORY_LIMIT="512MB",
        DUCKDB_THREADS=2,
    )


def _ts(epoch_s: int) -> datetime:
    return datetime.fromtimestamp(epoch_s, tz=UTC)


def _write_synthetic_sparkov_splits(
    processed_dir: Path,
    *,
    val_targets: list[int] | None = None,
    test_targets: list[int] | None = None,
) -> None:
    """Write deterministic Day 01-style Sparkov Parquet splits exercising every feature group."""
    processed_dir.mkdir(parents=True, exist_ok=True)

    # Saturday 2020-01-04 03:00:00 UTC -> epoch 1578106800 (night=1, weekend=1, hour=3, dow=5)
    t0 = 1_578_106_800

    train_rows = [
        # Row 0: acct_A first txn in NYC (round dollar amount 50.00, valid dob -> ~30 yrs)
        {
            "event_timestamp": _ts(t0),
            "unix_time": t0,
            "account_id": "acct_A",
            "amount": 50.00,
            "target": 0,
            "merchant": "merch_NYC",
            "category": "grocery_pos",
            "lat": 40.7128,
            "long": -74.0060,
            "merch_lat": 40.7128,
            "merch_long": -74.0060,
            "city_pop": 8_000_000,
            "dob": "1990-01-04",
            "gender": "F",
            "state": "NY",
            "zip": "10001",
        },
        # Row 1: acct_A second txn 60s later in London (~5570 km jump -> impossible travel!)
        {
            "event_timestamp": _ts(t0 + 60),
            "unix_time": t0 + 60,
            "account_id": "acct_A",
            "amount": 150.25,
            "target": 1,
            "merchant": "merch_LON",
            "category": "shopping_net",
            "lat": 40.7128,
            "long": -74.0060,
            "merch_lat": 51.5074,
            "merch_long": -0.1278,
            "city_pop": 8_000_000,
            "dob": "1990-01-04",
            "gender": "F",
            "state": "NY",
            "zip": "10001",
        },
        # Row 2 & Row 3: Two same-second txns for acct_A at t0 + 120 (verify zero self/peer leak!)
        {
            "event_timestamp": _ts(t0 + 120),
            "unix_time": t0 + 120,
            "account_id": "acct_A",
            "amount": 100.00,
            "target": 0,
            "merchant": "merch_NYC",
            "category": "grocery_pos",
            "lat": 40.7128,
            "long": -74.0060,
            "merch_lat": 40.7128,
            "merch_long": -74.0060,
            "city_pop": 8_000_000,
            "dob": "invalid-dob",
            "gender": "F",
            "state": "NY",
            "zip": "10001",
        },
        {
            "event_timestamp": _ts(t0 + 120),
            "unix_time": t0 + 120,
            "account_id": "acct_A",
            "amount": 300.00,
            "target": 1,
            "merchant": "merch_LON",
            "category": "shopping_net",
            "lat": 40.7128,
            "long": -74.0060,
            "merch_lat": 51.5074,
            "merch_long": -0.1278,
            "city_pop": 8_000_000,
            "dob": "1750-01-01",
            "gender": "F",
            "state": "NY",
            "zip": "10001",
        },
        # Row 4: acct_B txn at t0 + 300 (aged 95 -> clamped within [18, 100])
        {
            "event_timestamp": _ts(t0 + 300),
            "unix_time": t0 + 300,
            "account_id": "acct_B",
            "amount": 25.50,
            "target": 0,
            "merchant": "merch_LON",
            "category": "shopping_net",
            "lat": 34.0522,
            "long": -118.2437,
            "merch_lat": 34.0600,
            "merch_long": -118.2500,
            "city_pop": 3_900_000,
            "dob": "1925-01-04",
            "gender": "M",
            "state": "CA",
            "zip": "90001",
        },
    ]

    v_tgts = val_targets if val_targets is not None else [0, 1]
    val_rows = [
        # Val Row 0: acct_A 60s after train ends (anti-cold-start must see all 4 prior acct_A txns!)
        {
            "event_timestamp": _ts(t0 + 360),
            "unix_time": t0 + 360,
            "account_id": "acct_A",
            "amount": 200.00,
            "target": v_tgts[0],
            "merchant": "merch_NYC",
            "category": "grocery_pos",
            "lat": 40.7128,
            "long": -74.0060,
            "merch_lat": 40.7128,
            "merch_long": -74.0060,
            "city_pop": 8_000_000,
            "dob": "1990-01-04",
            "gender": "F",
            "state": "NY",
            "zip": "10001",
        },
        # Val Row 1: acct_B visiting unseen merchant
        {
            "event_timestamp": _ts(t0 + 420),
            "unix_time": t0 + 420,
            "account_id": "acct_B",
            "amount": 80.00,
            "target": v_tgts[1],
            "merchant": "merch_UNSEEN_VAL",
            "category": "unseen_cat",
            "lat": 34.0522,
            "long": -118.2437,
            "merch_lat": 34.0522,
            "merch_long": -118.2437,
            "city_pop": 3_900_000,
            "dob": "1980-06-15",
            "gender": "M",
            "state": "CA",
            "zip": "90001",
        },
    ]

    te_tgts = test_targets if test_targets is not None else [0]
    test_rows = [
        {
            "event_timestamp": _ts(t0 + 600),
            "unix_time": t0 + 600,
            "account_id": "acct_A",
            "amount": 75.00,
            "target": te_tgts[0],
            "merchant": "merch_UNSEEN_TEST",
            "category": "shopping_net",
            "lat": 40.7128,
            "long": -74.0060,
            "merch_lat": 40.7128,
            "merch_long": -74.0060,
            "city_pop": 8_000_000,
            "dob": "1990-01-04",
            "gender": "F",
            "state": "NY",
            "zip": "10001",
        }
    ]

    schema = {
        "event_timestamp": pl.Datetime("us", "UTC"),
        "unix_time": pl.Int64,
        "account_id": pl.String,
        "amount": pl.Float64,
        "target": pl.Int8,
        "merchant": pl.String,
        "category": pl.String,
        "lat": pl.Float64,
        "long": pl.Float64,
        "merch_lat": pl.Float64,
        "merch_long": pl.Float64,
        "city_pop": pl.Int64,
        "dob": pl.String,
        "gender": pl.String,
        "state": pl.String,
        "zip": pl.String,
    }

    pl.DataFrame(train_rows, schema=schema).write_parquet(processed_dir / "train.parquet")
    pl.DataFrame(val_rows, schema=schema).write_parquet(processed_dir / "val.parquet")
    pl.DataFrame(test_rows, schema=schema).write_parquet(processed_dir / "test.parquet")


def test_sparkov_feature_math_velocity_geospatial_and_cold_start(tmp_path: Path) -> None:
    """Verify temporal, strict trailing velocity, impossible travel, and anti-cold-start math."""
    settings = _make_settings(tmp_path)
    _write_synthetic_sparkov_splits(settings.processed_dataset_dir("sparkov"))

    res = build_offline_features("sparkov", settings=settings)

    assert res.train_rows == 5
    assert res.val_rows == 2
    assert res.test_rows == 1
    assert res.feature_schema_path.exists()
    assert res.feature_state_parquet_path.exists()
    assert res.feature_state_json_path.exists()

    tr = pl.read_parquet(res.train_features_path)
    va = pl.read_parquet(res.val_features_path)
    te = pl.read_parquet(res.test_features_path)

    # 1. Temporal & Periodic checks (2020-01-04 03:00:00 UTC -> Saturday, hour=3, dow=5)
    r0 = tr.row(0, named=True)
    assert r0["txn_hour"] == 3
    assert r0["txn_dayofweek"] == 5
    assert r0["is_weekend"] == 1
    assert r0["is_night_txn"] == 1
    assert math.isclose(r0["log_amount"], math.log(51.0), rel_tol=1e-6)
    assert r0["amount_cents_is_round"] == 1
    assert r0["is_first_txn"] == 1
    assert r0["seconds_since_last_txn"] == MAX_SECONDS_SINCE_LAST_TXN
    assert r0["txn_count_1h"] == 0
    assert r0["amt_to_24h_mean_ratio"] == 1.0
    assert r0["is_new_merchant_for_user"] == 1

    # 2. Impossible-travel jump (NYC -> London in 60s -> >5500 km, capped at 10,000 km/h)
    r1 = tr.row(1, named=True)
    assert r1["amount_cents_is_round"] == 0
    assert r1["is_first_txn"] == 0
    assert r1["seconds_since_last_txn"] == 60.0
    assert r1["prev_amount"] == 50.0
    assert math.isclose(r1["amt_diff_from_prev"], 100.25, rel_tol=1e-6)
    assert r1["prev_merch_to_curr_merch_km"] > 5500.0
    assert r1["implied_travel_speed_kmh"] == MAX_TRAVEL_SPEED_KMH
    assert r1["txn_count_1h"] == 1
    assert math.isclose(r1["amt_sum_1h"], 50.0, rel_tol=1e-6)

    # 3. Same-second rows (rows 2 & 3 at t0 + 120) must NEVER include themselves or each other
    r2 = tr.row(2, named=True)
    r3 = tr.row(3, named=True)
    assert r2["txn_count_1h"] == 2
    assert r3["txn_count_1h"] == 2
    assert math.isclose(r2["amt_sum_1h"], 200.25, rel_tol=1e-6)
    assert math.isclose(r3["amt_sum_1h"], 200.25, rel_tol=1e-6)
    assert r2["is_new_merchant_for_user"] == 0  # merch_NYC visited at t0
    assert 18.0 <= r2["cardholder_age"] <= 100.0  # invalid dob fell back to train median
    assert 18.0 <= r3["cardholder_age"] <= 100.0  # 1750 dob fell back to train median

    # 4. Anti-cold-start: first val row for acct_A sees all 4 prior train txns!
    v0 = va.row(0, named=True)
    assert v0["txn_count_1h"] == 4
    assert math.isclose(v0["amt_sum_1h"], 50.0 + 150.25 + 100.0 + 300.0, rel_tol=1e-6)
    assert v0["is_new_merchant_for_user"] == 0

    # 5. Entity risk smoothing checks (train p0 = 2 / 5 = 0.4, m = 20.0)
    p0 = 2.0 / 5.0
    assert math.isclose(res.global_prior_p0, p0, rel_tol=1e-6)
    # First appearance of merch_NYC in train has 0 prior txns -> equals p0
    assert math.isclose(r0["merchant_fraud_rate"], p0, rel_tol=1e-6)
    # In train row 4 (t0 + 300), merch_LON had 2 prior txns (at t0+60 fraud=1, t0+120 fraud=1)
    r4 = tr.row(4, named=True)
    expected_lon_rate = (2.0 + LAPLACE_SMOOTHING_M * p0) / (2.0 + LAPLACE_SMOOTHING_M)
    assert math.isclose(r4["merchant_fraud_rate"], expected_lon_rate, rel_tol=1e-6)

    # Unseen merchant & category in val/test default strictly to p0
    v1 = va.row(1, named=True)
    assert math.isclose(v1["merchant_fraud_rate"], p0, rel_tol=1e-6)
    assert math.isclose(v1["category_fraud_rate"], p0, rel_tol=1e-6)
    te0 = te.row(0, named=True)
    assert math.isclose(te0["merchant_fraud_rate"], p0, rel_tol=1e-6)


def test_adversarial_zero_val_test_label_leakage(tmp_path: Path) -> None:
    """Flipping every val and test target between 0 and 1 must not alter ANY feature bit."""
    run_a_dir = tmp_path / "run_all_zeros"
    run_b_dir = tmp_path / "run_all_ones"

    cfg_a = _make_settings(run_a_dir)
    cfg_b = _make_settings(run_b_dir)

    _write_synthetic_sparkov_splits(
        cfg_a.processed_dataset_dir("sparkov"),
        val_targets=[0, 0],
        test_targets=[0],
    )
    _write_synthetic_sparkov_splits(
        cfg_b.processed_dataset_dir("sparkov"),
        val_targets=[1, 1],
        test_targets=[1],
    )

    res_a = build_offline_features("sparkov", settings=cfg_a)
    res_b = build_offline_features("sparkov", settings=cfg_b)

    schema_doc = json.loads(res_a.feature_schema_path.read_text(encoding="utf-8"))
    model_features: list[str] = schema_doc["all_model_features"]

    for path_a, path_b in (
        (res_a.train_features_path, res_b.train_features_path),
        (res_a.val_features_path, res_b.val_features_path),
        (res_a.test_features_path, res_b.test_features_path),
    ):
        df_a = pl.read_parquet(path_a).select(model_features)
        df_b = pl.read_parquet(path_b).select(model_features)
        assert df_a.equals(df_b), f"Feature leakage detected comparing {path_a} vs {path_b}"


def test_ulb_compatible_feature_path(tmp_path: Path) -> None:
    """Verify lightweight ULB feature builder preserves V1-V28 and generates clean artifacts."""
    settings = _make_settings(tmp_path)
    ulb_dir = settings.processed_dataset_dir("ulb")
    ulb_dir.mkdir(parents=True, exist_ok=True)

    def _make_ulb_df(start_t: int, n: int) -> pl.DataFrame:
        rows = []
        for idx in range(n):
            u = start_t + idx * 120
            row: dict[str, object] = {
                "event_timestamp": _ts(u),
                "unix_time": u,
                "amount": float(10 + idx * 5),
                "target": 1 if idx == n - 1 else 0,
            }
            for v in range(1, 29):
                row[f"V{v}"] = float(v) * 0.01
            rows.append(row)
        schema = {
            "event_timestamp": pl.Datetime("us", "UTC"),
            "unix_time": pl.Int64,
            "amount": pl.Float64,
            "target": pl.Int8,
            **{f"V{v}": pl.Float64 for v in range(1, 29)},
        }
        return pl.DataFrame(rows, schema=schema)

    _make_ulb_df(1_000, 10).write_parquet(ulb_dir / "train.parquet")
    _make_ulb_df(5_000, 4).write_parquet(ulb_dir / "val.parquet")
    _make_ulb_df(9_000, 4).write_parquet(ulb_dir / "test.parquet")

    res = build_offline_features("ulb", settings=settings)
    assert res.train_rows == 10
    assert res.val_rows == 4
    assert res.test_rows == 4
    assert res.feature_schema_path.exists()
    assert res.feature_state_parquet_path.exists()

    df_val = pl.read_parquet(res.val_features_path)
    for v in range(1, 29):
        assert f"V{v}" in df_val.columns
    assert "log_amount" in df_val.columns
    assert "global_txn_count_24h" in df_val.columns
    assert sum(df_val.null_count().row(0)) == 0
