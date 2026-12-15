"""Day 02 (Part C) ML QA & Verification test suite (<10s).

Covers:
1. Future-perturbation leakage test (perturbing last 20% rows leaves earlier train features identical to 1e-6)
2. Same-second / self-exclusion velocity leakage test
3. Target-encoding val/test label isolation test
4. Haversine accuracy test (Mumbai -> Pune ~119-120 km within 2% tolerance)
5. Online-vs-Offline 10-row parity test (all numeric features within 1e-4)
6. Online transform_single latency test (<5 ms average across 100 calls)
7. Feature report Markdown & JSON verification (0 Null/NaN/Inf, top-15 separation, coverage, runtime)
"""

from __future__ import annotations

import json
import math
import random
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import polars as pl

from src.config import Settings
from src.features.feature_report import generate_feature_report
from src.features.offline_builder import build_offline_features
from src.features.online_transformer import OnlineFeatureTransformer, haversine_distance_km

PARQUET_SCHEMA: dict[str, pl.DataType] = {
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


def _make_qa_settings(base_dir: Path) -> Settings:
    return Settings(
        _env_file=None,
        PRIMARY_DATASET="sparkov",
        BASE_DIR=base_dir,
        DUCKDB_MEMORY_LIMIT="512MB",
        DUCKDB_THREADS=2,
    )


def _generate_multi_account_multiday_rows(n_rows: int = 100, seed: int = 123) -> list[dict[str, Any]]:
    """Generate 100 chronological transactions across 6 accounts spanning 10 days."""
    rng = random.Random(seed)
    base_unix = 1_580_000_000  # 2020-01-26 UTC
    accounts = [
        ("acct_01", 19.0760, 72.8777, "1988-03-14", "F", "MH", 12_400_000),
        ("acct_02", 28.6139, 77.2090, "1979-11-02", "M", "DL", 11_000_000),
        ("acct_03", 12.9716, 77.5946, "1994-07-22", "F", "KA", 8_400_000),
        ("acct_04", 40.7128, -74.0060, "1983-01-30", "M", "NY", 8_300_000),
        ("acct_05", 34.0522, -118.2437, "1991-09-10", "F", "CA", 3_900_000),
        ("acct_06", 51.5074, -0.1278, "1968-12-05", "M", "LN", 8_900_000),
    ]
    merchants = [
        "merch_alpha",
        "merch_beta",
        "merch_gamma",
        "merch_delta",
        "merch_epsilon",
        "merch_zeta",
    ]
    categories = ["grocery_pos", "shopping_net", "gas_transport", "entertainment", "travel"]

    rows: list[dict[str, Any]] = []
    curr_t = base_unix
    for i in range(n_rows):
        # Strictly increasing timestamps across the 10-day window (~8,640s average step)
        curr_t += rng.randint(3_000, 14_000)
        acct_id, lat, lon, dob, gender, state, pop = accounts[i % len(accounts)]
        merch = merchants[(i * 3 + rng.randint(0, 2)) % len(merchants)]
        cat = categories[(i + rng.randint(0, 1)) % len(categories)]
        is_fraud = 1 if (i % 9 == 0 or (cat == "shopping_net" and i % 7 == 0)) else 0
        amt = round(rng.uniform(250.0, 1200.0) if is_fraud else rng.uniform(8.0, 140.0), 2)
        m_lat = round(lat + rng.uniform(-0.8, 0.8), 5)
        m_lon = round(lon + rng.uniform(-0.8, 0.8), 5)

        rows.append(
            {
                "event_timestamp": datetime.fromtimestamp(curr_t, tz=UTC),
                "unix_time": curr_t,
                "account_id": acct_id,
                "amount": amt,
                "target": is_fraud,
                "merchant": merch,
                "category": cat,
                "lat": lat,
                "long": lon,
                "merch_lat": m_lat,
                "merch_long": m_lon,
                "city_pop": pop,
                "dob": dob,
                "gender": gender,
                "state": state,
                "zip": f"{10000 + i:05d}",
            }
        )
    return rows


def _write_splits(
    processed_dir: Path,
    train_rows: list[dict[str, Any]],
    val_rows: list[dict[str, Any]],
    test_rows: list[dict[str, Any]],
) -> None:
    processed_dir.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(train_rows, schema=PARQUET_SCHEMA).write_parquet(processed_dir / "train.parquet")
    pl.DataFrame(val_rows, schema=PARQUET_SCHEMA).write_parquet(processed_dir / "val.parquet")
    pl.DataFrame(test_rows, schema=PARQUET_SCHEMA).write_parquet(processed_dir / "test.parquet")


def test_future_perturbation_zero_leakage(tmp_path: Path) -> None:
    """Flipping amount and target in the last 20% of rows must leave all train features identical."""
    rows = _generate_multi_account_multiday_rows(100)
    train_rows = rows[:70]
    val_rows = rows[70:80]
    test_rows = rows[80:]  # Exact last 20% future window

    cfg_base = _make_qa_settings(tmp_path / "baseline")
    _write_splits(cfg_base.processed_dataset_dir("sparkov"), train_rows, val_rows, test_rows)
    res_base = build_offline_features("sparkov", settings=cfg_base)

    # Deliberately perturb amount and flip target across the entire future 20% window
    perturbed_test = [
        {
            **r,
            "amount": round(float(r["amount"]) * 37.5 + 9999.99, 2),
            "target": 1 - int(r["target"]),
        }
        for r in test_rows
    ]
    cfg_pert = _make_qa_settings(tmp_path / "perturbed")
    _write_splits(cfg_pert.processed_dataset_dir("sparkov"), train_rows, val_rows, perturbed_test)
    res_pert = build_offline_features("sparkov", settings=cfg_pert)

    schema_doc = json.loads(res_base.feature_schema_path.read_text(encoding="utf-8"))
    numeric_cols: list[str] = schema_doc["numeric_features"]
    cat_cols: list[str] = schema_doc["categorical_features"]

    tr_base = pl.read_parquet(res_base.train_features_path)
    tr_pert = pl.read_parquet(res_pert.train_features_path)
    assert tr_base.height == tr_pert.height == 70

    for col in cat_cols:
        assert tr_base[col].to_list() == tr_pert[col].to_list(), f"Categorical drift in {col}"

    for col in numeric_cols:
        max_diff = float((tr_base[col].cast(pl.Float64) - tr_pert[col].cast(pl.Float64)).abs().max())
        assert max_diff <= 1e-6, f"Future leakage detected in train feature `{col}`: diff={max_diff}"


def test_same_second_self_exclusion_leakage(tmp_path: Path) -> None:
    """A transaction's own amount (and same-second peers) must NEVER appear in amt_sum_1h or txn_count_1h."""
    t0 = 1_600_000_000
    base_template = {
        "account_id": "acct_burst",
        "target": 0,
        "merchant": "merch_1",
        "category": "grocery_pos",
        "lat": 19.0760,
        "long": 72.8777,
        "merch_lat": 19.0800,
        "merch_long": 72.8800,
        "city_pop": 500_000,
        "dob": "1990-01-01",
        "gender": "F",
        "state": "MH",
        "zip": "40001",
    }
    train_rows = [
        # First solitary txn: amount 111.0 at t0
        {**base_template, "event_timestamp": datetime.fromtimestamp(t0, tz=UTC), "unix_time": t0, "amount": 111.0},
        # Two simultaneous same-second txns 300s later at t0 + 300 with amounts 222.0 and 444.0
        {
            **base_template,
            "event_timestamp": datetime.fromtimestamp(t0 + 300, tz=UTC),
            "unix_time": t0 + 300,
            "amount": 222.0,
        },
        {
            **base_template,
            "event_timestamp": datetime.fromtimestamp(t0 + 300, tz=UTC),
            "unix_time": t0 + 300,
            "amount": 444.0,
        },
    ]
    val_rows = [
        {
            **base_template,
            "event_timestamp": datetime.fromtimestamp(t0 + 600, tz=UTC),
            "unix_time": t0 + 600,
            "amount": 50.0,
        }
    ]
    test_rows = [
        {
            **base_template,
            "event_timestamp": datetime.fromtimestamp(t0 + 900, tz=UTC),
            "unix_time": t0 + 900,
            "amount": 75.0,
        }
    ]

    cfg = _make_qa_settings(tmp_path)
    _write_splits(cfg.processed_dataset_dir("sparkov"), train_rows, val_rows, test_rows)
    res = build_offline_features("sparkov", settings=cfg)

    tr_df = pl.read_parquet(res.train_features_path)
    r0 = tr_df.row(0, named=True)
    r1 = tr_df.row(1, named=True)
    r2 = tr_df.row(2, named=True)

    # Row 0 (amount=111.0): 0 prior txns -> own 111.0 must NOT be included
    assert r0["txn_count_1h"] == 0
    assert r0["amt_sum_1h"] == 0.0

    # Rows 1 & 2 (same second t0+300, amounts 222.0 & 444.0): strictly see only row 0 (111.0)
    assert r1["txn_count_1h"] == 1
    assert math.isclose(r1["amt_sum_1h"], 111.0, rel_tol=1e-9)
    assert r2["txn_count_1h"] == 1
    assert math.isclose(r2["amt_sum_1h"], 111.0, rel_tol=1e-9)


def test_target_encoding_val_test_isolation(tmp_path: Path) -> None:
    """Changing val/test labels must NOT change merchant_fraud_rate or category_fraud_rate on val/test."""
    rows = _generate_multi_account_multiday_rows(60)
    train_rows = rows[:40]
    val_zero = [{**r, "target": 0} for r in rows[40:50]]
    test_zero = [{**r, "target": 0} for r in rows[50:]]

    val_one = [{**r, "target": 1} for r in rows[40:50]]
    test_one = [{**r, "target": 1} for r in rows[50:]]

    cfg_0 = _make_qa_settings(tmp_path / "zeros")
    cfg_1 = _make_qa_settings(tmp_path / "ones")
    _write_splits(cfg_0.processed_dataset_dir("sparkov"), train_rows, val_zero, test_zero)
    _write_splits(cfg_1.processed_dataset_dir("sparkov"), train_rows, val_one, test_one)

    res_0 = build_offline_features("sparkov", settings=cfg_0)
    res_1 = build_offline_features("sparkov", settings=cfg_1)

    for p0, p1 in (
        (res_0.val_features_path, res_1.val_features_path),
        (res_0.test_features_path, res_1.test_features_path),
    ):
        df0 = pl.read_parquet(p0)
        df1 = pl.read_parquet(p1)
        assert df0["merchant_fraud_rate"].equals(df1["merchant_fraud_rate"])
        assert df0["category_fraud_rate"].equals(df1["category_fraud_rate"])


def test_haversine_mumbai_to_pune_accuracy(tmp_path: Path) -> None:
    """Verify Mumbai (19.0760, 72.8777) to Pune (18.5204, 73.8567) distance (~120 km) within 2%."""
    mumbai_lat, mumbai_lon = 19.0760, 72.8777
    pune_lat, pune_lon = 18.5204, 73.8567
    reference_km = 119.5  # Great-circle Mumbai-Pune ~118-120.2 km

    online_km = haversine_distance_km(mumbai_lat, mumbai_lon, pune_lat, pune_lon)
    rel_err = abs(online_km - reference_km) / reference_km
    assert rel_err <= 0.02, f"Mumbai-Pune Haversine {online_km:.2f} km outside 2% of {reference_km} km"

    # Also confirm DuckDB SQL offline `home_to_merch_km` matches online Haversine identically
    rows = _generate_multi_account_multiday_rows(15)
    rows[0]["lat"] = mumbai_lat
    rows[0]["long"] = mumbai_lon
    rows[0]["merch_lat"] = pune_lat
    rows[0]["merch_long"] = pune_lon

    cfg = _make_qa_settings(tmp_path)
    _write_splits(cfg.processed_dataset_dir("sparkov"), rows[:10], rows[10:12], rows[12:])
    res = build_offline_features("sparkov", settings=cfg)

    offline_km = float(pl.read_parquet(res.train_features_path)["home_to_merch_km"][0])
    assert math.isclose(offline_km, online_km, rel_tol=1e-9)


def test_online_vs_offline_10_test_rows_parity_and_latency_and_report(tmp_path: Path) -> None:
    """Verify 10 synthetic test rows match OnlineFeatureTransformer within 1e-4, <5ms latency, and report."""
    all_rows = _generate_multi_account_multiday_rows(90)
    train_rows = all_rows[:60]
    val_rows = all_rows[60:75]
    test_rows = all_rows[75:]  # 15 test rows -> inspect 10 rows

    cfg = _make_qa_settings(tmp_path)
    _write_splits(cfg.processed_dataset_dir("sparkov"), train_rows, val_rows, test_rows)
    res = build_offline_features("sparkov", settings=cfg)

    transformer = OnlineFeatureTransformer("sparkov", settings=cfg)
    test_feat_df = pl.read_parquet(res.test_features_path)
    assert test_feat_df.height == 15

    # 1. Online-vs-Offline parity across 10 test rows within 1e-4 tolerance
    replay_payloads: list[tuple[dict[str, Any], list[dict[str, Any]], int]] = []
    for idx in range(10):
        raw_txn = test_rows[idx]
        offline_row = test_feat_df.row(idx, named=True)
        t_curr = int(raw_txn["unix_time"])
        acct = str(raw_txn["account_id"])
        merch = str(raw_txn["merchant"])

        prior_user_hist = [
            {
                "unix_time": int(h["unix_time"]),
                "amount": float(h["amount"]),
                "merchant": str(h["merchant"]),
                "merch_lat": float(h["merch_lat"]),
                "merch_long": float(h["merch_long"]),
            }
            for h in all_rows
            if str(h["account_id"]) == acct and int(h["unix_time"]) < t_curr
        ]
        merch_24h = sum(
            1
            for h in all_rows
            if str(h["merchant"]) == merch and (t_curr - 86_400) <= int(h["unix_time"]) < t_curr
        )
        replay_payloads.append((raw_txn, prior_user_hist, merch_24h))

        online_feats = transformer.transform_single(
            raw_txn,
            user_history=prior_user_hist,
            merchant_recent_count_24h=merch_24h,
        )
        for col in transformer.numeric_features:
            v_off = float(offline_row[col])
            v_on = float(online_feats[col])
            assert math.isclose(v_on, v_off, rel_tol=1e-4, abs_tol=1e-4), (
                f"Parity mismatch on test row {idx} `{col}`: online={v_on} vs offline={v_off}"
            )
        for col in transformer.categorical_features:
            assert str(online_feats[col]) == str(offline_row[col])

    # 2. Latency check: average under 5 ms across 100 calls
    t_start = time.perf_counter()
    for i in range(100):
        txn_i, hist_i, m_cnt_i = replay_payloads[i % len(replay_payloads)]
        transformer.transform_single(txn_i, user_history=hist_i, merchant_recent_count_24h=m_cnt_i)
    avg_latency_ms = ((time.perf_counter() - t_start) * 1000.0) / 100.0
    assert avg_latency_ms < 5.0, f"Average latency {avg_latency_ms:.3f} ms >= 5.0 ms SLA"

    # 3. Feature report generation check
    md_path, json_path, report = generate_feature_report("sparkov", settings=cfg)
    assert md_path.exists()
    assert json_path.exists()
    assert report["hygiene_verification"]["status"] == "PASS"
    assert report["hygiene_verification"]["total_nulls"] == 0
    assert report["hygiene_verification"]["total_nans"] == 0
    assert report["hygiene_verification"]["total_infs"] == 0
    assert len(report["top_15_features_by_separation"]) == 15
    assert report["entity_risk_coverage"]["available"] is True
