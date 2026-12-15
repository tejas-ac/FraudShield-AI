"""Tests for Day 02 (Part B): OnlineFeatureTransformer parity, resilience, stores, and <5ms SLA."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import pytest

from scripts.export_demo_samples import export_demo_samples
from src.config import Settings, get_settings
from src.features.offline_builder import build_offline_features
from src.features.online_transformer import (
    InMemoryHistoryStore,
    OnlineFeatureTransformer,
    SQLiteHistoryStore,
)
from tests.test_day02_offline_features import _make_settings, _write_synthetic_sparkov_splits


def test_offline_online_exact_parity_and_demo_export(tmp_path: Path) -> None:
    """Verify OnlineFeatureTransformer matches DuckDB offline_builder to <1e-9 on tmp_path splits."""
    cfg = _make_settings(tmp_path)
    _write_synthetic_sparkov_splits(cfg.processed_dataset_dir("sparkov"))
    build_offline_features("sparkov", settings=cfg)

    demo_json = export_demo_samples(
        "sparkov",
        n_fraud=0,
        n_legit=1,
        output_path=tmp_path / "artifacts" / "demo_samples.json",
        settings=cfg,
    )
    assert demo_json.exists()
    doc = json.loads(demo_json.read_text(encoding="utf-8"))
    assert doc["parity_verified"] is True
    assert doc["max_abs_feature_diff"] < 1e-9

    # Also test JSON state fallback explicitly
    json_state_transformer = OnlineFeatureTransformer(
        "sparkov",
        settings=cfg,
        state_path=cfg.FEATURE_ARTIFACTS_DIR / "sparkov_feature_state.json",
    )
    sample = doc["samples"][0]
    online_vec = json_state_transformer.transform_single(
        sample["raw_transaction"],
        user_history=sample["user_history"],
        merchant_recent_count_24h=sample["merchant_recent_count_24h"],
    )
    assert list(online_vec.keys()) == list(json_state_transformer.all_model_features)
    for k, expected_v in sample["expected_offline_features"].items():
        if isinstance(expected_v, str):
            assert online_vec[k] == expected_v
        else:
            assert math.isclose(float(online_vec[k]), float(expected_v), rel_tol=1e-9, abs_tol=1e-9)


def test_real_50_demo_samples_parity_and_sub_5ms_latency() -> None:
    """Replay all 50 real held-out Sparkov test samples and verify parity + <5ms latency."""
    cfg = get_settings()
    demo_path = cfg.ARTIFACTS_DIR / "demo_samples.json"
    if not demo_path.exists():
        pytest.skip("artifacts/demo_samples.json not generated in workspace")

    doc = json.loads(demo_path.read_text(encoding="utf-8"))
    assert doc["total_samples"] == 50
    assert doc["fraud_samples"] == 25
    assert doc["legitimate_samples"] == 25

    transformer = OnlineFeatureTransformer("sparkov", settings=cfg)

    # 1. Exact parity across all 50 held-out samples x 45 features = 2,250 checks
    for sample in doc["samples"]:
        online = transformer.transform_single(
            sample["raw_transaction"],
            user_history=sample["user_history"],
            merchant_recent_count_24h=sample["merchant_recent_count_24h"],
        )
        assert list(online.keys()) == list(transformer.all_model_features)
        expected = sample["expected_offline_features"]
        for feat_name in transformer.all_model_features:
            if feat_name in transformer.categorical_features:
                assert online[feat_name] == expected[feat_name]
            else:
                assert math.isclose(
                    float(online[feat_name]),
                    float(expected[feat_name]),
                    rel_tol=1e-9,
                    abs_tol=1e-9,
                )

    # 2. Latency SLA benchmark: 500 single-transaction calls (10 passes over 50 real samples)
    latencies_ms: list[float] = []
    for _ in range(10):
        for sample in doc["samples"]:
            t_start = time.perf_counter()
            transformer.transform_single(
                sample["raw_transaction"],
                user_history=sample["user_history"],
                merchant_recent_count_24h=sample["merchant_recent_count_24h"],
            )
            latencies_ms.append((time.perf_counter() - t_start) * 1000.0)

    latencies_ms.sort()
    mean_ms = sum(latencies_ms) / len(latencies_ms)
    p99_ms = latencies_ms[int(0.99 * len(latencies_ms))]
    assert mean_ms < 5.0, f"Mean single-txn latency {mean_ms:.3f} ms exceeded 5 ms budget"
    assert p99_ms < 5.0, f"P99 single-txn latency {p99_ms:.3f} ms exceeded 5 ms budget"


def test_strict_past_filtering_and_graceful_missing_values(tmp_path: Path) -> None:
    """Future/same-second history must be ignored; missing/null/unseen fields must never crash."""
    cfg = _make_settings(tmp_path)
    _write_synthetic_sparkov_splits(cfg.processed_dataset_dir("sparkov"))
    build_offline_features("sparkov", settings=cfg)

    transformer = OnlineFeatureTransformer("sparkov", settings=cfg)

    # 1. Verify same-second (unix_time == 5000) and future (unix_time == 5500) history are ignored
    txn: dict[str, Any] = {
        "unix_time": 5_000,
        "account_id": "acct_X",
        "merchant": "merch_FUTURE",
        "category": "totally_unseen_category",
        "amount": 100.0,
        "lat": 40.0,
        "long": -74.0,
        "merch_lat": 40.1,
        "merch_long": -74.1,
        "city_pop": 50_000,
        "dob": "1985-05-20",
        "gender": "F",
        "state": "NY",
    }
    history = [
        {"unix_time": 4_000, "amount": 25.0, "merchant": "merch_PAST", "merch_lat": 40.0, "merch_long": -74.0},
        {"unix_time": 5_000, "amount": 999.0, "merchant": "merch_FUTURE", "merch_lat": 51.5, "merch_long": -0.1},
        {"unix_time": 5_500, "amount": 888.0, "merchant": "merch_FUTURE", "merch_lat": 51.5, "merch_long": -0.1},
    ]

    feats = transformer.transform_single(txn, user_history=history, merchant_recent_count_24h=3)
    assert feats["txn_count_1h"] == 1.0
    assert feats["amt_sum_1h"] == 25.0
    assert feats["prev_amount"] == 25.0
    assert feats["seconds_since_last_txn"] == 1_000.0
    assert feats["is_new_merchant_for_user"] == 1.0  # same-second/future merch_FUTURE ignored!
    assert math.isclose(
        float(feats["merchant_fraud_rate"]), transformer.global_prior_p0, rel_tol=1e-9
    )
    assert math.isclose(
        float(feats["category_fraud_rate"]), transformer.global_prior_p0, rel_tol=1e-9
    )

    # 2. Completely sparse / malformed payload must not crash and must emit finite values
    corrupt_txn: dict[str, Any] = {
        "amount": float("nan"),
        "city_pop": None,
        "dob": "not-a-date",
        "merchant": None,
        "category": "",
        "gender": None,
        "state": None,
        "lat": None,
        "long": "bad",
    }
    safe_feats = transformer.transform_single(corrupt_txn)
    assert list(safe_feats.keys()) == list(transformer.all_model_features)
    for col in transformer.numeric_features:
        val = safe_feats[col]
        assert isinstance(val, float) and math.isfinite(val), f"Non-finite value for {col}: {val}"
    assert safe_feats["category"] == "UNKNOWN"
    assert safe_feats["gender"] == "U"
    assert safe_feats["state"] == "UNK"


def test_in_memory_and_sqlite_history_stores(tmp_path: Path) -> None:
    """Verify InMemoryHistoryStore and SQLiteHistoryStore produce identical live features."""
    cfg = _make_settings(tmp_path)
    _write_synthetic_sparkov_splits(cfg.processed_dataset_dir("sparkov"))
    build_offline_features("sparkov", settings=cfg)

    mem_store = InMemoryHistoryStore()
    sql_store = SQLiteHistoryStore(tmp_path / "history.sqlite")
    try:
        t_mem = OnlineFeatureTransformer("sparkov", settings=cfg, history_store=mem_store)
        t_sql = OnlineFeatureTransformer("sparkov", settings=cfg, history_store=sql_store)

        events = [
            {
                "unix_time": 10_000,
                "account_id": "u1",
                "merchant": "m1",
                "category": "grocery_pos",
                "amount": 40.0,
                "lat": 40.0,
                "long": -74.0,
                "merch_lat": 40.0,
                "merch_long": -74.0,
            },
            {
                "unix_time": 10_300,
                "account_id": "u2",
                "merchant": "m1",
                "category": "grocery_pos",
                "amount": 60.0,
                "lat": 40.1,
                "long": -74.1,
                "merch_lat": 40.0,
                "merch_long": -74.0,
            },
        ]
        for ev in events:
            mem_store.record_transaction(ev)
            sql_store.record_transaction(ev)

        live_txn = {
            "unix_time": 10_600,
            "account_id": "u1",
            "merchant": "m1",
            "category": "grocery_pos",
            "amount": 120.0,
            "lat": 40.0,
            "long": -74.0,
            "merch_lat": 40.05,
            "merch_long": -74.05,
        }
        f_mem = t_mem.transform_single(live_txn)
        f_sql = t_sql.transform_single(live_txn)

        assert f_mem == f_sql
        assert f_mem["txn_count_1h"] == 1.0  # u1 had 1 prior txn
        assert f_mem["merchant_txn_count_24h"] == 2.0  # m1 was hit by both u1 and u2
        assert f_mem["is_new_merchant_for_user"] == 0.0  # u1 already visited m1
    finally:
        sql_store.close()
