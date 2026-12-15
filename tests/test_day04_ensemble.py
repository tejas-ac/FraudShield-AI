"""Fast Day 04 (Part C) QA test suite (<20s) for boosters, SMOTE isolation, calibration, and live scorer."""

from __future__ import annotations

import json
import math
import random
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import polars as pl
import pytest

from src.config import Settings
from src.features.offline_builder import build_offline_features
from src.models.autoencoder import train_autoencoder
from src.models.ensemble import ENSEMBLE_MODEL_NAME, train_calibrated_ensemble
from src.models.inference import FraudEnsembleScorer
from src.models.metrics import log_model_benchmark
from src.models.render_benchmark import render_model_benchmark_report
from src.models.train_boosters import BoosterSuiteResult, train_boosters
from tests.test_day02_features import PARQUET_SCHEMA


def _generate_1500_row_imbalanced_fixture(n_rows: int = 1500, seed: int = 404) -> list[dict[str, Any]]:
    """Create 1,500 multi-account transactions (~2.5% fraud rate) so SMOTE(0.1) resamples train cleanly."""
    rng = random.Random(seed)
    base_unix = 1_590_000_000
    accounts = [
        (f"acct_{idx:02d}", 30.0 + (idx % 10), -95.0 + (idx % 15), f"{1970 + (idx % 25)}-06-15", "F" if idx % 2 == 0 else "M", "TX" if idx % 2 == 0 else "CA", 250_000 + idx * 10_000)
        for idx in range(25)
    ]
    merchants = [f"merch_{m:02d}" for m in range(18)]
    categories = ["grocery_pos", "shopping_net", "gas_transport", "entertainment", "misc_net"]

    rows: list[dict[str, Any]] = []
    curr_t = base_unix
    for i in range(n_rows):
        curr_t += rng.randint(120, 1800)
        acct_id, lat, lon, dob, gender, state, pop = accounts[i % len(accounts)]
        merch = merchants[(i * 5 + rng.randint(0, 3)) % len(merchants)]
        cat = categories[(i + rng.randint(0, 2)) % len(categories)]

        # ~2.5% fraud rate (< 10% SMOTE target) with strong signal on amount & night shopping_net
        is_fraud = 1 if (i % 40 == 0) else 0
        if is_fraud:
            amt = round(rng.uniform(480.0, 1350.0), 2)
            m_lat = round(lat + rng.uniform(3.5, 6.0), 5)
            m_lon = round(lon + rng.uniform(3.5, 6.0), 5)
            cat = "shopping_net"
        else:
            amt = round(rng.uniform(5.0, 115.0), 2)
            m_lat = round(lat + rng.uniform(-0.25, 0.25), 5)
            m_lon = round(lon + rng.uniform(-0.25, 0.25), 5)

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
                "zip": f"{70000 + (i % 9000):05d}",
            }
        )
    return rows


@pytest.fixture(scope="module")
def day04_fixture_env(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """Build a 1,500-row synthetic hybrid & ensemble workspace once (<10s) for all 5 QA tests."""
    root = tmp_path_factory.mktemp("day04_qa")
    cfg = Settings(
        _env_file=None,
        PRIMARY_DATASET="sparkov",
        BASE_DIR=root,
        DUCKDB_MEMORY_LIMIT="512MB",
        DUCKDB_THREADS=2,
    )

    all_rows = _generate_1500_row_imbalanced_fixture(800)
    train_rows = all_rows[:560]
    val_rows = all_rows[560:680]
    test_rows = all_rows[680:]

    proc_dir = cfg.processed_dataset_dir("sparkov")
    proc_dir.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(train_rows, schema=PARQUET_SCHEMA).write_parquet(proc_dir / "train.parquet")
    pl.DataFrame(val_rows, schema=PARQUET_SCHEMA).write_parquet(proc_dir / "val.parquet")
    pl.DataFrame(test_rows, schema=PARQUET_SCHEMA).write_parquet(proc_dir / "test.parquet")

    build_offline_features("sparkov", settings=cfg)
    log_model_benchmark(
        model_name="logistic_regression_baseline",
        dataset="sparkov",
        val_metrics={"pr_auc": 0.42, "roc_auc": 0.95, "precision_at_100": 0.35, "f1": 0.50, "brier_score": 0.02, "FP": 20, "FN": 5},
        test_metrics={"pr_auc": 0.38, "roc_auc": 0.94, "precision_at_100": 0.32, "recall_at_fpr_1pct": 0.80, "f1": 0.48, "brier_score": 0.02, "FP": 18, "FN": 6, "support": 120, "positives": 3},
        metadata={"train_seconds": 0.1, "single_row_inference_ms": 1.0},
        report_path=cfg.REPORTS_DIR / "model_benchmark_sparkov.json",
    )
    train_autoencoder(
        "sparkov",
        epochs=2,
        batch_size=256,
        patience=2,
        device_override="cpu",
        settings=cfg,
    )

    val_hybrid_before = pl.read_parquet(cfg.features_dataset_dir("sparkov") / "val_hybrid.parquet")
    test_hybrid_before = pl.read_parquet(cfg.features_dataset_dir("sparkov") / "test_hybrid.parquet")

    booster_res = train_boosters(
        "sparkov",
        run_smote_ablation=True,
        n_estimators=15,
        early_stopping_rounds=5,
        latency_benchmark_calls=10,
        settings=cfg,
    )
    ensemble_res = train_calibrated_ensemble("sparkov", settings=cfg)
    md_report = render_model_benchmark_report("sparkov", settings=cfg)
    scorer = FraudEnsembleScorer.load(cfg.model_dataset_dir("sparkov"), settings=cfg)

    return {
        "cfg": cfg,
        "all_rows": all_rows,
        "test_rows": test_rows,
        "val_hybrid_before": val_hybrid_before,
        "test_hybrid_before": test_hybrid_before,
        "booster_res": booster_res,
        "ensemble_res": ensemble_res,
        "md_report": md_report,
        "scorer": scorer,
    }


def test_boosters_train_and_save(day04_fixture_env: dict[str, Any]) -> None:
    """Confirm LightGBM, XGBoost, and CatBoost save native artifacts and emit finite [0, 1] probs."""
    booster_res: BoosterSuiteResult = day04_fixture_env["booster_res"]

    for model_key, expected_filename in (
        ("lightgbm_hybrid", "lgbm_hybrid.txt"),
        ("xgboost_hybrid", "xgb_hybrid.ubj"),
        ("catboost_hybrid", "catboost_hybrid.cbm"),
    ):
        assert model_key in booster_res.models
        artifact = booster_res.models[model_key].artifact_path
        assert artifact.exists() and artifact.stat().st_size > 0
        assert artifact.name == expected_filename

    oof_df = pl.read_parquet(booster_res.oof_preds_path)
    for prob_col in ("prob_lightgbm_hybrid", "prob_xgboost_hybrid", "prob_catboost_hybrid"):
        arr = oof_df[prob_col].to_numpy()
        assert np.all(np.isfinite(arr))
        assert float(np.min(arr)) >= 0.0
        assert float(np.max(arr)) <= 1.0


def test_smote_ablation_isolates_val_test(day04_fixture_env: dict[str, Any]) -> None:
    """Verify SMOTE alters only the resampled train shape while leaving val and test untouched."""
    cfg: Settings = day04_fixture_env["cfg"]
    booster_res: BoosterSuiteResult = day04_fixture_env["booster_res"]
    val_before: pl.DataFrame = day04_fixture_env["val_hybrid_before"]
    test_before: pl.DataFrame = day04_fixture_env["test_hybrid_before"]

    bench = json.loads(booster_res.benchmark_path.read_text(encoding="utf-8"))
    smote_meta = bench["models"]["lightgbm_smote_ablation"]["metadata"]["smote_ablation"]
    assert smote_meta["subsample_rows"] == 560
    assert smote_meta["resampled_rows"] > smote_meta["subsample_rows"]
    assert smote_meta["resampled_positives"] > smote_meta["subsample_positives"]

    # Confirm val and test hybrid Parquet files and OOF split counts/targets remain untouched
    val_after = pl.read_parquet(cfg.features_dataset_dir("sparkov") / "val_hybrid.parquet")
    test_after = pl.read_parquet(cfg.features_dataset_dir("sparkov") / "test_hybrid.parquet")
    assert val_before.equals(val_after)
    assert test_before.equals(test_after)

    oof_df = pl.read_parquet(booster_res.oof_preds_path)
    val_oof = oof_df.filter(pl.col("split") == "val")
    test_oof = oof_df.filter(pl.col("split") == "test")
    assert val_oof.height == 120
    assert test_oof.height == 120
    assert val_oof["target"].to_list() == val_before["target"].to_list()
    assert test_oof["target"].to_list() == test_before["target"].to_list()


def test_calibration_improves_or_preserves_brier(day04_fixture_env: dict[str, Any]) -> None:
    """Confirm calibrated probabilities stay finite in [0.0, 1.0] and improve/preserve Brier score."""
    ensemble_res = day04_fixture_env["ensemble_res"]
    booster_res: BoosterSuiteResult = day04_fixture_env["booster_res"]

    bundle = joblib.load(ensemble_res.config_path)
    oof_df = pl.read_parquet(booster_res.oof_preds_path)

    for split_name in ("val", "test"):
        part = oof_df.filter(pl.col("split") == split_name)
        blended = np.zeros(part.height, dtype=np.float64)
        for short_key, col_name in (
            ("lgbm", "prob_lightgbm_hybrid"),
            ("xgb", "prob_xgboost_hybrid"),
            ("catboost", "prob_catboost_hybrid"),
        ):
            cal_probs = np.asarray(
                bundle["calibrators"][short_key].predict(part[col_name].to_numpy()),
                dtype=np.float64,
            )
            assert np.all(np.isfinite(cal_probs))
            assert float(np.min(cal_probs)) >= 0.0
            assert float(np.max(cal_probs)) <= 1.0
            blended += float(bundle["weights"][short_key]) * cal_probs

        assert np.all(np.isfinite(blended))
        assert float(np.min(blended)) >= 0.0
        assert float(np.max(blended)) <= 1.0 + 1e-12

    assert math.isfinite(ensemble_res.val_brier_after)
    assert math.isfinite(ensemble_res.test_brier_after)
    assert ensemble_res.val_brier_after <= ensemble_res.val_brier_before + 1e-3


def test_end_to_end_scorer_pipeline(day04_fixture_env: dict[str, Any]) -> None:
    """Test FraudEnsembleScorer.predict_raw_transaction + render_benchmark report contents."""
    scorer: FraudEnsembleScorer = day04_fixture_env["scorer"]
    all_rows: list[dict[str, Any]] = day04_fixture_env["all_rows"]
    test_rows: list[dict[str, Any]] = day04_fixture_env["test_rows"]
    md_report: Path = day04_fixture_env["md_report"]

    raw_txn = test_rows[0]
    t_curr = int(raw_txn["unix_time"])
    acct = str(raw_txn["account_id"])
    merch = str(raw_txn["merchant"])

    user_hist = [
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
    m_cnt = sum(
        1
        for h in all_rows
        if str(h["merchant"]) == merch and (t_curr - 86_400) <= int(h["unix_time"]) < t_curr
    )

    out = scorer.predict_raw_transaction(
        raw_txn,
        user_history=user_hist,
        merchant_recent_count_24h=m_cnt,
    )

    for required_key in (
        "fraud_prob",
        "model_scores",
        "ae_anomaly_score",
        "ae_anomaly_zscore",
        "latency_ms",
    ):
        assert required_key in out

    assert isinstance(out["fraud_prob"], float)
    assert 0.0 <= out["fraud_prob"] <= 1.0
    assert set(out["model_scores"].keys()) == {"lgbm", "xgb", "catboost"}
    for sub_score in out["model_scores"].values():
        assert isinstance(sub_score, float) and 0.0 <= sub_score <= 1.0
    assert isinstance(out["ae_anomaly_score"], float) and out["ae_anomaly_score"] >= 0.0
    assert isinstance(out["ae_anomaly_zscore"], float) and math.isfinite(out["ae_anomaly_zscore"])
    assert isinstance(out["latency_ms"], float) and out["latency_ms"] >= 0.0

    # Verify Markdown benchmark report includes all models
    assert md_report.exists()
    md_text = md_report.read_text(encoding="utf-8")
    for model_name in (
        "logistic_regression_baseline",
        "pytorch_autoencoder_unsupervised",
        "lightgbm_hybrid",
        "xgboost_hybrid",
        "catboost_hybrid",
        "lightgbm_smote_ablation",
        ENSEMBLE_MODEL_NAME,
    ):
        assert model_name in md_text


def test_single_transaction_latency(day04_fixture_env: dict[str, Any]) -> None:
    """Run 50 single-row predictions and assert mean end-to-end CPU latency < 50 ms."""
    scorer: FraudEnsembleScorer = day04_fixture_env["scorer"]
    test_rows: list[dict[str, Any]] = day04_fixture_env["test_rows"]

    t0 = time.perf_counter()
    for i in range(50):
        pred = scorer.predict_raw_transaction(test_rows[i % len(test_rows)])
        assert 0.0 <= pred["fraud_prob"] <= 1.0
    mean_ms = ((time.perf_counter() - t0) * 1000.0) / 50.0
    assert mean_ms < 50.0, f"Mean single-row latency {mean_ms:.2f} ms exceeded 50 ms budget"
