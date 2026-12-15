"""Unit & integration tests for Day 03 (Part A): evaluation metrics & baseline pipeline."""

from __future__ import annotations

import json
import math
from pathlib import Path

import joblib
import numpy as np
import pytest

from src.features.offline_builder import build_offline_features
from src.models.baseline import BASELINE_MODEL_NAME, train_baseline_logreg
from src.models.metrics import (
    compute_pr_auc,
    compute_precision_at_ks,
    compute_roc_auc,
    evaluate_predictions,
    find_optimal_f1_threshold,
    log_model_benchmark,
    precision_at_k,
    recall_at_fpr_target,
)
from tests.test_day02_features import _generate_multi_account_multiday_rows, _make_qa_settings, _write_splits


def test_metrics_ranking_threshold_and_confusion_matrix() -> None:
    """Verify PR-AUC, ROC-AUC, Precision@k, Recall@1%FPR, and val-only F1 threshold selection."""
    # 100 transactions: top 3 probabilities are positives, 1 positive further down
    y_true = np.zeros(100, dtype=np.int8)
    y_true[[0, 1, 2, 10]] = 1

    y_prob = np.linspace(0.99, 0.01, num=100, dtype=np.float64)
    # Give row 10 a lower score so top-3 are perfect, top-5 has 3/5=0.6
    y_prob[10] = 0.25

    pr_auc = compute_pr_auc(y_true, y_prob)
    roc_auc = compute_roc_auc(y_true, y_prob)
    assert 0.75 < pr_auc <= 1.0
    # 3 positives rank above all 96 negatives; row 10 (0.25) ranks above 25 negatives
    expected_roc_auc = (3 * 96 + 25) / (4 * 96)
    assert math.isclose(roc_auc, expected_roc_auc, rel_tol=1e-6)

    # Precision@k checks (also handles k > n gracefully)
    assert math.isclose(precision_at_k(y_true, y_prob, 3), 1.0, rel_tol=1e-9)
    p_ks = compute_precision_at_ks(y_true, y_prob, ks=(2, 5, 200))
    assert math.isclose(p_ks["precision_at_2"], 1.0, rel_tol=1e-9)
    assert math.isclose(p_ks["precision_at_5"], 0.6, rel_tol=1e-9)
    assert math.isclose(p_ks["precision_at_200"], 0.04, rel_tol=1e-9)

    # Recall @ 1% FPR: with 96 negatives, 1% FPR allows floor(0.96)=0 false positives -> 3/4 = 0.75
    rec_1pct = recall_at_fpr_target(y_true, y_prob, max_fpr=0.01)
    assert math.isclose(rec_1pct, 0.75, rel_tol=1e-9)

    # Optimal F1 threshold should isolate the top-3 positives (threshold ~ 0.97) -> P=1, R=0.75, F1=6/7
    opt_t = find_optimal_f1_threshold(y_true, y_prob)
    assert 0.95 <= opt_t <= 0.98

    metrics = evaluate_predictions(y_true, y_prob, threshold=opt_t)
    assert metrics["true_positives"] == 3
    assert metrics["false_positives"] == 0
    assert metrics["false_negatives"] == 1
    assert metrics["true_negatives"] == 96
    assert math.isclose(metrics["precision"], 1.0, rel_tol=1e-9)
    assert math.isclose(metrics["recall"], 0.75, rel_tol=1e-9)
    assert math.isclose(metrics["f1"], 6.0 / 7.0, rel_tol=1e-6)
    assert math.isclose(metrics["alert_rate"], 0.03, rel_tol=1e-9)


def test_log_model_benchmark_preserves_previous_models(tmp_path: Path) -> None:
    """Calling log_model_benchmark must safely merge new models without overwriting old ones."""
    report_path = tmp_path / "reports" / "model_benchmark_sparkov.json"

    log_model_benchmark(
        model_name="logistic_regression_baseline",
        dataset="sparkov",
        val_metrics={"pr_auc": 0.42},
        test_metrics={"pr_auc": 0.40},
        metadata={"train_seconds": 1.2},
        report_path=report_path,
    )
    log_model_benchmark(
        model_name="lightgbm_hybrid",
        dataset="sparkov",
        val_metrics={"pr_auc": 0.88},
        test_metrics={"pr_auc": 0.86},
        metadata={"train_seconds": 3.4},
        report_path=report_path,
    )

    doc = json.loads(report_path.read_text(encoding="utf-8"))
    assert doc["dataset"] == "sparkov"
    assert set(doc["models"].keys()) == {"logistic_regression_baseline", "lightgbm_hybrid"}
    assert doc["models"]["logistic_regression_baseline"]["test_metrics"]["pr_auc"] == 0.40
    assert doc["models"]["lightgbm_hybrid"]["test_metrics"]["pr_auc"] == 0.86


def test_baseline_logreg_end_to_end(tmp_path: Path) -> None:
    """Run Day 02 offline features + Day 03 baseline end-to-end on synthetic multi-account data."""
    rows = _generate_multi_account_multiday_rows(120, seed=99)
    cfg = _make_qa_settings(tmp_path)
    _write_splits(
        cfg.processed_dataset_dir("sparkov"),
        train_rows=rows[:80],
        val_rows=rows[80:100],
        test_rows=rows[100:],
    )
    build_offline_features("sparkov", settings=cfg)

    res = train_baseline_logreg("sparkov", settings=cfg)

    assert res.model_path.exists()
    assert res.model_path.name == "baseline_logreg.joblib"
    assert res.benchmark_path.exists()
    assert 0.0 <= res.threshold <= 1.0
    assert res.val_metrics["support"] == 20
    assert res.test_metrics["support"] == 20
    assert 0.0 < res.single_row_inference_ms < 500.0

    # Verify serialized joblib bundle reloads and predicts cleanly
    bundle = joblib.load(res.model_path)
    assert bundle["model_name"] == BASELINE_MODEL_NAME
    assert len(bundle["feature_names"]) == 42
    sample_vec = np.zeros((1, len(bundle["feature_names"])), dtype=np.float32)
    prob = float(bundle["pipeline"].predict_proba(sample_vec)[0, 1])
    assert 0.0 <= prob <= 1.0

    # Verify benchmark JSON structure
    bench = json.loads(res.benchmark_path.read_text(encoding="utf-8"))
    entry = bench["models"][BASELINE_MODEL_NAME]
    assert entry["val_metrics"]["threshold"] == res.threshold
    assert entry["test_metrics"]["threshold"] == res.threshold
    assert "precision_at_50" in entry["test_metrics"]
    assert "recall_at_fpr_1pct" in entry["test_metrics"]
