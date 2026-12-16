from __future__ import annotations

import json
import time
from typing import Any

import lightgbm as lgb
import numpy as np
import pytest

from src.models.drift import classify_psi, compute_feature_psi, fit_feature_bins
from src.models.explainer import FraudShapExplainer
from src.models.threshold_optimizer import CostConfig, apply_decision_policy, sweep_policy
from tests.test_day04_ensemble import day04_fixture_env  # noqa: F401  (shared fixture)


def test_cost_optimizer_respects_tier_order() -> None:
    rng = np.random.default_rng(3)
    n = 4000
    y = (rng.random(n) < 0.03).astype(np.int8)
    p = np.clip(rng.beta(1, 20, n) + 0.7 * y * rng.random(n), 0, 1)
    amt = rng.uniform(20, 800, n)
    best = sweep_policy(y, p, amt, CostConfig())
    r, b = best["review_threshold"], best["block_threshold"]
    assert 0.0 < r < b < 1.0
    pol = {"thresholds": {"review_threshold": r, "block_threshold": b}}
    assert apply_decision_policy(np.nextafter(r, 0), pol) == "APPROVE"
    assert apply_decision_policy(r, pol) == "REVIEW"
    assert apply_decision_policy(np.nextafter(b, 0), pol) == "REVIEW"
    assert apply_decision_policy(b, pol) == "BLOCK"


@pytest.fixture(scope="module")
def tiny_lgbm() -> tuple[lgb.Booster, np.ndarray, list[str]]:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(800, 8)).astype(np.float32)
    y = ((X[:, 0] - X[:, 2] + rng.normal(0, 0.4, 800)) > 1.2).astype(int)
    b = lgb.train({"objective": "binary", "verbose": -1, "num_leaves": 15, "seed": 7}, lgb.Dataset(X, y), 40)
    return b, X, [f"feat_{i}" for i in range(8)]


def test_shap_additivity_and_schema(tiny_lgbm) -> None:
    booster, X, names = tiny_lgbm
    expl = FraudShapExplainer.from_lgbm(booster, names)
    for i in range(10):
        sv = expl.shap_matrix(X[i : i + 1])[0]
        margin = float(booster.predict(X[i : i + 1], raw_score=True)[0])
        assert abs(expl.base_value + sv.sum() - margin) < 1e-4
    out = expl.explain_single(X[0], {n: float(v) for n, v in zip(names, X[0])})
    json.dumps(out)
    for key in ("base_value", "prediction_margin", "top_risk_drivers", "top_mitigating_factors", "explain_latency_ms"):
        assert key in out


def test_shap_single_row_latency(tiny_lgbm) -> None:
    booster, X, names = tiny_lgbm
    expl = FraudShapExplainer.from_lgbm(booster, names)
    expl.explain_single(X[0])
    t0 = time.perf_counter()
    for i in range(50):
        expl.explain_single(X[i])
    assert (time.perf_counter() - t0) / 50 * 1000 < 50


def test_psi_identical_vs_shifted_distributions() -> None:
    rng = np.random.default_rng(11)
    ref = rng.normal(0, 1, 20_000)
    entry = fit_feature_bins(ref)
    same = compute_feature_psi(rng.normal(0, 1, 20_000), entry)
    shifted = compute_feature_psi(rng.normal(1.5, 1, 20_000), entry)
    assert np.isfinite(same) and np.isfinite(shifted)
    assert same < 0.01 and classify_psi(same) == "STABLE"
    assert shifted >= 0.25 and classify_psi(shifted) == "SIGNIFICANT_DRIFT"
    binary = fit_feature_bins(rng.integers(0, 2, 1000))
    assert np.isfinite(compute_feature_psi(np.ones(500), binary))


def test_scorer_returns_decision_and_explanation(day04_fixture_env: dict[str, Any]) -> None:  # noqa: F811
    scorer = day04_fixture_env["scorer"]
    out = scorer.predict_raw_transaction(day04_fixture_env["test_rows"][0], user_history=[], explain=True)
    assert 0.0 <= out["fraud_prob"] <= 1.0
    assert out["decision"] in {"APPROVE", "REVIEW", "BLOCK"}
    assert set(out["thresholds"]) == {"review", "block"}
    assert out["explanation"] is not None
    json.dumps(out["explanation"])
    assert scorer.predict_raw_transaction(day04_fixture_env["test_rows"][0], explain=False)["explanation"] is None
