from __future__ import annotations

import json
import time

import lightgbm as lgb
import numpy as np
import pytest

from src.models.explainer import (
    FraudShapExplainer,
    label_for,
    normalise_shap_values,
    scalar_base_value,
)


def test_normalise_shapes() -> None:
    a = np.arange(6.0).reshape(2, 3)
    assert np.array_equal(normalise_shap_values(a, 3), a)
    three = np.stack([-a, a], axis=2)
    assert np.array_equal(normalise_shap_values(three, 3), a)
    assert np.array_equal(normalise_shap_values([-a, a], 3), a)
    with pytest.raises(ValueError):
        normalise_shap_values(a, 4)


def test_base_value_variants() -> None:
    assert scalar_base_value(0.5) == 0.5
    assert scalar_base_value(np.array(0.25)) == 0.25
    assert scalar_base_value([-1.0, 1.0]) == 1.0


def test_label_fallback() -> None:
    assert label_for("merchant_fraud_rate") == "Merchant Historical Fraud Rate"
    assert label_for("txn_count_24h") == "Txn Count 24H"


@pytest.fixture(scope="module")
def tiny_model() -> tuple[lgb.Booster, np.ndarray, list[str]]:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(800, 6)).astype(np.float32)
    y = ((X[:, 0] + 0.5 * X[:, 1] + rng.normal(0, 0.3, 800)) > 1.0).astype(int)
    booster = lgb.train(
        {"objective": "binary", "verbose": -1, "num_leaves": 8, "seed": 1},
        lgb.Dataset(X, y),
        num_boost_round=30,
    )
    return booster, X, [f"f_{i}" for i in range(6)]


def test_explain_single_contract(tiny_model) -> None:
    booster, X, names = tiny_model
    expl = FraudShapExplainer.from_lgbm(booster, names)
    out = expl.explain_single(X[0], {n: float(v) for n, v in zip(names, X[0])}, top_k=3)
    json.dumps(out)
    d = [r["shap_value"] for r in out["top_risk_drivers"]]
    m = [r["shap_value"] for r in out["top_mitigating_factors"]]
    assert all(v > 0 for v in d) and d == sorted(d, reverse=True)
    assert all(v < 0 for v in m) and m == sorted(m)
    margin = float(booster.predict(X[:1], raw_score=True)[0])
    assert abs(out["prediction_margin"] - margin) < 1e-4
    assert expl.verify_additivity(X[:100], booster)["passed"]


def test_explain_latency(tiny_model) -> None:
    booster, X, names = tiny_model
    expl = FraudShapExplainer.from_lgbm(booster, names)
    expl.explain_single(X[0])
    t0 = time.perf_counter()
    for i in range(50):
        expl.explain_single(X[i])
    assert (time.perf_counter() - t0) / 50 * 1000 < 50
