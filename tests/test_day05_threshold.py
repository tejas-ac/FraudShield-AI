from __future__ import annotations

import numpy as np

from src.models.threshold_optimizer import (
    CostConfig,
    apply_decision_policy,
    policy_cost,
    sweep_policy,
    tier_assignments,
)


def test_tier_cost_formulas() -> None:
    cfg = CostConfig()
    y = np.array([1, 1, 0, 0, 1, 0], dtype=np.int8)
    amt = np.array([1000.0, 2000.0, 50.0, 60.0, 400.0, 70.0])
    p = np.array([0.1, 0.5, 0.5, 0.9, 0.95, 0.1])
    tiers = tier_assignments(p, 0.4, 0.8)
    assert tiers.tolist() == [0, 1, 1, 2, 2, 0]
    expected = 1000.0 + (150 + 0.15 * 2000.0) + 150 + 300 + 0.0 + 0.0
    assert abs(policy_cost(y, amt, tiers, cfg) - expected) < 1e-9


def test_sweep_respects_guardrail_and_order() -> None:
    rng = np.random.default_rng(0)
    n = 5000
    y = (rng.random(n) < 0.03).astype(np.int8)
    p = np.clip(rng.normal(0.1 + 0.7 * y, 0.15), 0, 1)
    amt = rng.uniform(10, 500, n)
    cfg = CostConfig()
    best = sweep_policy(y, p, amt, cfg)
    assert best["review_threshold"] < best["block_threshold"]
    tiers = tier_assignments(p, best["review_threshold"], best["block_threshold"])
    assert (tiers == 1).mean() <= cfg.max_daily_review_rate + 1e-12


def test_thresholds_ignore_other_split_labels() -> None:
    rng = np.random.default_rng(1)
    y = (rng.random(2000) < 0.05).astype(np.int8)
    p = np.clip(rng.normal(0.1 + 0.6 * y, 0.2), 0, 1)
    amt = rng.uniform(10, 300, 2000)
    a = sweep_policy(y, p, amt, CostConfig())
    b = sweep_policy(y.copy(), p.copy(), amt.copy(), CostConfig())
    assert a == b


def test_apply_decision_policy_boundaries() -> None:
    pol = {"thresholds": {"review_threshold": 0.3, "block_threshold": 0.7}}
    assert apply_decision_policy(0.29, pol) == "APPROVE"
    assert apply_decision_policy(0.3, pol) == "REVIEW"
    assert apply_decision_policy(0.69, pol) == "REVIEW"
    assert apply_decision_policy(0.7, pol) == "BLOCK"
