"""Day 05 Part A: cost-sensitive threshold optimisation & 3-tier risk policy.

Thresholds are selected strictly on validation and applied untouched to test
(Bahnsen et al., 2016 savings; Dal Pozzolo et al., 2018 review-capacity guardrail).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray
from pydantic import BaseModel, Field

from src.config import DatasetName, Settings, get_logger, get_settings

logger = get_logger(__name__)

TIERS: tuple[str, str, str] = ("APPROVE", "REVIEW", "BLOCK")


class CostConfig(BaseModel):
    """Illustrative INR cost matrix for the 3-tier policy."""

    investigation_cost_inr: float = Field(150.0, ge=0.0)
    false_block_friction_inr: float = Field(300.0, ge=0.0)
    fraud_recovery_rate_on_review: float = Field(0.85, ge=0.0, le=1.0)
    currency_conversion_factor: float = Field(84.0, gt=0.0)
    max_daily_review_rate: float = Field(0.05, gt=0.0, le=1.0)


def apply_decision_policy(fraud_prob: float, policy: dict[str, Any]) -> str:
    """Map a calibrated fraud probability to `APPROVE` / `REVIEW` / `BLOCK`."""
    thresholds = policy.get("thresholds", policy)
    p = float(fraud_prob)
    if p >= float(thresholds["block_threshold"]):
        return "BLOCK"
    if p >= float(thresholds["review_threshold"]):
        return "REVIEW"
    return "APPROVE"


def tier_assignments(
    probs: NDArray[np.float64], review_thr: float, block_thr: float
) -> NDArray[np.int8]:
    """0 = APPROVE, 1 = REVIEW, 2 = BLOCK."""
    tiers = np.zeros(probs.shape[0], dtype=np.int8)
    tiers[probs >= review_thr] = 1
    tiers[probs >= block_thr] = 2
    return tiers


def policy_cost(
    y: NDArray[np.int8],
    amount: NDArray[np.float64],
    tiers: NDArray[np.int8],
    cfg: CostConfig,
) -> float:
    """Total cost of a tier assignment (amount must already be in INR)."""
    fraud = y == 1
    approve, review, block = tiers == 0, tiers == 1, tiers == 2
    cost = float(amount[approve & fraud].sum())
    cost += cfg.investigation_cost_inr * float(review.sum())
    cost += (1.0 - cfg.fraud_recovery_rate_on_review) * float(amount[review & fraud].sum())
    cost += cfg.false_block_friction_inr * float((block & ~fraud).sum())
    return cost


def savings_pct(baseline: float, cost: float) -> float:
    return (baseline - cost) / max(baseline, 1e-6) * 100.0


def _candidate_thresholds(probs: NDArray[np.float64], max_review_rate: float) -> NDArray[np.float64]:
    n = probs.shape[0]
    desc = np.sort(probs)[::-1]
    max_rank = max(2, int(np.ceil(max_review_rate * n * 3)))
    ranks = np.unique(np.geomspace(1, min(max_rank, n), 300).astype(np.int64))
    from_ranks = desc[ranks - 1]
    grid = np.linspace(0.01, 0.99, 99)
    return np.unique(np.concatenate([from_ranks, grid]))


def sweep_policy(
    y: NDArray[np.int8],
    probs: NDArray[np.float64],
    amount_inr: NDArray[np.float64],
    cfg: CostConfig,
) -> dict[str, Any]:
    """Exhaustive vectorised `(review, block)` sweep maximising savings under the review-rate cap."""
    n = probs.shape[0]
    order = np.argsort(-probs, kind="stable")
    p_desc = probs[order]
    fraud = (y[order] == 1).astype(np.float64)
    amt_f = amount_inr[order] * fraud
    zero = np.zeros(1)
    c_fraud_cnt = np.concatenate([zero, np.cumsum(fraud)])
    c_fraud_amt = np.concatenate([zero, np.cumsum(amt_f)])
    baseline = float(c_fraud_amt[-1])

    thr = _candidate_thresholds(probs, cfg.max_daily_review_rate)
    asc = p_desc[::-1]
    counts = (n - np.searchsorted(asc, thr, side="left")).astype(np.int64)  # n with p >= t

    nr = counts[:, None]  # review-or-block count
    nb = counts[None, :]  # block count
    valid = (thr[:, None] < thr[None, :]) & (nb <= nr)
    n_review = nr - nb
    valid &= (n_review / n) <= cfg.max_daily_review_rate

    fc_r, fa_r = c_fraud_cnt[nr], c_fraud_amt[nr]
    fc_b, fa_b = c_fraud_cnt[nb], c_fraud_amt[nb]
    fraud_cnt_review = fc_r - fc_b
    fraud_amt_review = fa_r - fa_b
    legit_review = n_review - fraud_cnt_review
    legit_block = nb - fc_b

    cost = (
        (baseline - fa_r)
        + cfg.investigation_cost_inr * n_review
        + (1.0 - cfg.fraud_recovery_rate_on_review) * fraud_amt_review
        + cfg.false_block_friction_inr * legit_block
    )
    del legit_review
    sav = (baseline - cost) / max(baseline, 1e-6) * 100.0
    sav = np.where(valid, sav, -np.inf)
    if not np.isfinite(sav).any():
        raise ValueError("No feasible (review, block) pair under the review-rate guardrail.")

    best = sav.max()
    ties = np.argwhere(sav >= best - 1e-12)
    # tie-break: lower review volume, then higher block threshold
    ties_sorted = sorted(ties.tolist(), key=lambda ij: (int(n_review[ij[0], ij[1]]), -thr[ij[1]]))
    i, j = ties_sorted[0]
    return {
        "review_threshold": float(thr[i]),
        "block_threshold": float(thr[j]),
        "val_savings_pct": float(best),
        "candidates": int(valid.sum()),
    }


def threshold_curve(
    y: NDArray[np.int8],
    probs: NDArray[np.float64],
    amount_inr: NDArray[np.float64],
    cfg: CostConfig,
    points: int = 50,
) -> list[dict[str, float]]:
    """Single-threshold (auto-block) curve on val for the analytics slider."""
    fraud = y == 1
    baseline = float(amount_inr[fraud].sum())
    n = float(y.shape[0])
    out: list[dict[str, float]] = []
    for t in np.linspace(0.01, 0.99, points):
        flag = probs >= t
        tp = int((flag & fraud).sum())
        fp = int((flag & ~fraud).sum())
        fn = int((~flag & fraud).sum())
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-12)
        cost = float(amount_inr[~flag & fraud].sum()) + cfg.false_block_friction_inr * fp
        out.append(
            {
                "threshold": round(float(t), 6),
                "precision": round(prec, 6),
                "recall": round(rec, 6),
                "f1": round(f1, 6),
                "fp": fp,
                "fn": fn,
                "alert_rate": round((tp + fp) / n, 8),
                "estimated_savings_inr": round(baseline - cost, 2),
                "savings_pct": round(savings_pct(baseline, cost), 4),
            }
        )
    return out


def tier_breakdown(
    y: NDArray[np.int8],
    probs: NDArray[np.float64],
    amount_inr: NDArray[np.float64],
    review_thr: float,
    block_thr: float,
    cfg: CostConfig,
) -> dict[str, Any]:
    tiers = tier_assignments(probs, review_thr, block_thr)
    fraud = y == 1
    n_fraud = int(fraud.sum())
    n_legit = int((~fraud).sum())
    baseline = float(amount_inr[fraud].sum())
    cost = policy_cost(y, amount_inr, tiers, cfg)
    counts = {name: int((tiers == k).sum()) for k, name in enumerate(TIERS)}
    fraud_in = {name: int(((tiers == k) & fraud).sum()) for k, name in enumerate(TIERS)}
    return {
        "rows": int(y.shape[0]),
        "tier_counts": counts,
        "fraud_by_tier": fraud_in,
        "fraud_total": n_fraud,
        "review_rate": counts["REVIEW"] / max(y.shape[0], 1),
        "fraud_capture_rate": (fraud_in["REVIEW"] + fraud_in["BLOCK"]) / max(n_fraud, 1),
        "block_only_fraud_capture_rate": fraud_in["BLOCK"] / max(n_fraud, 1),
        "false_block_rate": (counts["BLOCK"] - fraud_in["BLOCK"]) / max(n_legit, 1),
        "baseline_cost_inr": baseline,
        "policy_cost_inr": cost,
        "estimated_savings_inr": baseline - cost,
        "savings_pct": savings_pct(baseline, cost),
    }


def _load_ensemble_probs(
    model_dir: Path, features_dir: Path, sample: bool, sample_rows: int
) -> dict[str, dict[str, NDArray[Any]]]:
    import joblib

    from src.models.ensemble import BOOSTER_KEYS, PlattCalibrator, _apply_calibrator  # noqa: F401

    oof = pl.read_parquet(model_dir / "oof_val_test_preds.parquet")
    cfg_doc = joblib.load(model_dir / "ensemble_config.joblib")
    weights: dict[str, float] = cfg_doc["weights"]
    calibrators = cfg_doc["calibrators"]

    result: dict[str, dict[str, NDArray[Any]]] = {}
    for split in ("val", "test"):
        part = oof.filter(pl.col("split") == split)
        feats = pl.read_parquet(features_dir / f"{split}_hybrid.parquet", columns=["unix_time", "target", "amount"])
        if sample:
            part, feats = part.head(sample_rows), feats.head(sample_rows)
        if part.height != feats.height:
            raise ValueError(f"{split}: preds rows {part.height} != hybrid rows {feats.height}")
        if not np.array_equal(part["unix_time"].to_numpy(), feats["unix_time"].to_numpy()) or not np.array_equal(
            part["target"].to_numpy(), feats["target"].to_numpy()
        ):
            raise ValueError(f"{split}: preds/hybrid rows are misaligned (unix_time/target mismatch)")
        prob = np.zeros(part.height, dtype=np.float64)
        for short, col in BOOSTER_KEYS:
            prob += float(weights[short]) * _apply_calibrator(
                calibrators[short], part[col].to_numpy().astype(np.float64)
            )
        result[split] = {
            "y": feats["target"].to_numpy().astype(np.int8),
            "amount": feats["amount"].to_numpy().astype(np.float64),
            "prob": np.clip(prob, 0.0, 1.0),
        }
    return result


def optimize_thresholds(
    dataset: DatasetName = "sparkov",
    *,
    sample: bool = False,
    sample_rows: int = 25_000,
    cost_config: CostConfig | None = None,
    settings: Settings | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    cfg = settings or get_settings()
    cfg.ensure_directories(dataset)
    cost_cfg = cost_config or CostConfig()
    model_dir = cfg.model_dataset_dir(dataset)
    features_dir = cfg.features_dataset_dir(dataset)

    data = _load_ensemble_probs(model_dir, features_dir, sample, sample_rows)
    f = cost_cfg.currency_conversion_factor
    v, t = data["val"], data["test"]
    v_amt, t_amt = v["amount"] * f, t["amount"] * f

    best = sweep_policy(v["y"], v["prob"], v_amt, cost_cfg)
    r_thr, b_thr = best["review_threshold"], best["block_threshold"]
    logger.info("Selected thresholds on val only", extra={"review": r_thr, "block": b_thr})

    policy: dict[str, Any] = {
        "dataset": dataset,
        "model": "calibrated_hybrid_ensemble",
        "is_sample": sample,
        "thresholds": {"review_threshold": r_thr, "block_threshold": b_thr},
        "cost_config": cost_cfg.model_dump(),
        "selection": {"split": "val", "objective": "max_savings_pct", **best},
        "val": tier_breakdown(v["y"], v["prob"], v_amt, r_thr, b_thr, cost_cfg),
        "test": tier_breakdown(t["y"], t["prob"], t_amt, r_thr, b_thr, cost_cfg),
        "runtime_seconds": round(time.perf_counter() - t0, 3),
    }
    curve = threshold_curve(v["y"], v["prob"], v_amt, cost_cfg)

    (model_dir / "decision_policy.json").write_text(json.dumps(policy, indent=2), encoding="utf-8")
    (model_dir / "threshold_curve.json").write_text(
        json.dumps({"dataset": dataset, "split": "val", "points": curve}, indent=2), encoding="utf-8"
    )
    return policy


def _print_summary(policy: dict[str, Any]) -> None:
    th = policy["thresholds"]
    print(f"\nReview threshold: {th['review_threshold']:.6f} | Block threshold: {th['block_threshold']:.6f}")
    print(f"{'split':<6}{'APPROVE':>10}{'REVIEW':>9}{'BLOCK':>8}{'capture':>9}{'falseBlk':>10}{'savings INR':>16}{'sav %':>8}")
    for s in ("val", "test"):
        d = policy[s]
        c = d["tier_counts"]
        print(
            f"{s:<6}{c['APPROVE']:>10,}{c['REVIEW']:>9,}{c['BLOCK']:>8,}"
            f"{d['fraud_capture_rate']:>9.2%}{d['false_block_rate']:>10.4%}"
            f"{d['estimated_savings_inr']:>16,.0f}{d['savings_pct']:>8.2f}"
        )


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Cost-sensitive 3-tier threshold optimiser.")
    p.add_argument("--dataset", choices=["sparkov", "paysim", "ulb"], default=None)
    p.add_argument("--sample", action="store_true")
    p.add_argument("--currency-factor", type=float, default=None)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    settings = get_settings()
    dataset: DatasetName = args.dataset or settings.PRIMARY_DATASET
    cc = CostConfig()
    if args.currency_factor is not None:
        cc = cc.model_copy(update={"currency_conversion_factor": args.currency_factor})
    policy = optimize_thresholds(dataset, sample=args.sample, cost_config=cc, settings=settings)
    _print_summary(policy)
    return 0


if __name__ == "__main__":
    sys.exit(main())
