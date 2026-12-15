"""Validation-only probability calibration and PR-AUC optimal weighted ensemble (Day 04 Part B).

Implements:
- Zero-test-leakage probability calibration per booster (`lgbm`, `xgb`, `catboost`) comparing
  `IsotonicRegression(out_of_bounds="clip")` vs. `PlattCalibrator` via 5-fold stratified
  out-of-fold validation Brier Score (`brier_score_loss`).
- Non-negative simplex weight search `[w_lgbm, w_xgb, w_cat]` (`sum = 1.0`) via fine simplex
  grid + Dirichlet random/local refinement strictly on `val` OOF calibrated predictions to
  maximize `pr_auc`.
- Untouched `test` evaluation logging Brier score (before vs. after calibration), `pr_auc`,
  `roc_auc`, `precision_at_k`, `F1`, `FP`, and `FN` under `"calibrated_hybrid_ensemble"` in
  `reports/model_benchmark_{dataset}.json`.
- Saves `artifacts/models/{dataset}/ensemble_config.joblib` for `FraudEnsembleScorer`.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import polars as pl
from numpy.typing import NDArray
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import StratifiedKFold

from src.config import DatasetName, Settings, get_logger, get_settings
from src.models.metrics import (
    compute_pr_auc,
    evaluate_predictions,
    find_optimal_f1_threshold,
    log_model_benchmark,
)

logger = get_logger(__name__)

ENSEMBLE_MODEL_NAME = "calibrated_hybrid_ensemble"

BOOSTER_KEYS: tuple[tuple[str, str], ...] = (
    ("lgbm", "prob_lightgbm_hybrid"),
    ("xgb", "prob_xgboost_hybrid"),
    ("catboost", "prob_catboost_hybrid"),
)


class PlattCalibrator:
    """Top-level picklable Logistic Platt scaling calibrator on clipped log-odds."""

    def __init__(self, eps: float = 1e-6) -> None:
        self.eps = float(eps)
        self.coef_: float = 1.0
        self.intercept_: float = 0.0

    def _to_logits(self, probs: NDArray[np.float64]) -> NDArray[np.float64]:
        arr = np.asarray(probs, dtype=np.float64).ravel()
        clipped = np.clip(arr, self.eps, 1.0 - self.eps)
        return np.log(clipped / (1.0 - clipped))

    def fit(self, probs: NDArray[np.float64], y: NDArray[np.int8]) -> PlattCalibrator:
        """Fit 1-D logistic regression mapping raw booster log-odds to calibrated probabilities."""
        x_logit = self._to_logits(probs).reshape(-1, 1)
        y_arr = np.asarray(y, dtype=np.int8).ravel()
        lr = LogisticRegression(solver="lbfgs", max_iter=300, random_state=42)
        lr.fit(x_logit, y_arr)
        self.coef_ = float(lr.coef_[0, 0])
        self.intercept_ = float(lr.intercept_[0])
        return self

    def predict(self, probs: NDArray[np.float64] | list[float]) -> NDArray[np.float64]:
        """Predict calibrated probabilities in `[0.0, 1.0]` using pure NumPy sigmoid."""
        logits = self._to_logits(np.asarray(probs, dtype=np.float64))
        z = np.clip(self.coef_ * logits + self.intercept_, -60.0, 60.0)
        return 1.0 / (1.0 + np.exp(-z))

    def predict_single(self, prob: float) -> float:
        """Fast scalar calibration without array allocation overhead."""
        p = min(1.0 - self.eps, max(self.eps, float(prob)))
        logit = float(np.log(p / (1.0 - p)))
        z = min(60.0, max(-60.0, self.coef_ * logit + self.intercept_))
        return float(1.0 / (1.0 + np.exp(-z)))


@dataclass(slots=True)
class EnsembleRunResult:
    """Summary metrics and artifact paths returned by `train_calibrated_ensemble`."""

    dataset: DatasetName
    config_path: Path
    benchmark_path: Path
    weights: dict[str, float]
    calibration_methods: dict[str, str]
    threshold: float
    val_brier_before: float
    val_brier_after: float
    test_brier_before: float
    test_brier_after: float
    val_metrics: dict[str, Any]
    test_metrics: dict[str, Any]
    fit_seconds: float


def _fit_best_calibrator_on_val(
    y_val: NDArray[np.int8],
    p_val: NDArray[np.float64],
    *,
    seed: int = 42,
) -> tuple[str, IsotonicRegression | PlattCalibrator, NDArray[np.float64], dict[str, float]]:
    """Compare Isotonic vs. Platt scaling strictly on `val` via OOF Brier Score and fit winner."""
    raw_brier = float(brier_score_loss(y_val, np.clip(p_val, 0.0, 1.0)))
    n_pos = int(np.sum(y_val == 1))
    n_neg = int(np.sum(y_val == 0))
    n_splits = min(5, n_pos, n_neg)

    if n_splits >= 2:
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        oof_iso = np.empty_like(p_val, dtype=np.float64)
        oof_platt = np.empty_like(p_val, dtype=np.float64)

        for tr_idx, va_idx in skf.split(p_val.reshape(-1, 1), y_val):
            iso_fold = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
            iso_fold.fit(p_val[tr_idx], y_val[tr_idx])
            oof_iso[va_idx] = np.asarray(iso_fold.predict(p_val[va_idx]), dtype=np.float64)

            platt_fold = PlattCalibrator().fit(p_val[tr_idx], y_val[tr_idx])
            oof_platt[va_idx] = platt_fold.predict(p_val[va_idx])

        iso_brier = float(brier_score_loss(y_val, oof_iso))
        platt_brier = float(brier_score_loss(y_val, oof_platt))
    else:
        iso_full = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(p_val, y_val)
        oof_iso = np.asarray(iso_full.predict(p_val), dtype=np.float64)
        platt_full = PlattCalibrator().fit(p_val, y_val)
        oof_platt = platt_full.predict(p_val)
        iso_brier = float(brier_score_loss(y_val, oof_iso))
        platt_brier = float(brier_score_loss(y_val, oof_platt))

    if iso_brier <= platt_brier:
        method = "isotonic"
        final_cal: IsotonicRegression | PlattCalibrator = IsotonicRegression(
            y_min=0.0, y_max=1.0, out_of_bounds="clip"
        ).fit(p_val, y_val)
        oof_selected = oof_iso
    else:
        method = "platt"
        final_cal = PlattCalibrator().fit(p_val, y_val)
        oof_selected = oof_platt

    diagnostics = {
        "val_raw_brier": round(raw_brier, 7),
        "val_oof_isotonic_brier": round(iso_brier, 7),
        "val_oof_platt_brier": round(platt_brier, 7),
        "selected_oof_brier": round(min(iso_brier, platt_brier), 7),
    }
    return method, final_cal, oof_selected, diagnostics


def _optimize_simplex_weights_pr_auc(
    y_val: NDArray[np.int8],
    cal_matrix_val: NDArray[np.float64],
    *,
    grid_step: float = 0.05,
    dirichlet_samples: int = 150,
    seed: int = 42,
) -> tuple[NDArray[np.float64], float]:
    """Find non-negative weights `[w_lgbm, w_xgb, w_cat]` summing to 1.0 maximizing `val` PR-AUC."""
    candidates: list[NDArray[np.float64]] = [
        np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=np.float64),
        np.array([1.0, 0.0, 0.0], dtype=np.float64),
        np.array([0.0, 1.0, 0.0], dtype=np.float64),
        np.array([0.0, 0.0, 1.0], dtype=np.float64),
    ]

    steps = int(round(1.0 / grid_step))
    for i in range(steps + 1):
        for j in range(steps + 1 - i):
            k = steps - i - j
            candidates.append(np.array([i / steps, j / steps, k / steps], dtype=np.float64))

    rng = np.random.default_rng(seed)
    dirichlet_draws = rng.dirichlet(alpha=[1.0, 1.0, 1.0], size=dirichlet_samples)
    candidates.extend(dirichlet_draws)

    best_w = candidates[0]
    best_pr_auc = -1.0

    for w in candidates:
        blend = cal_matrix_val @ w
        score = compute_pr_auc(y_val, blend)
        if score > best_pr_auc + 1e-12:
            best_pr_auc = score
            best_w = w

    # Fine local simplex refinement around the top candidate
    fine_noise = rng.normal(loc=0.0, scale=0.02, size=(60, 3))
    for delta in fine_noise:
        w_cand = np.clip(best_w + delta, 0.0, 1.0)
        s = float(np.sum(w_cand))
        if s <= 0.0:
            continue
        w_cand = w_cand / s
        score = compute_pr_auc(y_val, cal_matrix_val @ w_cand)
        if score > best_pr_auc + 1e-12:
            best_pr_auc = score
            best_w = w_cand

    best_w = best_w / float(np.sum(best_w))
    return best_w, float(best_pr_auc)


def _apply_calibrator(
    calibrator: IsotonicRegression | PlattCalibrator,
    probs: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Transform raw booster probabilities into calibrated `[0.0, 1.0]` probabilities."""
    preds = np.asarray(calibrator.predict(probs), dtype=np.float64)
    return np.clip(preds, 0.0, 1.0)


def _print_ensemble_summary(result: EnsembleRunResult) -> None:
    """Print calibration Brier drop, optimal weights, and val vs. untouched test summary."""
    w = result.weights
    m = result.calibration_methods
    vm = result.val_metrics
    tm = result.test_metrics
    border = "=" * 78

    print(f"\n{border}")
    print(f"FraudShield AI — {ENSEMBLE_MODEL_NAME} ({result.dataset}) | Fit: {result.fit_seconds:.2f}s")
    print(border)
    print(
        f"Optimal Weights : lgbm={w['lgbm']:.4f} ({m['lgbm']}), "
        f"xgb={w['xgb']:.4f} ({m['xgb']}), catboost={w['catboost']:.4f} ({m['catboost']})"
    )
    print(
        f"Val Brier Score : {result.val_brier_before:.6f} (before) -> "
        f"{result.val_brier_after:.6f} (after)"
    )
    print(
        f"Test Brier Score: {result.test_brier_before:.6f} (before) -> "
        f"{result.test_brier_after:.6f} (after)"
    )
    print("-" * 78)
    print(f"{'Metric':<26} | {'Validation':>20} | {'Test (Untouched)':>20}")
    print("-" * 78)
    rows = [
        ("PR-AUC (AP)", f"{vm['pr_auc']:.5f}", f"{tm['pr_auc']:.5f}"),
        ("ROC-AUC", f"{vm['roc_auc']:.5f}", f"{tm['roc_auc']:.5f}"),
        ("Brier Score", f"{result.val_brier_after:.6f}", f"{result.test_brier_after:.6f}"),
        ("Precision@50", f"{vm['precision_at_50']:.4f}", f"{tm['precision_at_50']:.4f}"),
        ("Precision@100", f"{vm['precision_at_100']:.4f}", f"{tm['precision_at_100']:.4f}"),
        ("Precision@500", f"{vm['precision_at_500']:.4f}", f"{tm['precision_at_500']:.4f}"),
        ("Recall @ 1% FPR", f"{vm['recall_at_fpr_1pct']:.5f}", f"{tm['recall_at_fpr_1pct']:.5f}"),
        ("Threshold (val-tuned)", f"{result.threshold:.6f}", f"{result.threshold:.6f}"),
        ("Precision", f"{vm['precision']:.5f}", f"{tm['precision']:.5f}"),
        ("Recall", f"{vm['recall']:.5f}", f"{tm['recall']:.5f}"),
        ("F1 Score", f"{vm['f1']:.5f}", f"{tm['f1']:.5f}"),
        ("FP / FN", f"{vm['FP']:,} / {vm['FN']:,}", f"{tm['FP']:,} / {tm['FN']:,}"),
    ]
    for label, v_s, t_s in rows:
        print(f"{label:<26} | {v_s:>20} | {t_s:>20}")
    print(border)


def train_calibrated_ensemble(
    dataset: DatasetName = "sparkov",
    *,
    sample: bool = False,
    sample_eval_rows: int = 25_000,
    settings: Settings | None = None,
) -> EnsembleRunResult:
    """Fit validation-only probability calibrators & weights, evaluate untouched test, and save config."""
    t0 = time.perf_counter()
    cfg = settings or get_settings()
    cfg.ensure_directories(dataset)

    model_dir = cfg.model_dataset_dir(dataset)
    oof_path = model_dir / "oof_val_test_preds.parquet"
    contract_path = model_dir / "booster_feature_contract.json"

    if not oof_path.exists():
        raise FileNotFoundError(
            f"Missing booster OOF predictions Parquet: {oof_path}. "
            f"Run `python -m src.models.train_boosters --dataset {dataset}` first."
        )
    if not contract_path.exists():
        raise FileNotFoundError(f"Missing booster feature contract: {contract_path}")

    contract_doc = json.loads(contract_path.read_text(encoding="utf-8"))
    oof_df = pl.read_parquet(oof_path)

    val_df = oof_df.filter(pl.col("split") == "val")
    test_df = oof_df.filter(pl.col("split") == "test")
    if sample:
        val_df = val_df.head(sample_eval_rows)
        test_df = test_df.head(sample_eval_rows)

    if val_df.height == 0 or test_df.height == 0:
        raise ValueError("Both 'val' and 'test' splits in oof_val_test_preds.parquet must be non-empty.")

    y_val = val_df["target"].to_numpy().astype(np.int8, copy=False)
    y_test = test_df["target"].to_numpy().astype(np.int8, copy=False)

    raw_val_probs: dict[str, NDArray[np.float64]] = {}
    raw_test_probs: dict[str, NDArray[np.float64]] = {}
    calibrators: dict[str, IsotonicRegression | PlattCalibrator] = {}
    calibration_methods: dict[str, str] = {}
    calibration_diagnostics: dict[str, dict[str, float]] = {}
    oof_cal_val_cols: list[NDArray[np.float64]] = []
    full_cal_val_cols: list[NDArray[np.float64]] = []
    full_cal_test_cols: list[NDArray[np.float64]] = []

    for short_key, col_name in BOOSTER_KEYS:
        if col_name not in val_df.columns:
            raise KeyError(f"Column {col_name!r} missing from {oof_path}")

        p_v = val_df[col_name].to_numpy().astype(np.float64, copy=False)
        p_t = test_df[col_name].to_numpy().astype(np.float64, copy=False)
        raw_val_probs[short_key] = p_v
        raw_test_probs[short_key] = p_t

        method, cal, oof_v_cal, diag = _fit_best_calibrator_on_val(y_val, p_v)
        calibrators[short_key] = cal
        calibration_methods[short_key] = method
        calibration_diagnostics[short_key] = {
            **diag,
            "test_raw_brier": round(float(brier_score_loss(y_test, np.clip(p_t, 0.0, 1.0))), 7),
            "test_calibrated_brier": round(
                float(brier_score_loss(y_test, _apply_calibrator(cal, p_t))), 7
            ),
        }

        oof_cal_val_cols.append(oof_v_cal)
        full_cal_val_cols.append(_apply_calibrator(cal, p_v))
        full_cal_test_cols.append(_apply_calibrator(cal, p_t))

    # Optimize weights strictly on validation OOF calibrated probabilities
    oof_cal_val_matrix = np.column_stack(oof_cal_val_cols)
    full_cal_val_matrix = np.column_stack(full_cal_val_cols)
    full_cal_test_matrix = np.column_stack(full_cal_test_cols)

    raw_val_matrix = np.column_stack([raw_val_probs[k] for k, _ in BOOSTER_KEYS])
    raw_test_matrix = np.column_stack([raw_test_probs[k] for k, _ in BOOSTER_KEYS])

    weight_vec, oof_val_best_pr_auc = _optimize_simplex_weights_pr_auc(y_val, oof_cal_val_matrix)
    weights_dict = {
        short_key: round(float(weight_vec[idx]), 6)
        for idx, (short_key, _) in enumerate(BOOSTER_KEYS)
    }
    # Normalize rounded dictionary to sum to 1.0 exactly
    w_sum = sum(weights_dict.values())
    weight_arr = np.array([weights_dict[k] / w_sum for k, _ in BOOSTER_KEYS], dtype=np.float64)
    weights_dict = {
        short_key: float(weight_arr[idx]) for idx, (short_key, _) in enumerate(BOOSTER_KEYS)
    }

    # Uncalibrated vs calibrated blended probabilities
    uncal_blend_val = np.clip(raw_val_matrix @ weight_arr, 0.0, 1.0)
    uncal_blend_test = np.clip(raw_test_matrix @ weight_arr, 0.0, 1.0)

    # Use OOF calibrated blend on `val` for honest threshold tuning & val metrics,
    # and full-val-fitted calibrators on untouched `test` (matching deployed FraudEnsembleScorer)
    cal_blend_val_oof = np.clip(oof_cal_val_matrix @ weight_arr, 0.0, 1.0)
    cal_blend_val_full = np.clip(full_cal_val_matrix @ weight_arr, 0.0, 1.0)
    cal_blend_test = np.clip(full_cal_test_matrix @ weight_arr, 0.0, 1.0)

    val_brier_before = float(brier_score_loss(y_val, uncal_blend_val))
    val_brier_after = float(brier_score_loss(y_val, cal_blend_val_oof))
    val_brier_in_sample = float(brier_score_loss(y_val, cal_blend_val_full))

    test_brier_before = float(brier_score_loss(y_test, uncal_blend_test))
    test_brier_after = float(brier_score_loss(y_test, cal_blend_test))

    # Threshold selected strictly on validation calibrated OOF predictions
    threshold = find_optimal_f1_threshold(y_val, cal_blend_val_oof)

    val_metrics = evaluate_predictions(y_val, cal_blend_val_oof, threshold=threshold)
    val_metrics["brier_score_before_calibration"] = val_brier_before
    val_metrics["brier_score"] = val_brier_after
    val_metrics["brier_score_in_sample"] = val_brier_in_sample

    test_metrics = evaluate_predictions(y_test, cal_blend_test, threshold=threshold)
    test_metrics["brier_score_before_calibration"] = test_brier_before
    test_metrics["brier_score"] = test_brier_after

    fit_seconds = round(time.perf_counter() - t0, 3)

    # Extract fast lookup knots for Isotonic calibrators so single-row inference is sub-microsecond
    isotonic_knots: dict[str, dict[str, list[float]]] = {}
    platt_params: dict[str, dict[str, float]] = {}
    for key, cal in calibrators.items():
        if isinstance(cal, IsotonicRegression):
            isotonic_knots[key] = {
                "x": [float(v) for v in cal.X_thresholds_.tolist()],
                "y": [float(v) for v in cal.y_thresholds_.tolist()],
            }
        elif isinstance(cal, PlattCalibrator):
            platt_params[key] = {
                "coef": cal.coef_,
                "intercept": cal.intercept_,
                "eps": cal.eps,
            }

    config_path = model_dir / "ensemble_config.joblib"
    ensemble_bundle: dict[str, Any] = {
        "dataset": dataset,
        "model_name": ENSEMBLE_MODEL_NAME,
        "generated_at_utc": datetime.now(tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "is_sample": sample,
        "weights": weights_dict,
        "booster_order": [k for k, _ in BOOSTER_KEYS],
        "calibration_methods": calibration_methods,
        "calibrators": calibrators,
        "isotonic_knots": isotonic_knots,
        "platt_params": platt_params,
        "threshold": threshold,
        "numeric_features": list(contract_doc["numeric_features"]),
        "categorical_features": list(contract_doc["categorical_features"]),
        "feature_names": list(contract_doc["all_model_features"]),
        "categorical_vocab": dict(contract_doc["categorical_vocab"]),
        "unknown_category_code": int(contract_doc.get("unknown_category_code", 0)),
        "brier_summary": {
            "val_before": val_brier_before,
            "val_after_oof": val_brier_after,
            "test_before": test_brier_before,
            "test_after": test_brier_after,
        },
        "per_booster_calibration": calibration_diagnostics,
    }
    joblib.dump(ensemble_bundle, config_path)

    # Benchmark end-to-end single-row latency via FraudEnsembleScorer when native models exist
    single_row_ms: float | None = None
    required_models = (
        model_dir / "autoencoder.pt",
        model_dir / "lgbm_hybrid.txt",
        model_dir / "xgb_hybrid.ubj",
        model_dir / "catboost_hybrid.cbm",
    )
    if all(p.exists() for p in required_models):
        from src.models.inference import FraudEnsembleScorer

        scorer = FraudEnsembleScorer.load(model_dir, dataset=dataset, settings=cfg)
        dummy_feat = {c: 0.0 for c in contract_doc["numeric_features"]}
        for c in contract_doc["categorical_features"]:
            dummy_feat[c] = "UNKNOWN"
        _ = scorer.predict_from_features(dummy_feat)
        t_lat = time.perf_counter()
        n_bench = 60
        for _ in range(n_bench):
            _ = scorer.predict_from_features(dummy_feat)
        single_row_ms = round(((time.perf_counter() - t_lat) * 1000.0) / n_bench, 4)
        val_metrics["single_row_inference_ms"] = single_row_ms
        test_metrics["single_row_inference_ms"] = single_row_ms

    benchmark_path = cfg.REPORTS_DIR / f"model_benchmark_{dataset}.json"
    metadata: dict[str, Any] = {
        "is_sample": sample,
        "fit_seconds": fit_seconds,
        "single_row_inference_ms": single_row_ms,
        "weights": weights_dict,
        "calibration_methods": calibration_methods,
        "oof_val_pr_auc_at_opt_weights": round(oof_val_best_pr_auc, 6),
        "brier_summary": ensemble_bundle["brier_summary"],
        "per_booster_calibration": calibration_diagnostics,
        "config_artifact": str(config_path),
    }
    log_model_benchmark(
        model_name=ENSEMBLE_MODEL_NAME,
        dataset=dataset,
        val_metrics=val_metrics,
        test_metrics=test_metrics,
        metadata=metadata,
        report_path=benchmark_path,
    )

    logger.info(
        "Completed validation-only probability calibration and ensemble blending",
        extra={
            "dataset": dataset,
            "weights": weights_dict,
            "calibration_methods": calibration_methods,
            "val_brier_before": round(val_brier_before, 6),
            "val_brier_after": round(val_brier_after, 6),
            "test_brier_before": round(test_brier_before, 6),
            "test_brier_after": round(test_brier_after, 6),
            "val_pr_auc": round(val_metrics["pr_auc"], 5),
            "test_pr_auc": round(test_metrics["pr_auc"], 5),
            "test_f1": round(test_metrics["f1"], 5),
            "test_fp": test_metrics["FP"],
            "test_fn": test_metrics["FN"],
            "fit_seconds": fit_seconds,
        },
    )

    result = EnsembleRunResult(
        dataset=dataset,
        config_path=config_path,
        benchmark_path=benchmark_path,
        weights=weights_dict,
        calibration_methods=calibration_methods,
        threshold=threshold,
        val_brier_before=val_brier_before,
        val_brier_after=val_brier_after,
        test_brier_before=test_brier_before,
        test_brier_after=test_brier_after,
        val_metrics=val_metrics,
        test_metrics=test_metrics,
        fit_seconds=fit_seconds,
    )
    _print_ensemble_summary(result)
    return result


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for `python -m src.models.ensemble`."""
    parser = argparse.ArgumentParser(
        prog="python -m src.models.ensemble",
        description="FraudShield AI Day 04 (Part B) probability calibration & ensemble optimizer.",
    )
    parser.add_argument(
        "--dataset",
        choices=["sparkov", "ulb"],
        default=None,
        help="Target dataset (defaults to PRIMARY_DATASET / 'sparkov').",
    )
    parser.add_argument(
        "--sample",
        action="store_true",
        help="Run on chronological subsample of oof_val_test_preds.parquet.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for `python -m src.models.ensemble`."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    settings = get_settings()
    dataset: DatasetName = args.dataset or settings.PRIMARY_DATASET
    train_calibrated_ensemble(
        dataset=dataset,
        sample=bool(args.sample),
        settings=settings,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
