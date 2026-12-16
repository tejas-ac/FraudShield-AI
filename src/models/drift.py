"""Day 05 Part C: Population Stability Index (PSI) drift monitor."""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import UTC, datetime
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray

from src.config import DatasetName, Settings, get_logger, get_settings

logger = get_logger(__name__)

PSI_EPS = 1e-6
STABLE_MAX = 0.10
MODERATE_MAX = 0.25
SCORE_FEATURE = "fraud_prob"


def classify_psi(psi: float) -> str:
    if psi < STABLE_MAX:
        return "STABLE"
    if psi < MODERATE_MAX:
        return "MODERATE_DRIFT"
    return "SIGNIFICANT_DRIFT"


def _finite(values: Any) -> NDArray[np.float64]:
    arr = np.asarray(values, dtype=np.float64).ravel()
    return arr[np.isfinite(arr)]


def fit_feature_bins(values: Any, n_bins: int = 10) -> dict[str, Any]:
    """Quantile inner edges (deduplicated) with open outer bins; reference proportions."""
    arr = _finite(values)
    if arr.size == 0:
        return {"edges": [], "proportions": [1.0], "n": 0}
    qs = np.quantile(arr, np.linspace(0.0, 1.0, n_bins + 1)[1:-1])
    edges = np.unique(qs)
    counts = np.bincount(np.searchsorted(edges, arr, side="right"), minlength=edges.size + 1)
    return {
        "edges": [float(e) for e in edges],
        "proportions": [float(c) for c in counts / arr.size],
        "n": int(arr.size),
    }


def fit_reference_profile(
    ref_frame: pl.DataFrame,
    features: list[str],
    score_ref: NDArray[np.float64] | None = None,
    n_bins: int = 10,
) -> dict[str, Any]:
    profile: dict[str, Any] = {}
    for f in features:
        profile[f] = fit_feature_bins(ref_frame[f].cast(pl.Float64).to_numpy(), n_bins)
    if score_ref is not None:
        profile[SCORE_FEATURE] = fit_feature_bins(score_ref, n_bins)
    return profile


def compute_feature_psi(values: Any, ref_entry: dict[str, Any], eps: float = PSI_EPS) -> float:
    arr = _finite(values)
    edges = np.asarray(ref_entry["edges"], dtype=np.float64)
    expected = np.asarray(ref_entry["proportions"], dtype=np.float64)
    if arr.size == 0:
        return 0.0
    counts = np.bincount(np.searchsorted(edges, arr, side="right"), minlength=edges.size + 1)
    actual = counts / arr.size
    a = np.maximum(actual, eps)
    e = np.maximum(expected, eps)
    psi = float(np.sum((a - e) * np.log(a / e)))
    return psi if np.isfinite(psi) else 0.0


def compute_batch_drift(columns: dict[str, Any], reference: dict[str, Any]) -> dict[str, Any]:
    rows = []
    for f, vals in columns.items():
        if f not in reference:
            continue
        psi = compute_feature_psi(vals, reference[f])
        rows.append({"feature": f, "psi": round(psi, 6), "status": classify_psi(psi)})
    rows.sort(key=lambda r: -r["psi"])
    summary = {s: sum(r["status"] == s for r in rows) for s in ("STABLE", "MODERATE_DRIFT", "SIGNIFICANT_DRIFT")}
    return {"features": rows, "summary": summary, "max_psi": rows[0]["psi"] if rows else 0.0}


def run_drift_baseline(
    dataset: DatasetName = "sparkov",
    *,
    sample: bool = False,
    sample_rows: int = 25_000,
    settings: Settings | None = None,
) -> dict[str, Any]:
    import joblib

    from src.models.threshold_optimizer import _load_ensemble_probs

    t0 = time.perf_counter()
    cfg = settings or get_settings()
    cfg.ensure_directories(dataset)
    model_dir = cfg.model_dataset_dir(dataset)
    feat_dir = cfg.features_dataset_dir(dataset)
    bundle = joblib.load(model_dir / "ensemble_config.joblib")
    cats = set(bundle["categorical_features"])
    tracked = [f for f in bundle["feature_names"] if f not in cats]

    def load(split: str) -> pl.DataFrame:
        lf = pl.scan_parquet(feat_dir / f"{split}_hybrid.parquet").select(tracked)
        return (lf.head(sample_rows) if sample else lf).collect()

    train, val, test = load("train"), load("val"), load("test")
    probs = _load_ensemble_probs(model_dir, feat_dir, sample, sample_rows)

    reference = fit_reference_profile(train, tracked, probs["val"]["prob"])
    ref_doc = {
        "dataset": dataset,
        "generated_at_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "feature_reference_split": "train",
        "score_reference_split": "val",
        "n_bins": 10,
        "features": reference,
    }
    (model_dir / "drift_reference.json").write_text(json.dumps(ref_doc, indent=2), encoding="utf-8")

    def cols(df: pl.DataFrame) -> dict[str, Any]:
        return {f: df[f].cast(pl.Float64).to_numpy() for f in tracked}

    feat_ref = {f: reference[f] for f in tracked}
    score_psi = compute_feature_psi(probs["test"]["prob"], reference[SCORE_FEATURE])
    out = {
        "dataset": dataset,
        "is_sample": sample,
        "generated_at_utc": ref_doc["generated_at_utc"],
        "bands": {"STABLE": "<0.10", "MODERATE_DRIFT": "0.10-0.25", "SIGNIFICANT_DRIFT": ">=0.25"},
        "train_vs_val": compute_batch_drift(cols(val), feat_ref),
        "train_vs_test": compute_batch_drift(cols(test), feat_ref),
        "score_drift_val_vs_test": {
            "feature": SCORE_FEATURE,
            "psi": round(score_psi, 6),
            "status": classify_psi(score_psi),
        },
        "rows": {"train": train.height, "val": val.height, "test": test.height},
        "runtime_seconds": round(time.perf_counter() - t0, 3),
    }
    path = cfg.REPORTS_DIR / f"drift_baseline_{dataset}.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    logger.info("Wrote drift baseline", extra={"path": str(path)})
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="PSI drift baseline.")
    p.add_argument("--dataset", choices=["sparkov", "paysim", "ulb"], default=None)
    p.add_argument("--sample", action="store_true")
    args = p.parse_args(argv)
    s = get_settings()
    out = run_drift_baseline(args.dataset or s.PRIMARY_DATASET, sample=args.sample, settings=s)
    for k in ("train_vs_val", "train_vs_test"):
        print(f"{k}: {out[k]['summary']} | max PSI {out[k]['max_psi']}")
    print(f"score drift: {out['score_drift_val_vs_test']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
