"""Day 05 Part B: real-time TreeSHAP explanations for the LightGBM hybrid booster."""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import shap
from numpy.typing import NDArray

from src.config import DatasetName, Settings, get_logger, get_settings

logger = get_logger(__name__)

FEATURE_LABELS: dict[str, str] = {
    "amount": "Transaction Amount",
    "log_amount": "Log Transaction Amount",
    "amount_cents_is_round": "Round-Dollar Amount Flag",
    "amt_to_24h_mean_ratio": "Amount vs. 24h User Average",
    "amt_to_7d_mean_ratio": "Amount vs. 7d User Average",
    "implied_travel_speed_kmh": "Implied Travel Speed (km/h)",
    "home_to_merch_km": "Home-to-Merchant Distance (km)",
    "prev_merch_to_curr_merch_km": "Distance from Previous Merchant (km)",
    "ae_anomaly_score": "Autoencoder Behavioural Anomaly Score",
    "ae_anomaly_zscore": "Autoencoder Anomaly Z-Score",
    "merchant_fraud_rate": "Merchant Historical Fraud Rate",
    "category_fraud_rate": "Category Historical Fraud Rate",
    "merchant_txn_count_24h": "Merchant Txn Volume (24h)",
    "seconds_since_last_txn": "Seconds Since Last Transaction",
    "is_first_txn": "First Transaction for Card",
    "prev_amount": "Previous Transaction Amount",
    "amt_diff_from_prev": "Amount Change vs. Previous Txn",
    "is_new_merchant_for_user": "New Merchant for Cardholder",
    "cardholder_age": "Cardholder Age",
    "txn_hour": "Transaction Hour",
    "is_night_txn": "Night-Time Transaction (00-06h)",
    "is_weekend": "Weekend Transaction",
    "city_pop": "City Population",
    "category": "Merchant Category",
    "gender": "Cardholder Gender",
    "state": "Cardholder State",
}


def label_for(name: str) -> str:
    """Analyst-friendly label with a title-case fallback."""
    if name in FEATURE_LABELS:
        return FEATURE_LABELS[name]
    return " ".join(p.upper() if p[:1].isdigit() else p.capitalize() for p in name.split("_"))


def normalise_shap_values(values: Any, n_features: int | None = None) -> NDArray[np.float64]:
    """Return class-1 SHAP values as `(n_samples, n_features)` for any SHAP return shape."""
    if isinstance(values, list):
        if len(values) != 2:
            raise ValueError(f"Unexpected SHAP list length {len(values)}")
        arr = np.asarray(values[1], dtype=np.float64)
    else:
        arr = np.asarray(values, dtype=np.float64)
        if arr.ndim == 3:
            arr = arr[:, :, 1]
        elif arr.ndim == 1:
            arr = arr.reshape(1, -1)
    if arr.ndim != 2:
        raise ValueError(f"Unexpected SHAP array shape {arr.shape}")
    if n_features is not None and arr.shape[1] != n_features:
        raise ValueError(f"SHAP feature dimension {arr.shape[1]} != {n_features}")
    return arr


def scalar_base_value(expected_value: Any) -> float:
    """Extract the class-1 (or single-output) base value as a float."""
    arr = np.asarray(expected_value, dtype=np.float64).ravel()
    if arr.size == 1:
        return float(arr[0])
    if arr.size == 2:
        return float(arr[1])
    raise ValueError(f"Unexpected expected_value with {arr.size} elements")


def _json_value(v: Any) -> Any:
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, float, np.integer, np.floating)):
        f = float(v)
        return f if np.isfinite(f) else None
    return None if v is None else str(v)


class FraudShapExplainer:
    """Exact TreeSHAP explainer (path-dependent, raw margin) for a LightGBM model."""

    explained_model = "lightgbm_hybrid"

    def __init__(self, explainer: shap.TreeExplainer, feature_names: list[str]) -> None:
        self.explainer = explainer
        self.feature_names = list(feature_names)
        self.labels = [label_for(f) for f in self.feature_names]
        self.base_value = scalar_base_value(explainer.expected_value)

    @classmethod
    def from_lgbm(cls, lgbm_model: Any, feature_names: list[str]) -> FraudShapExplainer:
        model = getattr(lgbm_model, "booster_", lgbm_model)
        explainer = shap.TreeExplainer(
            model, feature_perturbation="tree_path_dependent", model_output="raw"
        )
        return cls(explainer, feature_names)

    def shap_matrix(self, X: NDArray[Any], check_additivity: bool = False) -> NDArray[np.float64]:
        x = np.ascontiguousarray(np.asarray(X, dtype=np.float32).reshape(-1, len(self.feature_names)))
        with warnings.catch_warnings():
            # SHAP>=0.45 warns that binary LightGBM returns a list; normalise_shap_values handles it.
            warnings.filterwarnings("ignore", message="LightGBM binary classifier", category=UserWarning)
            vals = self.explainer.shap_values(x, check_additivity=check_additivity)
        return normalise_shap_values(vals, len(self.feature_names))

    def verify_additivity(self, X: NDArray[Any], lgbm_model: Any, atol: float = 1e-4) -> dict[str, Any]:
        model = getattr(lgbm_model, "booster_", lgbm_model)
        x = np.asarray(X, dtype=np.float32).reshape(-1, len(self.feature_names))
        sv = self.shap_matrix(x)
        recon = self.base_value + sv.sum(axis=1)
        margin = np.asarray(model.predict(x, raw_score=True), dtype=np.float64).ravel()
        max_err = float(np.max(np.abs(recon - margin))) if x.shape[0] else 0.0
        return {"passed": bool(max_err <= atol), "max_abs_error": max_err, "rows": int(x.shape[0])}

    def explain_single(
        self, X_row: NDArray[Any], feature_dict: dict[str, Any] | None = None, top_k: int = 5
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        x = np.asarray(X_row, dtype=np.float32).reshape(1, -1)
        sv = self.shap_matrix(x)[0]
        fd = feature_dict or {}

        def item(i: int, direction: str) -> dict[str, Any]:
            name = self.feature_names[i]
            raw = fd.get(name, x[0, i])
            return {
                "feature": name,
                "label": self.labels[i],
                "feature_value": _json_value(raw),
                "shap_value": float(sv[i]),
                "direction": direction,
            }

        order = np.argsort(-sv, kind="stable")
        drivers = [item(int(i), "INCREASES_RISK") for i in order if sv[i] > 0][:top_k]
        mitig = [item(int(i), "REDUCES_RISK") for i in order[::-1] if sv[i] < 0][:top_k]
        return {
            "explained_model": self.explained_model,
            "base_value": self.base_value,
            "prediction_margin": float(self.base_value + sv.sum()),
            "top_risk_drivers": drivers,
            "top_mitigating_factors": mitig,
            "explain_latency_ms": round((time.perf_counter() - t0) * 1000.0, 4),
        }


def encode_frame(df: pl.DataFrame, bundle: dict[str, Any]) -> NDArray[np.float32]:
    """Encode a hybrid-feature frame to the booster matrix using the frozen ensemble contract."""
    names: list[str] = list(bundle["feature_names"])
    cats = set(bundle["categorical_features"])
    vocab: dict[str, dict[str, int]] = bundle["categorical_vocab"]
    unk = int(bundle.get("unknown_category_code", 0))
    cols: list[NDArray[np.float32]] = []
    for c in names:
        if c in cats:
            mapping = {str(k): int(v) for k, v in vocab.get(c, {}).items()}
            vals = df[c].cast(pl.Utf8).fill_null("").to_list()
            cols.append(np.array([mapping.get(str(v).strip(), unk) for v in vals], dtype=np.float32))
        else:
            cols.append(df[c].cast(pl.Float32).fill_null(0.0).fill_nan(0.0).to_numpy())
    return np.column_stack(cols).astype(np.float32)


def export_global_importance(
    dataset: DatasetName = "sparkov",
    *,
    sample: bool = False,
    max_rows: int = 5_000,
    settings: Settings | None = None,
) -> dict[str, Any]:
    import joblib
    import lightgbm as lgb

    t0 = time.perf_counter()
    cfg = settings or get_settings()
    model_dir = cfg.model_dataset_dir(dataset)
    bundle = joblib.load(model_dir / "ensemble_config.joblib")
    booster = lgb.Booster(model_file=str(model_dir / "lgbm_hybrid.txt"))
    names = list(bundle["feature_names"])

    df = pl.read_parquet(cfg.features_dataset_dir(dataset) / "val_hybrid.parquet", columns=[*names, "target"])
    if sample:
        max_rows = min(max_rows, 1_000)
    rng = np.random.default_rng(42)
    y = df["target"].to_numpy()
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    n_pos = min(len(pos), max_rows // 2)
    n_neg = min(len(neg), max_rows - n_pos)
    idx = np.sort(np.concatenate([rng.choice(pos, n_pos, replace=False), rng.choice(neg, n_neg, replace=False)]))
    sub = df[idx]
    X = encode_frame(sub, bundle)

    expl = FraudShapExplainer.from_lgbm(booster, names)
    sv = expl.shap_matrix(X)
    add = expl.verify_additivity(X[:200], booster)
    mean_abs = np.abs(sv).mean(axis=0)
    order = np.argsort(-mean_abs)
    out = {
        "dataset": dataset,
        "explained_model": expl.explained_model,
        "split": "val",
        "rows": int(X.shape[0]),
        "fraud_rows": int(n_pos),
        "legit_rows": int(n_neg),
        "base_value": expl.base_value,
        "additivity_check": add,
        "features": [
            {"rank": r + 1, "feature": names[i], "label": label_for(names[i]), "mean_abs_shap": float(mean_abs[i])}
            for r, i in enumerate(order)
        ],
        "runtime_seconds": round(time.perf_counter() - t0, 3),
    }
    (model_dir / "global_shap_importance.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    logger.info("Wrote global SHAP importance", extra={"rows": out["rows"], "additivity": add["passed"]})
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Export global mean |SHAP| importance.")
    p.add_argument("--dataset", choices=["sparkov", "paysim", "ulb"], default=None)
    p.add_argument("--sample", action="store_true")
    args = p.parse_args(argv)
    settings = get_settings()
    out = export_global_importance(args.dataset or settings.PRIMARY_DATASET, sample=args.sample, settings=settings)
    print(f"\nRows: {out['rows']} (fraud {out['fraud_rows']}) | additivity: {out['additivity_check']}")
    for f in out["features"][:15]:
        print(f"{f['rank']:>3}. {f['label']:<45} {f['mean_abs_shap']:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
