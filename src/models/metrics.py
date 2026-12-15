"""Shared fraud evaluation metrics, validation threshold selection, and benchmark logging."""

from __future__ import annotations

import json
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)


def _validate_binary_inputs(
    y_true: ArrayLike,
    y_prob: ArrayLike,
) -> tuple[NDArray[np.int8], NDArray[np.float64]]:
    """Validate and coerce ground-truth labels and predicted probabilities."""
    yt = np.asarray(y_true, dtype=np.int8).ravel()
    yp = np.asarray(y_prob, dtype=np.float64).ravel()

    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch: y_true={yt.shape} vs y_prob={yp.shape}")
    if yt.size == 0:
        raise ValueError("Evaluation inputs cannot be empty.")
    if not np.all(np.isin(yt, (0, 1))):
        raise ValueError("y_true must contain only binary values {0, 1}.")
    if not np.all(np.isfinite(yp)):
        raise ValueError("y_prob contains non-finite values (NaN or Inf).")
    return yt, yp


def compute_pr_auc(y_true: ArrayLike, y_prob: ArrayLike) -> float:
    """Compute Area Under Precision-Recall Curve (Average Precision)."""
    yt, yp = _validate_binary_inputs(y_true, y_prob)
    if np.sum(yt) == 0:
        return 0.0
    return float(average_precision_score(yt, yp))


def compute_roc_auc(y_true: ArrayLike, y_prob: ArrayLike) -> float:
    """Compute Area Under ROC Curve (returns 0.5 safely if only one class present)."""
    yt, yp = _validate_binary_inputs(y_true, y_prob)
    if np.unique(yt).size < 2:
        return 0.5
    return float(roc_auc_score(yt, yp))


def precision_at_k(y_true: ArrayLike, y_prob: ArrayLike, k: int) -> float:
    """Compute precision among the top-`k` highest-risk transactions."""
    if k <= 0:
        raise ValueError(f"k must be positive; got {k}")
    yt, yp = _validate_binary_inputs(y_true, y_prob)
    top_n = min(int(k), yt.size)
    order = np.argsort(-yp, kind="mergesort")[:top_n]
    return float(np.mean(yt[order]))


def compute_precision_at_ks(
    y_true: ArrayLike,
    y_prob: ArrayLike,
    ks: Iterable[int] = (50, 100, 500),
) -> dict[str, float]:
    """Compute `precision_at_{k}` for each requested investigation queue size."""
    yt, yp = _validate_binary_inputs(y_true, y_prob)
    order_full = np.argsort(-yp, kind="mergesort")
    results: dict[str, float] = {}
    for k in ks:
        if k <= 0:
            raise ValueError(f"k must be positive; got {k}")
        top_n = min(int(k), yt.size)
        results[f"precision_at_{int(k)}"] = float(np.mean(yt[order_full[:top_n]]))
    return results


def recall_at_fpr_target(
    y_true: ArrayLike,
    y_prob: ArrayLike,
    max_fpr: float = 0.01,
) -> float:
    """Compute maximum fraud recall achievable while keeping FPR <= `max_fpr`."""
    if not (0.0 <= max_fpr <= 1.0):
        raise ValueError(f"max_fpr must be in [0, 1]; got {max_fpr}")
    yt, yp = _validate_binary_inputs(y_true, y_prob)
    if np.unique(yt).size < 2:
        return 0.0
    fpr, tpr, _ = roc_curve(yt, yp)
    eligible = tpr[fpr <= max_fpr]
    return float(np.max(eligible)) if eligible.size > 0 else 0.0


def find_optimal_f1_threshold(y_val: ArrayLike, y_prob_val: ArrayLike) -> float:
    """Select the decision threshold maximizing F1 strictly on validation predictions."""
    yv, ypv = _validate_binary_inputs(y_val, y_prob_val)
    if np.sum(yv) == 0:
        return 0.5

    precision, recall, thresholds = precision_recall_curve(yv, ypv)
    if thresholds.size == 0:
        return 0.5

    p = precision[:-1]
    r = recall[:-1]
    denom = p + r
    f1_scores = np.divide(2.0 * p * r, denom, out=np.zeros_like(denom), where=denom > 0.0)
    best_idx = int(np.argmax(f1_scores))
    best_thresh = float(thresholds[best_idx])
    return float(min(1.0, max(0.0, best_thresh)))


def compute_threshold_metrics(
    y_true: ArrayLike,
    y_prob: ArrayLike,
    threshold: float,
) -> dict[str, Any]:
    """Compute confusion matrix counts, precision, recall, F1, and alert rate at `threshold`."""
    yt, yp = _validate_binary_inputs(y_true, y_prob)
    y_pred = (yp >= float(threshold)).astype(np.int8)

    tn, fp, fn, tp = (int(v) for v in confusion_matrix(yt, y_pred, labels=[0, 1]).ravel())
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = (
        float((2.0 * precision * recall) / (precision + recall))
        if (precision + recall) > 0.0
        else 0.0
    )
    alert_rate = float((tp + fp) / yt.size)

    return {
        "threshold": float(threshold),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "true_positives": tp,
        "false_positives": fp,
        "true_negatives": tn,
        "false_negatives": fn,
        "FP": fp,
        "FN": fn,
        "alert_rate": alert_rate,
    }


def evaluate_predictions(
    y_true: ArrayLike,
    y_prob: ArrayLike,
    threshold: float,
    *,
    ks: tuple[int, ...] = (50, 100, 500),
    max_fpr: float = 0.01,
) -> dict[str, Any]:
    """Compute all threshold-independent ranking metrics and thresholded metrics."""
    yt, yp = _validate_binary_inputs(y_true, y_prob)
    positives = int(np.sum(yt))
    support = int(yt.size)

    ranking: dict[str, Any] = {
        "pr_auc": compute_pr_auc(yt, yp),
        "roc_auc": compute_roc_auc(yt, yp),
        "brier_score": float(brier_score_loss(yt, np.clip(yp, 0.0, 1.0))),
        **compute_precision_at_ks(yt, yp, ks=ks),
        "recall_at_fpr_1pct": recall_at_fpr_target(yt, yp, max_fpr=max_fpr),
    }
    thresholded = compute_threshold_metrics(yt, yp, threshold=threshold)

    return {
        **ranking,
        **thresholded,
        "support": support,
        "positives": positives,
        "prevalence": float(positives / support),
    }


def log_model_benchmark(
    model_name: str,
    dataset: str,
    val_metrics: dict[str, Any],
    test_metrics: dict[str, Any],
    metadata: dict[str, Any],
    report_path: Path,
) -> Path:
    """Safely merge or update a model's benchmark entry in `reports/model_benchmark_{dataset}.json`."""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    now_utc = datetime.now(tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")

    if report_path.exists():
        existing_raw = report_path.read_text(encoding="utf-8").strip()
        payload: dict[str, Any] = json.loads(existing_raw) if existing_raw else {}
    else:
        payload = {}

    if not isinstance(payload, dict):
        payload = {}

    payload.setdefault("dataset", dataset)
    payload["updated_at_utc"] = now_utc

    models = payload.get("models")
    if not isinstance(models, dict):
        models = {}

    models[model_name] = {
        "model_name": model_name,
        "logged_at_utc": now_utc,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "metadata": metadata,
    }
    payload["models"] = models

    tmp_path = report_path.with_suffix(f"{report_path.suffix}.tmp")
    tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp_path.replace(report_path)
    return report_path
