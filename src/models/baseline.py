"""Honest class-weighted Logistic Regression baseline for FraudShield AI (Day 03 Part A).

Loads numeric features from `data/features/{dataset}/{train,val,test}_features.parquet`
as `float32` matrices, fits `SimpleImputer(median) -> StandardScaler -> LogisticRegression`
strictly on `train`, tunes the F1 decision threshold strictly on `val`, evaluates untouched
on `test`, saves `baseline_logreg.joblib`, and logs metrics to `reports/model_benchmark_{dataset}.json`.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import polars as pl
from numpy.typing import NDArray
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import DatasetName, Settings, get_logger, get_settings
from src.models.metrics import (
    evaluate_predictions,
    find_optimal_f1_threshold,
    log_model_benchmark,
)

logger = get_logger(__name__)

BASELINE_MODEL_NAME = "logistic_regression_baseline"


@dataclass(slots=True)
class BaselineRunResult:
    """Artifacts and metrics returned by `train_baseline_logreg`."""

    dataset: DatasetName
    model_name: str
    model_path: Path
    benchmark_path: Path
    threshold: float
    val_metrics: dict[str, Any]
    test_metrics: dict[str, Any]
    train_seconds: float
    single_row_inference_ms: float


def _load_split_float32(
    parquet_path: Path,
    feature_cols: list[str],
    *,
    sample_limit: int | None = None,
    take_tail: bool = False,
) -> tuple[NDArray[np.float32], NDArray[np.int8]]:
    """Scan only `feature_cols + ['target']` lazily and materialize as compact float32/int8."""
    lf = pl.scan_parquet(parquet_path).select([*feature_cols, "target"])
    if sample_limit is not None:
        lf = lf.tail(sample_limit) if take_tail else lf.head(sample_limit)

    df = lf.collect(engine="streaming")
    x = df.select(feature_cols).to_numpy().astype(np.float32, copy=False)
    y = df["target"].to_numpy().astype(np.int8, copy=False)
    return x, y


def _benchmark_single_row_inference_ms(
    pipeline: Pipeline,
    x_sample: NDArray[np.float32],
    *,
    n_calls: int = 300,
) -> float:
    """Measure average single-row `predict_proba` latency in milliseconds."""
    n_rows = x_sample.shape[0]
    calls = min(n_calls, max(50, n_rows))
    rows = [x_sample[i % n_rows : (i % n_rows) + 1] for i in range(calls)]

    # Warm-up
    _ = pipeline.predict_proba(rows[0])

    t0 = time.perf_counter()
    for row in rows:
        _ = pipeline.predict_proba(row)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return round(elapsed_ms / calls, 4)


def _format_metrics_table(
    dataset: str,
    model_name: str,
    val_metrics: dict[str, Any],
    test_metrics: dict[str, Any],
    train_seconds: float,
    single_row_ms: float,
) -> str:
    """Format a readable validation vs. test comparison table for stdout."""
    rows: list[tuple[str, str, str]] = [
        ("PR-AUC (AP)", f"{val_metrics['pr_auc']:.5f}", f"{test_metrics['pr_auc']:.5f}"),
        ("ROC-AUC", f"{val_metrics['roc_auc']:.5f}", f"{test_metrics['roc_auc']:.5f}"),
        ("Precision@50", f"{val_metrics['precision_at_50']:.4f}", f"{test_metrics['precision_at_50']:.4f}"),
        ("Precision@100", f"{val_metrics['precision_at_100']:.4f}", f"{test_metrics['precision_at_100']:.4f}"),
        ("Precision@500", f"{val_metrics['precision_at_500']:.4f}", f"{test_metrics['precision_at_500']:.4f}"),
        ("Recall @ 1% FPR", f"{val_metrics['recall_at_fpr_1pct']:.5f}", f"{test_metrics['recall_at_fpr_1pct']:.5f}"),
        ("Threshold (val-tuned)", f"{val_metrics['threshold']:.6f}", f"{test_metrics['threshold']:.6f}"),
        ("Precision", f"{val_metrics['precision']:.5f}", f"{test_metrics['precision']:.5f}"),
        ("Recall", f"{val_metrics['recall']:.5f}", f"{test_metrics['recall']:.5f}"),
        ("F1 Score", f"{val_metrics['f1']:.5f}", f"{test_metrics['f1']:.5f}"),
        ("Alert Rate", f"{val_metrics['alert_rate'] * 100:.3f}%", f"{test_metrics['alert_rate'] * 100:.3f}%"),
        ("TP / FP", f"{val_metrics['true_positives']:,} / {val_metrics['false_positives']:,}", f"{test_metrics['true_positives']:,} / {test_metrics['false_positives']:,}"),
        ("TN / FN", f"{val_metrics['true_negatives']:,} / {val_metrics['false_negatives']:,}", f"{test_metrics['true_negatives']:,} / {test_metrics['false_negatives']:,}"),
    ]

    border = "=" * 72
    lines = [
        "",
        border,
        f"FraudShield AI — {model_name} ({dataset})",
        f"Train time: {train_seconds:.2f}s | Single-row inference: {single_row_ms:.4f} ms",
        border,
        f"{'Metric':<26} | {'Validation':>18} | {'Test (Untouched)':>18}",
        "-" * 72,
    ]
    for name, val_s, test_s in rows:
        lines.append(f"{name:<26} | {val_s:>18} | {test_s:>18}")
    lines.append(border)
    return "\n".join(lines)


def train_baseline_logreg(
    dataset: DatasetName = "sparkov",
    *,
    sample: bool = False,
    sample_train_rows: int = 50_000,
    sample_eval_rows: int = 10_000,
    settings: Settings | None = None,
) -> BaselineRunResult:
    """Train, validate, evaluate, serialize, and log the Logistic Regression baseline."""
    cfg = settings or get_settings()
    cfg.ensure_directories(dataset)

    schema_path = cfg.FEATURE_ARTIFACTS_DIR / f"{dataset}_feature_schema.json"
    if not schema_path.exists():
        raise FileNotFoundError(
            f"Feature schema not found: {schema_path}. "
            f"Run `python -m src.features.offline_builder --dataset {dataset}` first."
        )

    schema_doc = json.loads(schema_path.read_text(encoding="utf-8"))
    numeric_features: list[str] = list(schema_doc["numeric_features"])
    if not numeric_features:
        raise ValueError(f"No numeric_features found in {schema_path}")

    feat_dir = cfg.features_dataset_dir(dataset)
    train_path = feat_dir / "train_features.parquet"
    val_path = feat_dir / "val_features.parquet"
    test_path = feat_dir / "test_features.parquet"

    for p in (train_path, val_path, test_path):
        if not p.exists():
            raise FileNotFoundError(f"Missing feature Parquet file: {p}")

    logger.info(
        "Loading Day 02 feature splits as float32 for baseline training",
        extra={
            "dataset": dataset,
            "sample": sample,
            "num_features": len(numeric_features),
        },
    )

    x_train, y_train = _load_split_float32(
        train_path,
        numeric_features,
        sample_limit=sample_train_rows if sample else None,
        take_tail=True,
    )
    x_val, y_val = _load_split_float32(
        val_path,
        numeric_features,
        sample_limit=sample_eval_rows if sample else None,
        take_tail=False,
    )
    x_test, y_test = _load_split_float32(
        test_path,
        numeric_features,
        sample_limit=sample_eval_rows if sample else None,
        take_tail=False,
    )

    pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    class_weight="balanced",
                    solver="lbfgs",
                    max_iter=300,
                    random_state=42,
                ),
            ),
        ]
    )

    t0 = time.perf_counter()
    pipeline.fit(x_train, y_train)
    train_seconds = round(time.perf_counter() - t0, 3)

    # Validation-only threshold selection (zero test-set leakage)
    y_prob_val = pipeline.predict_proba(x_val)[:, 1]
    optimal_threshold = find_optimal_f1_threshold(y_val, y_prob_val)

    val_metrics = evaluate_predictions(y_val, y_prob_val, threshold=optimal_threshold)

    # Untouched test-set evaluation
    y_prob_test = pipeline.predict_proba(x_test)[:, 1]
    test_metrics = evaluate_predictions(y_test, y_prob_test, threshold=optimal_threshold)

    single_row_ms = _benchmark_single_row_inference_ms(pipeline, x_test)

    model_dir = cfg.model_dataset_dir(dataset)
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "baseline_logreg.joblib"
    joblib.dump(
        {
            "pipeline": pipeline,
            "dataset": dataset,
            "feature_names": numeric_features,
            "threshold": optimal_threshold,
            "model_name": BASELINE_MODEL_NAME,
        },
        model_path,
    )

    benchmark_path = cfg.REPORTS_DIR / f"model_benchmark_{dataset}.json"
    metadata: dict[str, Any] = {
        "is_sample": sample,
        "feature_count": len(numeric_features),
        "feature_names": numeric_features,
        "train_rows": int(x_train.shape[0]),
        "train_positives": int(np.sum(y_train)),
        "val_rows": int(x_val.shape[0]),
        "test_rows": int(x_test.shape[0]),
        "train_seconds": train_seconds,
        "single_row_inference_ms": single_row_ms,
        "model_artifact": str(model_path),
        "hyperparameters": {
            "imputer": "SimpleImputer(strategy='median')",
            "scaler": "StandardScaler()",
            "classifier": "LogisticRegression(class_weight='balanced', solver='lbfgs', max_iter=300, random_state=42)",
        },
    }
    log_model_benchmark(
        model_name=BASELINE_MODEL_NAME,
        dataset=dataset,
        val_metrics=val_metrics,
        test_metrics=test_metrics,
        metadata=metadata,
        report_path=benchmark_path,
    )

    logger.info(
        "Completed Logistic Regression baseline training & evaluation",
        extra={
            "dataset": dataset,
            "model_name": BASELINE_MODEL_NAME,
            "train_seconds": train_seconds,
            "val_pr_auc": round(val_metrics["pr_auc"], 5),
            "test_pr_auc": round(test_metrics["pr_auc"], 5),
            "test_f1": round(test_metrics["f1"], 5),
            "threshold": round(optimal_threshold, 6),
            "model_path": str(model_path),
            "benchmark_path": str(benchmark_path),
        },
    )

    print(
        _format_metrics_table(
            dataset=dataset,
            model_name=BASELINE_MODEL_NAME,
            val_metrics=val_metrics,
            test_metrics=test_metrics,
            train_seconds=train_seconds,
            single_row_ms=single_row_ms,
        )
    )

    return BaselineRunResult(
        dataset=dataset,
        model_name=BASELINE_MODEL_NAME,
        model_path=model_path,
        benchmark_path=benchmark_path,
        threshold=optimal_threshold,
        val_metrics=val_metrics,
        test_metrics=test_metrics,
        train_seconds=train_seconds,
        single_row_inference_ms=single_row_ms,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for `python -m src.models.baseline`."""
    parser = argparse.ArgumentParser(
        prog="python -m src.models.baseline",
        description="FraudShield AI Day 03 Logistic Regression baseline trainer & evaluator.",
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
        help="Run on a fast chronological subsample (50k train / 10k val / 10k test).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for `python -m src.models.baseline`."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    settings = get_settings()
    dataset: DatasetName = args.dataset or settings.PRIMARY_DATASET
    train_baseline_logreg(dataset=dataset, sample=bool(args.sample), settings=settings)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
