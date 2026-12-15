"""Gradient Boosted Decision Tree models (LightGBM, XGBoost, CatBoost) + SMOTE ablation.

Implements Day 04 (Part A) of FraudShield AI:
- Loads `{dataset}_hybrid_schema.json` and `*_hybrid.parquet` splits as compact `np.float32`
  arrays (targets as `np.int8`) with categorical vocabularies built strictly from `train`.
- Computes class imbalance `pos_weight = num_neg / max(num_pos, 1)` strictly from `train`.
- Trains LightGBM (`lightgbm_hybrid`), XGBoost (`xgboost_hybrid`), and CatBoost (`catboost_hybrid`)
  from scratch using validation PR-AUC early stopping (50 rounds) without touching `test`.
- Optionally runs Chawla et al. (2002) `SMOTE(sampling_strategy=0.1)` ablation strictly on
  a stratified <=200k `train` subsample (`--run-smote-ablation`).
- Tunes F1 threshold strictly on `val`, evaluates untouched `test`, logs metrics into
  `reports/model_benchmark_{dataset}.json`, and persists validation/test probabilities into
  `artifacts/models/{dataset}/oof_val_test_preds.parquet`.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import catboost as cb
import lightgbm as lgb
import numpy as np
import polars as pl
import xgboost as xgb
from imblearn.over_sampling import SMOTE
from numpy.typing import NDArray
from sklearn.model_selection import train_test_split

from src.config import DatasetName, Settings, get_logger, get_settings
from src.models.metrics import (
    evaluate_predictions,
    find_optimal_f1_threshold,
    log_model_benchmark,
)

logger = get_logger(__name__)

PosWeightMode = Literal["full", "sqrt"]


@dataclass(slots=True)
class SingleBoosterSummary:
    """Trained model artifact path, timing, threshold, and val/test evaluation metrics."""

    model_name: str
    artifact_path: Path
    threshold: float
    best_iteration: int
    train_seconds: float
    single_row_inference_ms: float
    val_metrics: dict[str, Any]
    test_metrics: dict[str, Any]


@dataclass(slots=True)
class BoosterSuiteResult:
    """Full Day 04 (Part A) output bundle."""

    dataset: DatasetName
    contract_path: Path
    oof_preds_path: Path
    benchmark_path: Path
    pos_weight: float
    pos_weight_used: float
    models: dict[str, SingleBoosterSummary]


def _build_train_categorical_vocab(
    train_path: Path,
    categorical_cols: list[str],
) -> dict[str, dict[str, int]]:
    """Build deterministic category -> int mapping (`1..K`, `0` reserved for unknown) from `train`."""
    vocab: dict[str, dict[str, int]] = {}
    if not categorical_cols:
        return vocab

    lf = pl.scan_parquet(train_path)
    for col in categorical_cols:
        unique_vals = (
            lf.select(pl.col(col).cast(pl.String).drop_nulls().unique().sort())
            .collect(engine="streaming")[col]
            .to_list()
        )
        vocab[col] = {
            str(val): idx for idx, val in enumerate(unique_vals, start=1) if str(val) != ""
        }
    return vocab


def _load_hybrid_matrix_float32(
    parquet_path: Path,
    numeric_cols: list[str],
    categorical_cols: list[str],
    cat_vocab: dict[str, dict[str, int]],
    *,
    sample_limit: int | None = None,
    take_tail: bool = False,
) -> tuple[
    NDArray[np.float32],
    NDArray[np.int8],
    NDArray[np.int64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """Load hybrid features as compact float32 matrix plus unix_time and AE score columns."""
    select_exprs: list[pl.Expr] = [
        *[pl.col(c).cast(pl.Float32).alias(c) for c in numeric_cols],
        *[
            pl.col(c)
            .cast(pl.String)
            .replace_strict(cat_vocab[c], default=0, return_dtype=pl.Float32)
            .alias(c)
            for c in categorical_cols
        ],
        pl.col("unix_time").cast(pl.Int64),
        pl.col("target").cast(pl.Int8),
    ]

    lf = pl.scan_parquet(parquet_path).select(select_exprs)
    if sample_limit is not None:
        lf = lf.tail(sample_limit) if take_tail else lf.head(sample_limit)

    df = lf.collect(engine="streaming")
    all_cols = [*numeric_cols, *categorical_cols]
    x = df.select(all_cols).to_numpy().astype(np.float32, copy=False)
    y = df["target"].to_numpy().astype(np.int8, copy=False)
    unix_ts = df["unix_time"].to_numpy().astype(np.int64, copy=False)
    ae_score = (
        df["ae_anomaly_score"].to_numpy().astype(np.float64, copy=False)
        if "ae_anomaly_score" in df.columns
        else np.zeros(df.height, dtype=np.float64)
    )
    ae_zscore = (
        df["ae_anomaly_zscore"].to_numpy().astype(np.float64, copy=False)
        if "ae_anomaly_zscore" in df.columns
        else np.zeros(df.height, dtype=np.float64)
    )
    return x, y, unix_ts, ae_score, ae_zscore


def _benchmark_single_row_ms(
    predict_one_fn: Any,
    x_sample: NDArray[np.float32],
    *,
    n_calls: int = 300,
) -> float:
    """Measure mean single-row inference latency in milliseconds."""
    n_rows = x_sample.shape[0]
    calls = min(n_calls, max(50, n_rows))
    rows = [np.ascontiguousarray(x_sample[i % n_rows : (i % n_rows) + 1]) for i in range(calls)]

    # Warm-up call
    _ = predict_one_fn(rows[0])

    t0 = time.perf_counter()
    for row in rows:
        _ = predict_one_fn(row)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return round(elapsed_ms / calls, 4)


def _evaluate_and_log_booster(
    *,
    model_name: str,
    dataset: DatasetName,
    y_val: NDArray[np.int8],
    y_prob_val: NDArray[np.float64],
    y_test: NDArray[np.int8],
    y_prob_test: NDArray[np.float64],
    train_seconds: float,
    single_row_ms: float,
    best_iteration: int,
    artifact_path: Path,
    benchmark_path: Path,
    extra_metadata: dict[str, Any],
) -> SingleBoosterSummary:
    """Tune threshold strictly on `val`, evaluate untouched `test`, and merge benchmark JSON."""
    threshold = find_optimal_f1_threshold(y_val, y_prob_val)
    val_metrics = evaluate_predictions(y_val, y_prob_val, threshold=threshold)
    test_metrics = evaluate_predictions(y_test, y_prob_test, threshold=threshold)

    val_metrics["train_seconds"] = train_seconds
    val_metrics["single_row_inference_ms"] = single_row_ms
    test_metrics["train_seconds"] = train_seconds
    test_metrics["single_row_inference_ms"] = single_row_ms

    metadata: dict[str, Any] = {
        "train_seconds": train_seconds,
        "single_row_inference_ms": single_row_ms,
        "best_iteration": int(best_iteration),
        "artifact_path": str(artifact_path),
        **extra_metadata,
    }
    log_model_benchmark(
        model_name=model_name,
        dataset=dataset,
        val_metrics=val_metrics,
        test_metrics=test_metrics,
        metadata=metadata,
        report_path=benchmark_path,
    )

    logger.info(
        "Evaluated and logged GBDT model",
        extra={
            "dataset": dataset,
            "model_name": model_name,
            "train_seconds": train_seconds,
            "single_row_ms": single_row_ms,
            "best_iteration": int(best_iteration),
            "val_pr_auc": round(val_metrics["pr_auc"], 5),
            "test_pr_auc": round(test_metrics["pr_auc"], 5),
            "test_roc_auc": round(test_metrics["roc_auc"], 5),
            "test_f1": round(test_metrics["f1"], 5),
            "test_fp": test_metrics["FP"],
            "test_fn": test_metrics["FN"],
        },
    )

    return SingleBoosterSummary(
        model_name=model_name,
        artifact_path=artifact_path,
        threshold=threshold,
        best_iteration=int(best_iteration),
        train_seconds=train_seconds,
        single_row_inference_ms=single_row_ms,
        val_metrics=val_metrics,
        test_metrics=test_metrics,
    )


def _train_lightgbm(
    x_train: NDArray[np.float32],
    y_train: NDArray[np.int8],
    x_val: NDArray[np.float32],
    y_val: NDArray[np.int8],
    x_test: NDArray[np.float32],
    *,
    scale_pos_weight: float,
    out_path: Path,
    n_estimators: int = 1500,
    early_stopping_rounds: int = 50,
    random_state: int = 42,
    latency_calls: int = 300,
) -> tuple[NDArray[np.float64], NDArray[np.float64], int, float, float]:
    """Train LightGBM with validation PR-AUC early stopping and save native .txt booster."""
    model = lgb.LGBMClassifier(
        objective="binary",
        metric="average_precision",
        learning_rate=0.05,
        num_leaves=63,
        min_child_samples=50,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        n_estimators=n_estimators,
        random_state=random_state,
        n_jobs=-1,
        verbose=-1,
    )

    t0 = time.perf_counter()
    model.fit(
        x_train,
        y_train,
        eval_X=x_val,
        eval_y=y_val,
        eval_metric="average_precision",
        callbacks=[
            lgb.early_stopping(stopping_rounds=early_stopping_rounds, verbose=False),
            lgb.log_evaluation(period=100),
        ],
    )
    train_seconds = round(time.perf_counter() - t0, 3)

    best_iter = int(model.best_iteration_ or n_estimators)
    booster = model.booster_
    out_path.parent.mkdir(parents=True, exist_ok=True)
    booster.save_model(str(out_path))

    y_prob_val = np.asarray(
        booster.predict(x_val, num_iteration=best_iter), dtype=np.float64
    )
    y_prob_test = np.asarray(
        booster.predict(x_test, num_iteration=best_iter), dtype=np.float64
    )
    single_ms = _benchmark_single_row_ms(
        lambda row: float(booster.predict(row, num_iteration=best_iter)[0]),
        x_test,
        n_calls=latency_calls,
    )
    return y_prob_val, y_prob_test, best_iter, train_seconds, single_ms


def _train_xgboost(
    x_train: NDArray[np.float32],
    y_train: NDArray[np.int8],
    x_val: NDArray[np.float32],
    y_val: NDArray[np.int8],
    x_test: NDArray[np.float32],
    *,
    scale_pos_weight: float,
    out_path: Path,
    n_estimators: int = 1500,
    early_stopping_rounds: int = 50,
    random_state: int = 42,
    latency_calls: int = 300,
) -> tuple[NDArray[np.float64], NDArray[np.float64], int, float, float]:
    """Train histogram XGBoost with validation aucpr early stopping and save .ubj."""
    model = xgb.XGBClassifier(
        tree_method="hist",
        objective="binary:logistic",
        eval_metric="aucpr",
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        n_estimators=n_estimators,
        early_stopping_rounds=early_stopping_rounds,
        random_state=random_state,
        n_jobs=-1,
    )

    t0 = time.perf_counter()
    model.fit(
        x_train,
        y_train,
        eval_set=[(x_val, y_val)],
        verbose=100,
    )
    train_seconds = round(time.perf_counter() - t0, 3)

    best_iter = int(getattr(model, "best_iteration", n_estimators - 1)) + 1
    out_path.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(str(out_path))

    y_prob_val = np.asarray(model.predict_proba(x_val)[:, 1], dtype=np.float64)
    y_prob_test = np.asarray(model.predict_proba(x_test)[:, 1], dtype=np.float64)

    booster = model.get_booster()
    single_ms = _benchmark_single_row_ms(
        lambda row: float(booster.inplace_predict(row)[0]),
        x_test,
        n_calls=latency_calls,
    )
    return y_prob_val, y_prob_test, best_iter, train_seconds, single_ms


def _train_catboost(
    x_train: NDArray[np.float32],
    y_train: NDArray[np.int8],
    x_val: NDArray[np.float32],
    y_val: NDArray[np.int8],
    x_test: NDArray[np.float32],
    *,
    out_path: Path,
    iterations: int = 1500,
    early_stopping_rounds: int = 50,
    random_seed: int = 42,
    latency_calls: int = 300,
) -> tuple[NDArray[np.float64], NDArray[np.float64], int, float, float]:
    """Train CatBoost with validation PRAUC early stopping and save native .cbm."""
    cb_train_dir = out_path.parent / "_catboost_info"
    cb_train_dir.mkdir(parents=True, exist_ok=True)
    try:
        model = cb.CatBoostClassifier(
            loss_function="Logloss",
            eval_metric="PRAUC",
            auto_class_weights="Balanced",
            depth=6,
            learning_rate=0.06,
            iterations=iterations,
            early_stopping_rounds=early_stopping_rounds,
            random_seed=random_seed,
            thread_count=-1,
            verbose=100,
            train_dir=str(cb_train_dir),
        )

        t0 = time.perf_counter()
        model.fit(
            x_train,
            y_train,
            eval_set=(x_val, y_val),
            use_best_model=True,
        )
        train_seconds = round(time.perf_counter() - t0, 3)

        best_iter = int(model.get_best_iteration() or iterations)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        model.save_model(str(out_path))

        y_prob_val = np.asarray(model.predict_proba(x_val)[:, 1], dtype=np.float64)
        y_prob_test = np.asarray(model.predict_proba(x_test)[:, 1], dtype=np.float64)
        single_ms = _benchmark_single_row_ms(
            lambda row: float(model.predict_proba(row)[0, 1]),
            x_test,
            n_calls=latency_calls,
        )
        return y_prob_val, y_prob_test, best_iter, train_seconds, single_ms
    finally:
        shutil.rmtree(cb_train_dir, ignore_errors=True)


def _train_smote_ablation(
    x_train: NDArray[np.float32],
    y_train: NDArray[np.int8],
    x_val: NDArray[np.float32],
    y_val: NDArray[np.int8],
    x_test: NDArray[np.float32],
    *,
    out_path: Path,
    max_subsample: int = 200_000,
    n_estimators: int = 1500,
    early_stopping_rounds: int = 50,
    random_state: int = 42,
    latency_calls: int = 300,
) -> tuple[NDArray[np.float64], NDArray[np.float64], int, float, float, dict[str, int]]:
    """Run Chawla et al. (2002) SMOTE(0.1) ablation strictly on <=200k train subsample."""
    if x_train.shape[0] > max_subsample:
        x_sub, _, y_sub, _ = train_test_split(
            x_train,
            y_train,
            train_size=max_subsample,
            stratify=y_train,
            random_state=random_state,
        )
    else:
        x_sub, y_sub = x_train, y_train

    n_pos = int(np.sum(y_sub == 1))
    n_neg = int(np.sum(y_sub == 0))
    current_ratio = n_pos / max(n_neg, 1)

    if current_ratio < 0.1 and n_pos >= 2:
        k_neighbors = min(5, n_pos - 1)
        smote = SMOTE(
            sampling_strategy=0.1,
            random_state=random_state,
            k_neighbors=k_neighbors,
        )
        x_clean = x_sub if np.all(np.isfinite(x_sub)) else np.nan_to_num(x_sub, copy=True)
        x_res_raw, y_res_raw = smote.fit_resample(x_clean, y_sub)
        x_res = np.asarray(x_res_raw, dtype=np.float32)
        y_res = np.asarray(y_res_raw, dtype=np.int8)
    else:
        x_res = np.asarray(x_sub, dtype=np.float32)
        y_res = np.asarray(y_sub, dtype=np.int8)

    y_prob_val, y_prob_test, best_iter, train_seconds, single_ms = _train_lightgbm(
        x_res,
        y_res,
        x_val,
        y_val,
        x_test,
        scale_pos_weight=1.0,
        out_path=out_path,
        n_estimators=n_estimators,
        early_stopping_rounds=early_stopping_rounds,
        random_state=random_state,
        latency_calls=latency_calls,
    )
    stats = {
        "subsample_rows": int(x_sub.shape[0]),
        "subsample_positives": n_pos,
        "resampled_rows": int(x_res.shape[0]),
        "resampled_positives": int(np.sum(y_res == 1)),
    }
    return y_prob_val, y_prob_test, best_iter, train_seconds, single_ms, stats


def _print_comparison_table(dataset: str, result: BoosterSuiteResult) -> None:
    """Print crisp summary comparison across all trained Day 04 models on untouched test."""
    border = "=" * 96
    print(f"\n{border}")
    print(
        f"FraudShield AI — Day 04 GBDT Benchmark ({dataset}) | "
        f"train pos_weight={result.pos_weight:.2f} (used={result.pos_weight_used:.2f})"
    )
    print(border)
    print(
        f"{'Model':<26} | {'Val PR-AUC':>10} | {'Test PR-AUC':>11} | {'ROC-AUC':>8} | "
        f"{'Test F1':>8} | {'P@50':>6} | {'FP / FN':>13} | {'ms/row':>7}"
    )
    print("-" * 96)
    for name, s in result.models.items():
        vm = s.val_metrics
        tm = s.test_metrics
        fp_fn = f"{tm['FP']:,} / {tm['FN']:,}"
        print(
            f"{name:<26} | {vm['pr_auc']:>10.5f} | {tm['pr_auc']:>11.5f} | "
            f"{tm['roc_auc']:>8.5f} | {tm['f1']:>8.5f} | {tm['precision_at_50']:>6.4f} | "
            f"{fp_fn:>13} | {s.single_row_inference_ms:>7.4f}"
        )
    print(border)


def train_boosters(
    dataset: DatasetName = "sparkov",
    *,
    sample: bool = False,
    run_smote_ablation: bool = False,
    pos_weight_mode: PosWeightMode = "full",
    n_estimators: int = 1500,
    early_stopping_rounds: int = 50,
    sample_train_rows: int = 80_000,
    sample_eval_rows: int = 20_000,
    latency_benchmark_calls: int = 300,
    settings: Settings | None = None,
) -> BoosterSuiteResult:
    """Train LightGBM, XGBoost, CatBoost (plus optional SMOTE ablation) on hybrid splits."""
    cfg = settings or get_settings()
    cfg.ensure_directories(dataset)

    schema_path = cfg.FEATURE_ARTIFACTS_DIR / f"{dataset}_hybrid_schema.json"
    if not schema_path.exists():
        raise FileNotFoundError(
            f"Hybrid schema not found: {schema_path}. "
            f"Run `python -m src.models.autoencoder --dataset {dataset}` first."
        )
    schema_doc = json.loads(schema_path.read_text(encoding="utf-8"))
    numeric_cols: list[str] = list(schema_doc["numeric_features"])
    categorical_cols: list[str] = list(schema_doc["categorical_features"])
    all_feature_cols = [*numeric_cols, *categorical_cols]

    feat_dir = cfg.features_dataset_dir(dataset)
    train_path = feat_dir / "train_hybrid.parquet"
    val_path = feat_dir / "val_hybrid.parquet"
    test_path = feat_dir / "test_hybrid.parquet"

    for p in (train_path, val_path, test_path):
        if not p.exists():
            raise FileNotFoundError(f"Missing hybrid feature Parquet file: {p}")

    cat_vocab = _build_train_categorical_vocab(train_path, categorical_cols)

    logger.info(
        "Loading hybrid Parquet splits as compact float32 matrices",
        extra={
            "dataset": dataset,
            "sample": sample,
            "numeric_features": len(numeric_cols),
            "categorical_features": len(categorical_cols),
            "total_features": len(all_feature_cols),
        },
    )

    x_train, y_train, _, _, _ = _load_hybrid_matrix_float32(
        train_path,
        numeric_cols,
        categorical_cols,
        cat_vocab,
        sample_limit=sample_train_rows if sample else None,
        take_tail=True,
    )
    x_val, y_val, val_unix, val_ae_score, val_ae_z = _load_hybrid_matrix_float32(
        val_path,
        numeric_cols,
        categorical_cols,
        cat_vocab,
        sample_limit=sample_eval_rows if sample else None,
        take_tail=False,
    )
    x_test, y_test, test_unix, test_ae_score, test_ae_z = _load_hybrid_matrix_float32(
        test_path,
        numeric_cols,
        categorical_cols,
        cat_vocab,
        sample_limit=sample_eval_rows if sample else None,
        take_tail=False,
    )

    num_pos = int(np.sum(y_train == 1))
    num_neg = int(np.sum(y_train == 0))
    pos_weight = float(num_neg / max(num_pos, 1))
    pos_weight_used = (
        float(math.sqrt(pos_weight)) if pos_weight_mode == "sqrt" else pos_weight
    )

    model_dir = cfg.model_dataset_dir(dataset)
    model_dir.mkdir(parents=True, exist_ok=True)
    benchmark_path = cfg.REPORTS_DIR / f"model_benchmark_{dataset}.json"

    contract_path = model_dir / "booster_feature_contract.json"
    contract_path.write_text(
        json.dumps(
            {
                "dataset": dataset,
                "generated_at_utc": datetime.now(tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "numeric_features": numeric_cols,
                "categorical_features": categorical_cols,
                "all_model_features": all_feature_cols,
                "unknown_category_code": 0,
                "categorical_vocab": cat_vocab,
                "pos_weight_raw": pos_weight,
                "pos_weight_used": pos_weight_used,
                "pos_weight_mode": pos_weight_mode,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    common_meta: dict[str, Any] = {
        "is_sample": sample,
        "feature_count": len(all_feature_cols),
        "train_rows": int(x_train.shape[0]),
        "train_positives": num_pos,
        "val_rows": int(x_val.shape[0]),
        "test_rows": int(x_test.shape[0]),
        "pos_weight_raw": round(pos_weight, 4),
        "pos_weight_used": round(pos_weight_used, 4),
        "pos_weight_mode": pos_weight_mode,
    }

    trained_models: dict[str, SingleBoosterSummary] = {}
    val_prob_cols: dict[str, NDArray[np.float64]] = {}
    test_prob_cols: dict[str, NDArray[np.float64]] = {}

    # 1. LightGBM (lightgbm_hybrid)
    lgbm_path = model_dir / "lgbm_hybrid.txt"
    lgbm_val, lgbm_test, lgbm_iter, lgbm_sec, lgbm_ms = _train_lightgbm(
        x_train,
        y_train,
        x_val,
        y_val,
        x_test,
        scale_pos_weight=pos_weight_used,
        out_path=lgbm_path,
        n_estimators=n_estimators,
        early_stopping_rounds=early_stopping_rounds,
        latency_calls=latency_benchmark_calls,
    )
    trained_models["lightgbm_hybrid"] = _evaluate_and_log_booster(
        model_name="lightgbm_hybrid",
        dataset=dataset,
        y_val=y_val,
        y_prob_val=lgbm_val,
        y_test=y_test,
        y_prob_test=lgbm_test,
        train_seconds=lgbm_sec,
        single_row_ms=lgbm_ms,
        best_iteration=lgbm_iter,
        artifact_path=lgbm_path,
        benchmark_path=benchmark_path,
        extra_metadata={
            **common_meta,
            "hyperparameters": {
                "objective": "binary",
                "metric": "average_precision",
                "learning_rate": 0.05,
                "num_leaves": 63,
                "min_child_samples": 50,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "scale_pos_weight": round(pos_weight_used, 4),
                "n_estimators": n_estimators,
                "early_stopping_rounds": early_stopping_rounds,
            },
        },
    )
    val_prob_cols["prob_lightgbm_hybrid"] = lgbm_val
    test_prob_cols["prob_lightgbm_hybrid"] = lgbm_test

    # 2. XGBoost (xgboost_hybrid)
    xgb_path = model_dir / "xgb_hybrid.ubj"
    xgb_val, xgb_test, xgb_iter, xgb_sec, xgb_ms = _train_xgboost(
        x_train,
        y_train,
        x_val,
        y_val,
        x_test,
        scale_pos_weight=pos_weight_used,
        out_path=xgb_path,
        n_estimators=n_estimators,
        early_stopping_rounds=early_stopping_rounds,
        latency_calls=latency_benchmark_calls,
    )
    trained_models["xgboost_hybrid"] = _evaluate_and_log_booster(
        model_name="xgboost_hybrid",
        dataset=dataset,
        y_val=y_val,
        y_prob_val=xgb_val,
        y_test=y_test,
        y_prob_test=xgb_test,
        train_seconds=xgb_sec,
        single_row_ms=xgb_ms,
        best_iteration=xgb_iter,
        artifact_path=xgb_path,
        benchmark_path=benchmark_path,
        extra_metadata={
            **common_meta,
            "hyperparameters": {
                "tree_method": "hist",
                "objective": "binary:logistic",
                "eval_metric": "aucpr",
                "learning_rate": 0.05,
                "max_depth": 6,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "scale_pos_weight": round(pos_weight_used, 4),
                "n_estimators": n_estimators,
                "early_stopping_rounds": early_stopping_rounds,
            },
        },
    )
    val_prob_cols["prob_xgboost_hybrid"] = xgb_val
    test_prob_cols["prob_xgboost_hybrid"] = xgb_test

    # 3. CatBoost (catboost_hybrid)
    cb_path = model_dir / "catboost_hybrid.cbm"
    cb_val, cb_test, cb_iter, cb_sec, cb_ms = _train_catboost(
        x_train,
        y_train,
        x_val,
        y_val,
        x_test,
        out_path=cb_path,
        iterations=n_estimators,
        early_stopping_rounds=early_stopping_rounds,
        latency_calls=latency_benchmark_calls,
    )
    trained_models["catboost_hybrid"] = _evaluate_and_log_booster(
        model_name="catboost_hybrid",
        dataset=dataset,
        y_val=y_val,
        y_prob_val=cb_val,
        y_test=y_test,
        y_prob_test=cb_test,
        train_seconds=cb_sec,
        single_row_ms=cb_ms,
        best_iteration=cb_iter,
        artifact_path=cb_path,
        benchmark_path=benchmark_path,
        extra_metadata={
            **common_meta,
            "hyperparameters": {
                "loss_function": "Logloss",
                "eval_metric": "PRAUC",
                "auto_class_weights": "Balanced",
                "depth": 6,
                "learning_rate": 0.06,
                "iterations": n_estimators,
                "early_stopping_rounds": early_stopping_rounds,
            },
        },
    )
    val_prob_cols["prob_catboost_hybrid"] = cb_val
    test_prob_cols["prob_catboost_hybrid"] = cb_test

    # 4. Optional SMOTE ablation (Chawla et al., 2002) strictly on train subsample
    if run_smote_ablation:
        smote_path = model_dir / "lgbm_smote_ablation.txt"
        sm_val, sm_test, sm_iter, sm_sec, sm_ms, sm_stats = _train_smote_ablation(
            x_train,
            y_train,
            x_val,
            y_val,
            x_test,
            out_path=smote_path,
            n_estimators=n_estimators,
            early_stopping_rounds=early_stopping_rounds,
            latency_calls=latency_benchmark_calls,
        )
        trained_models["lightgbm_smote_ablation"] = _evaluate_and_log_booster(
            model_name="lightgbm_smote_ablation",
            dataset=dataset,
            y_val=y_val,
            y_prob_val=sm_val,
            y_test=y_test,
            y_prob_test=sm_test,
            train_seconds=sm_sec,
            single_row_ms=sm_ms,
            best_iteration=sm_iter,
            artifact_path=smote_path,
            benchmark_path=benchmark_path,
            extra_metadata={
                **common_meta,
                "smote_ablation": sm_stats,
                "hyperparameters": {
                    "smote_sampling_strategy": 0.1,
                    "objective": "binary",
                    "metric": "average_precision",
                    "learning_rate": 0.05,
                    "num_leaves": 63,
                    "min_child_samples": 50,
                    "scale_pos_weight": 1.0,
                },
            },
        )
        val_prob_cols["prob_lightgbm_smote_ablation"] = sm_val
        test_prob_cols["prob_lightgbm_smote_ablation"] = sm_test

    # Persist combined raw validation & test probability predictions for Day 04 Part B
    val_df = pl.DataFrame(
        {
            "split": ["val"] * len(y_val),
            "unix_time": val_unix,
            "target": y_val,
            "ae_anomaly_score": val_ae_score,
            "ae_anomaly_zscore": val_ae_z,
            **val_prob_cols,
        }
    )
    test_df = pl.DataFrame(
        {
            "split": ["test"] * len(y_test),
            "unix_time": test_unix,
            "target": y_test,
            "ae_anomaly_score": test_ae_score,
            "ae_anomaly_zscore": test_ae_z,
            **test_prob_cols,
        }
    )
    oof_preds_path = model_dir / "oof_val_test_preds.parquet"
    pl.concat([val_df, test_df], how="vertical").write_parquet(
        oof_preds_path, compression="snappy"
    )

    result = BoosterSuiteResult(
        dataset=dataset,
        contract_path=contract_path,
        oof_preds_path=oof_preds_path,
        benchmark_path=benchmark_path,
        pos_weight=pos_weight,
        pos_weight_used=pos_weight_used,
        models=trained_models,
    )
    _print_comparison_table(dataset, result)
    return result


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for `python -m src.models.train_boosters`."""
    parser = argparse.ArgumentParser(
        prog="python -m src.models.train_boosters",
        description="FraudShield AI Day 04 (Part A) GBDT training & SMOTE ablation pipeline.",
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
        help="Run on chronological subsample (80k train / 20k val / 20k test).",
    )
    parser.add_argument(
        "--run-smote-ablation",
        action="store_true",
        help="Run Chawla et al. (2002) SMOTE(0.1) ablation on up to 200k train subsample.",
    )
    parser.add_argument(
        "--pos-weight-mode",
        choices=["full", "sqrt"],
        default="full",
        help="Class imbalance weighting mode for LightGBM/XGBoost (default: full = neg/pos).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for `python -m src.models.train_boosters`."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    settings = get_settings()
    dataset: DatasetName = args.dataset or settings.PRIMARY_DATASET
    train_boosters(
        dataset=dataset,
        sample=bool(args.sample),
        run_smote_ablation=bool(args.run_smote_ablation),
        pos_weight_mode=args.pos_weight_mode,
        settings=settings,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
