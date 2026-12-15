"""Unsupervised PyTorch Tabular Autoencoder for FraudShield AI (Day 03 Part B).

Implements:
- Strict unsupervised training on legitimate (`target == 0`) transactions only.
- RobustScaler fitted strictly on legitimate `train` rows and clipped to `[-10.0, 10.0]`.
- Early stopping strictly on legitimate `val` (`target == 0`) reconstruction loss.
- `TabularAutoencoder` (`input_dim -> 64 -> 32 -> 16 -> 32 -> 64 -> input_dim`) with
  `Linear + LayerNorm + SiLU` blocks, `SmoothL1Loss`, `AdamW`, and `CosineAnnealingLR`.
- Batched anomaly scoring (`ae_anomaly_score`, `ae_anomaly_zscore`) appended into
  `data/features/{dataset}/{train,val,test}_hybrid.parquet` and `{dataset}_hybrid_schema.json`.
- Sub-5 ms CPU `AutoencoderScorer.load(...).score_single(...)` wrapper for live scoring.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch
import torch.nn as nn
from numpy.typing import NDArray
from sklearn.preprocessing import RobustScaler

from src.config import DatasetName, Settings, get_logger, get_settings
from src.models.metrics import (
    evaluate_predictions,
    find_optimal_f1_threshold,
    log_model_benchmark,
)

logger = get_logger(__name__)

AUTOENCODER_MODEL_NAME = "pytorch_autoencoder_unsupervised"
DEFAULT_CLIP_LOW = -10.0
DEFAULT_CLIP_HIGH = 10.0


def _set_deterministic_seeds(seed: int = 42, *, seed_cuda: bool = True) -> None:
    """Pin Python, NumPy, and PyTorch random seeds for reproducible training."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if seed_cuda and torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _select_training_device() -> torch.device:
    """Select CUDA if available, else Apple MPS, else CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps_backend = getattr(torch.backends, "mps", None)
    if mps_backend is not None and mps_backend.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _scale_and_clip(
    x: NDArray[np.float32],
    center: NDArray[np.float32],
    scale: NDArray[np.float32],
    clip_low: float = DEFAULT_CLIP_LOW,
    clip_high: float = DEFAULT_CLIP_HIGH,
) -> NDArray[np.float32]:
    """Apply RobustScaler parameters and clip extreme spikes cleanly in float32."""
    scaled = (x - center) / scale
    return np.clip(scaled, clip_low, clip_high).astype(np.float32, copy=False)


class TabularAutoencoder(nn.Module):
    """Symmetric bottleneck MLP Autoencoder with LayerNorm, SiLU, and Dropout."""

    def __init__(
        self,
        input_dim: int,
        hidden_dims: tuple[int, int] = (64, 32),
        latent_dim: int = 16,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        h1, h2 = hidden_dims
        self.input_dim = int(input_dim)
        self.hidden_dims = (int(h1), int(h2))
        self.latent_dim = int(latent_dim)
        self.dropout = float(dropout)

        self.encoder = nn.Sequential(
            nn.Linear(self.input_dim, h1),
            nn.LayerNorm(h1),
            nn.SiLU(),
            nn.Dropout(self.dropout),
            nn.Linear(h1, h2),
            nn.LayerNorm(h2),
            nn.SiLU(),
            nn.Dropout(self.dropout),
            nn.Linear(h2, self.latent_dim),
            nn.LayerNorm(self.latent_dim),
            nn.SiLU(),
        )

        self.decoder = nn.Sequential(
            nn.Linear(self.latent_dim, h2),
            nn.LayerNorm(h2),
            nn.SiLU(),
            nn.Linear(h2, h1),
            nn.LayerNorm(h1),
            nn.SiLU(),
            nn.Linear(h1, self.input_dim),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Project scaled tabular vector into the 16-d latent bottleneck."""
        return self.encoder(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Reconstruct scaled tabular vector from bottleneck representation."""
        z = self.encoder(x)
        return self.decoder(z)


class AutoencoderScorer:
    """Fast CPU inference wrapper (<5 ms/txn) for online autoencoder scoring."""

    def __init__(
        self,
        *,
        model: TabularAutoencoder,
        feature_names: tuple[str, ...],
        scaler_center: NDArray[np.float32],
        scaler_scale: NDArray[np.float32],
        impute_medians: NDArray[np.float32],
        clip_low: float,
        clip_high: float,
        train_err_mean: float,
        train_err_std: float,
        dataset: str,
    ) -> None:
        self.model = model
        self.model.eval()
        self.feature_names = feature_names
        self.scaler_center = scaler_center
        self.scaler_scale = scaler_scale
        self.impute_medians = impute_medians
        self.clip_low = float(clip_low)
        self.clip_high = float(clip_high)
        self.train_err_mean = float(train_err_mean)
        self.train_err_std = max(float(train_err_std), 1e-8)
        self.dataset = dataset

    @classmethod
    def load(cls, checkpoint_path: Path | str, *, device: str = "cpu") -> AutoencoderScorer:
        """Load serialized `autoencoder.pt` checkpoint onto CPU for low-latency scoring."""
        ckpt_path = Path(checkpoint_path)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Autoencoder checkpoint not found: {ckpt_path}")

        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        model = TabularAutoencoder(
            input_dim=int(ckpt["input_dim"]),
            hidden_dims=tuple(int(d) for d in ckpt["hidden_dims"]),  # type: ignore[arg-type]
            latent_dim=int(ckpt["latent_dim"]),
            dropout=float(ckpt["dropout"]),
        )
        model.load_state_dict(ckpt["state_dict"])
        model.to(device)
        model.eval()

        return cls(
            model=model,
            feature_names=tuple(str(c) for c in ckpt["feature_names"]),
            scaler_center=np.asarray(ckpt["scaler_center"], dtype=np.float32),
            scaler_scale=np.asarray(ckpt["scaler_scale"], dtype=np.float32),
            impute_medians=np.asarray(ckpt["impute_medians"], dtype=np.float32),
            clip_low=float(ckpt["clip_low"]),
            clip_high=float(ckpt["clip_high"]),
            train_err_mean=float(ckpt["train_err_mean"]),
            train_err_std=float(ckpt["train_err_std"]),
            dataset=str(ckpt.get("dataset", "sparkov")),
        )

    def score_single(self, feature_dict: dict[str, Any]) -> tuple[float, float]:
        """Score one transaction dictionary returning `(ae_anomaly_score, ae_anomaly_zscore)`."""
        vec = np.empty(len(self.feature_names), dtype=np.float32)
        medians = self.impute_medians
        for idx, col in enumerate(self.feature_names):
            raw_val = feature_dict.get(col)
            if raw_val is None or isinstance(raw_val, bool):
                vec[idx] = medians[idx]
            else:
                try:
                    fval = float(raw_val)
                    vec[idx] = fval if math.isfinite(fval) else medians[idx]
                except (TypeError, ValueError):
                    vec[idx] = medians[idx]

        scaled = np.clip((vec - self.scaler_center) / self.scaler_scale, self.clip_low, self.clip_high)
        x_tensor = torch.from_numpy(scaled).unsqueeze(0)

        with torch.no_grad():
            recon = self.model(x_tensor).squeeze(0).numpy()

        diff = scaled - recon
        mse = float(np.mean(diff * diff))
        zscore = (mse - self.train_err_mean) / self.train_err_std
        return mse, zscore


@dataclass(slots=True)
class AutoencoderRunResult:
    """Artifacts, separation stats, and evaluation metrics from `train_autoencoder`."""

    dataset: DatasetName
    checkpoint_path: Path
    hybrid_schema_path: Path
    train_hybrid_path: Path
    val_hybrid_path: Path
    test_hybrid_path: Path
    benchmark_path: Path
    device_used: str
    epochs_trained: int
    best_epoch: int
    best_val_loss: float
    val_separation: dict[str, float]
    val_metrics: dict[str, Any]
    test_metrics: dict[str, Any]
    train_seconds: float
    single_row_cpu_ms: float


def _load_split_numeric_float32(
    parquet_path: Path,
    numeric_cols: list[str],
    *,
    sample_limit: int | None = None,
    take_tail: bool = False,
) -> tuple[pl.DataFrame, NDArray[np.float32], NDArray[np.int8]]:
    """Read full DataFrame (for later hybrid export) plus compact float32/int8 arrays."""
    lf = pl.scan_parquet(parquet_path)
    if sample_limit is not None:
        lf = lf.tail(sample_limit) if take_tail else lf.head(sample_limit)
    df = lf.collect(engine="streaming")
    x = df.select(numeric_cols).to_numpy().astype(np.float32, copy=False)
    y = df["target"].to_numpy().astype(np.int8, copy=False)
    return df, x, y


def _impute_with_medians(x: NDArray[np.float32], medians: NDArray[np.float32]) -> NDArray[np.float32]:
    """Replace any non-finite cells in `x` with precomputed train-legit medians."""
    if np.all(np.isfinite(x)):
        return x
    out = x.copy()
    bad_mask = ~np.isfinite(out)
    col_indices = np.where(bad_mask)[1]
    out[bad_mask] = medians[col_indices]
    return out


def _evaluate_reconstruction_loss(
    model: TabularAutoencoder,
    x_scaled: NDArray[np.float32],
    criterion: nn.Module,
    *,
    batch_size: int,
    device: torch.device,
) -> float:
    """Compute mean SmoothL1/reconstruction loss in batches without gradient tracking."""
    model.eval()
    total_loss = 0.0
    total_rows = x_scaled.shape[0]
    if total_rows == 0:
        return 0.0

    with torch.no_grad():
        for start in range(0, total_rows, batch_size):
            end = min(start + batch_size, total_rows)
            xb = torch.from_numpy(x_scaled[start:end]).to(device, non_blocking=True)
            recon = model(xb)
            loss = criterion(recon, xb)
            total_loss += float(loss.item()) * (end - start)
    return total_loss / total_rows


def _score_batches_mse(
    model: TabularAutoencoder,
    x_scaled: NDArray[np.float32],
    *,
    batch_size: int,
    device: torch.device,
) -> NDArray[np.float64]:
    """Compute per-row MSE reconstruction error (`ae_anomaly_score`) in low-RAM batches."""
    model.eval()
    n_rows = x_scaled.shape[0]
    scores = np.empty(n_rows, dtype=np.float64)

    with torch.no_grad():
        for start in range(0, n_rows, batch_size):
            end = min(start + batch_size, n_rows)
            xb = torch.from_numpy(x_scaled[start:end]).to(device, non_blocking=True)
            recon = model(xb)
            diff = xb - recon
            batch_mse = torch.mean(diff * diff, dim=1)
            scores[start:end] = batch_mse.cpu().numpy().astype(np.float64, copy=False)
    return scores


def _write_hybrid_parquet(
    df: pl.DataFrame,
    ae_score: NDArray[np.float64],
    ae_zscore: NDArray[np.float64],
    out_path: Path,
) -> pl.Schema:
    """Append `ae_anomaly_score` and `ae_anomaly_zscore` right before `target` and write Parquet."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    non_target_cols = [c for c in df.columns if c != "target"]
    enriched = df.with_columns(
        [
            pl.Series("ae_anomaly_score", ae_score, dtype=pl.Float64),
            pl.Series("ae_anomaly_zscore", ae_zscore, dtype=pl.Float64),
        ]
    ).select([*non_target_cols, "ae_anomaly_score", "ae_anomaly_zscore", "target"])
    enriched.write_parquet(out_path, compression="snappy")
    return enriched.schema


def _benchmark_scorer_latency_ms(
    scorer: AutoencoderScorer,
    feature_dicts: list[dict[str, float]],
    *,
    n_calls: int = 300,
) -> float:
    """Measure average single-row `AutoencoderScorer.score_single` latency on CPU (ms)."""
    n_samples = len(feature_dicts)
    calls = min(n_calls, max(50, n_samples * 5))
    _ = scorer.score_single(feature_dicts[0])

    t0 = time.perf_counter()
    for i in range(calls):
        _ = scorer.score_single(feature_dicts[i % n_samples])
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return round(elapsed_ms / calls, 4)


def train_autoencoder(
    dataset: DatasetName = "sparkov",
    *,
    sample: bool = False,
    epochs: int = 25,
    batch_size: int = 4096,
    patience: int = 4,
    sample_train_rows: int = 60_000,
    sample_eval_rows: int = 15_000,
    seed: int = 42,
    device_override: str | None = None,
    settings: Settings | None = None,
) -> AutoencoderRunResult:
    """Train unsupervised TabularAutoencoder, score all splits, and emit hybrid Parquet/schema."""
    _set_deterministic_seeds(seed, seed_cuda=(device_override != "cpu"))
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
    categorical_features: list[str] = list(schema_doc["categorical_features"])
    metadata_columns: list[str] = list(schema_doc["metadata_columns"])

    feat_dir = cfg.features_dataset_dir(dataset)
    train_in = feat_dir / "train_features.parquet"
    val_in = feat_dir / "val_features.parquet"
    test_in = feat_dir / "test_features.parquet"

    for p in (train_in, val_in, test_in):
        if not p.exists():
            raise FileNotFoundError(f"Missing Day 02 feature Parquet: {p}")

    device = torch.device(device_override) if device_override is not None else _select_training_device()
    logger.info(
        "Starting unsupervised TabularAutoencoder training",
        extra={
            "dataset": dataset,
            "sample": sample,
            "epochs": epochs,
            "batch_size": batch_size,
            "device": str(device),
            "input_dim": len(numeric_features),
        },
    )

    df_train, x_train_raw, y_train = _load_split_numeric_float32(
        train_in,
        numeric_features,
        sample_limit=sample_train_rows if sample else None,
        take_tail=True,
    )
    df_val, x_val_raw, y_val = _load_split_numeric_float32(
        val_in,
        numeric_features,
        sample_limit=sample_eval_rows if sample else None,
        take_tail=False,
    )

    # Strictly legitimate-only subsets for scaler fitting, training, and early stopping
    train_legit_mask = y_train == 0
    val_legit_mask = y_val == 0
    if int(np.sum(train_legit_mask)) == 0 or int(np.sum(val_legit_mask)) == 0:
        raise ValueError("Both train and val must contain legitimate (target==0) transactions.")

    x_train_legit = x_train_raw[train_legit_mask]
    impute_medians = np.nanmedian(x_train_legit, axis=0).astype(np.float32)
    impute_medians = np.where(np.isfinite(impute_medians), impute_medians, 0.0).astype(np.float32)

    x_train_legit = _impute_with_medians(x_train_legit, impute_medians)
    x_train_clean = _impute_with_medians(x_train_raw, impute_medians)
    x_val_clean = _impute_with_medians(x_val_raw, impute_medians)

    scaler = RobustScaler()
    scaler.fit(x_train_legit)
    scaler_center = np.asarray(scaler.center_, dtype=np.float32)
    raw_scale = np.asarray(scaler.scale_, dtype=np.float32)
    scaler_scale = np.where(raw_scale == 0.0, 1.0, raw_scale).astype(np.float32)

    x_train_legit_scaled = _scale_and_clip(x_train_legit, scaler_center, scaler_scale)
    x_val_legit_scaled = _scale_and_clip(
        x_val_clean[val_legit_mask], scaler_center, scaler_scale
    )

    model = TabularAutoencoder(
        input_dim=len(numeric_features),
        hidden_dims=(64, 32),
        latent_dim=16,
        dropout=0.1,
    ).to(device)
    criterion = nn.SmoothL1Loss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    n_legit_train = x_train_legit_scaled.shape[0]
    best_val_loss = float("inf")
    best_epoch = 0
    best_state_dict = copy.deepcopy(model.state_dict())
    epochs_no_improve = 0
    epochs_trained = 0

    t0 = time.perf_counter()
    # Keep training tensor on GPU if total tensor footprint fits comfortably (< 750 MB)
    use_pinned_device_tensor = (
        device.type == "cuda" and x_train_legit_scaled.nbytes < 750 * 1024 * 1024
    )
    train_tensor_all = (
        torch.from_numpy(x_train_legit_scaled).to(device) if use_pinned_device_tensor else None
    )

    for epoch in range(1, epochs + 1):
        model.train()
        epochs_trained = epoch
        epoch_loss_sum = 0.0

        if train_tensor_all is not None:
            perm = torch.randperm(n_legit_train, device=device)
            for start in range(0, n_legit_train, batch_size):
                idx = perm[start : start + batch_size]
                xb = train_tensor_all[idx]
                optimizer.zero_grad(set_to_none=True)
                recon = model(xb)
                loss = criterion(recon, xb)
                loss.backward()
                optimizer.step()
                epoch_loss_sum += float(loss.item()) * xb.size(0)
        else:
            perm_np = np.random.permutation(n_legit_train)
            for start in range(0, n_legit_train, batch_size):
                idx_np = perm_np[start : start + batch_size]
                xb = torch.from_numpy(x_train_legit_scaled[idx_np]).to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                recon = model(xb)
                loss = criterion(recon, xb)
                loss.backward()
                optimizer.step()
                epoch_loss_sum += float(loss.item()) * xb.size(0)

        scheduler.step()
        train_epoch_loss = epoch_loss_sum / n_legit_train
        val_legit_loss = _evaluate_reconstruction_loss(
            model,
            x_val_legit_scaled,
            criterion,
            batch_size=max(batch_size, 8192),
            device=device,
        )

        logger.info(
            "Autoencoder epoch complete",
            extra={
                "dataset": dataset,
                "epoch": epoch,
                "train_legit_loss": round(train_epoch_loss, 6),
                "val_legit_loss": round(val_legit_loss, 6),
                "lr": round(float(scheduler.get_last_lr()[0]), 7),
            },
        )

        if val_legit_loss < best_val_loss - 1e-6:
            best_val_loss = val_legit_loss
            best_epoch = epoch
            best_state_dict = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                logger.info(
                    "Early stopping triggered on legitimate validation loss",
                    extra={
                        "dataset": dataset,
                        "stopped_epoch": epoch,
                        "best_epoch": best_epoch,
                        "best_val_loss": round(best_val_loss, 6),
                    },
                )
                break

    train_seconds = round(time.perf_counter() - t0, 3)
    del train_tensor_all
    if device.type == "cuda":
        torch.cuda.empty_cache()

    model.load_state_dict(best_state_dict)
    model.eval()

    # Score train, val, and test in memory-bounded batches
    eval_batch_size = max(batch_size, 8192)
    x_train_scaled = _scale_and_clip(x_train_clean, scaler_center, scaler_scale)
    x_val_scaled = _scale_and_clip(x_val_clean, scaler_center, scaler_scale)

    train_scores = _score_batches_mse(model, x_train_scaled, batch_size=eval_batch_size, device=device)
    val_scores = _score_batches_mse(model, x_val_scaled, batch_size=eval_batch_size, device=device)

    # Fit z-score mean/std strictly on legitimate train reconstruction errors
    train_legit_scores = train_scores[train_legit_mask]
    train_err_mean = float(np.mean(train_legit_scores))
    train_err_std = max(float(np.std(train_legit_scores)), 1e-8)

    train_zscores = (train_scores - train_err_mean) / train_err_std
    val_zscores = (val_scores - train_err_mean) / train_err_std

    # Statistical separation verification on val: median and p95 for target==0 vs target==1
    val_legit_scores = val_scores[y_val == 0]
    val_fraud_scores = val_scores[y_val == 1]
    val_separation = {
        "legit_median_score": float(np.median(val_legit_scores)),
        "legit_p95_score": float(np.percentile(val_legit_scores, 95)),
        "fraud_median_score": (
            float(np.median(val_fraud_scores)) if val_fraud_scores.size > 0 else 0.0
        ),
        "fraud_p95_score": (
            float(np.percentile(val_fraud_scores, 95)) if val_fraud_scores.size > 0 else 0.0
        ),
    }

    # Write enriched train & val hybrid Parquet before loading test to minimize peak RAM
    train_hybrid_path = feat_dir / "train_hybrid.parquet"
    val_hybrid_path = feat_dir / "val_hybrid.parquet"
    test_hybrid_path = feat_dir / "test_hybrid.parquet"

    _write_hybrid_parquet(df_train, train_scores, train_zscores, train_hybrid_path)
    _write_hybrid_parquet(df_val, val_scores, val_zscores, val_hybrid_path)
    del df_train, x_train_raw, x_train_clean, x_train_scaled, x_train_legit
    del df_val, x_val_raw, x_val_clean, x_val_scaled

    df_test, x_test_raw, y_test = _load_split_numeric_float32(
        test_in,
        numeric_features,
        sample_limit=sample_eval_rows if sample else None,
        take_tail=False,
    )
    x_test_clean = _impute_with_medians(x_test_raw, impute_medians)
    x_test_scaled = _scale_and_clip(x_test_clean, scaler_center, scaler_scale)
    test_scores = _score_batches_mse(model, x_test_scaled, batch_size=eval_batch_size, device=device)
    test_zscores = (test_scores - train_err_mean) / train_err_std
    hybrid_schema = _write_hybrid_parquet(df_test, test_scores, test_zscores, test_hybrid_path)

    # Save checkpoint on CPU so online AutoencoderScorer.load() requires zero GPU overhead
    model_dir = cfg.model_dataset_dir(dataset)
    model_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = model_dir / "autoencoder.pt"
    cpu_state_dict = {k: v.detach().cpu() for k, v in best_state_dict.items()}
    torch.save(
        {
            "dataset": dataset,
            "state_dict": cpu_state_dict,
            "input_dim": len(numeric_features),
            "hidden_dims": (64, 32),
            "latent_dim": 16,
            "dropout": 0.1,
            "feature_names": numeric_features,
            "scaler_center": [float(v) for v in scaler_center.tolist()],
            "scaler_scale": [float(v) for v in scaler_scale.tolist()],
            "impute_medians": [float(v) for v in impute_medians.tolist()],
            "clip_low": DEFAULT_CLIP_LOW,
            "clip_high": DEFAULT_CLIP_HIGH,
            "train_err_mean": train_err_mean,
            "train_err_std": train_err_std,
        },
        checkpoint_path,
    )

    # Save updated Day 04 hybrid feature schema JSON
    hybrid_numeric = [*numeric_features, "ae_anomaly_score", "ae_anomaly_zscore"]
    hybrid_all_features = [*hybrid_numeric, *categorical_features]
    hybrid_schema_doc: dict[str, Any] = {
        "dataset": dataset,
        "generated_at_utc": datetime.now(tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "is_sample": sample,
        "base_feature_schema": str(schema_path),
        "target_column": "target",
        "metadata_columns": metadata_columns,
        "numeric_features": hybrid_numeric,
        "categorical_features": categorical_features,
        "all_model_features": hybrid_all_features,
        "feature_count": len(hybrid_all_features),
        "feature_dtypes": {col: str(hybrid_schema[col]) for col in hybrid_all_features},
        "parquet_schema": {col: str(dtype) for col, dtype in hybrid_schema.items()},
    }
    hybrid_schema_path = cfg.FEATURE_ARTIFACTS_DIR / f"{dataset}_hybrid_schema.json"
    hybrid_schema_path.write_text(json.dumps(hybrid_schema_doc, indent=2), encoding="utf-8")

    # Monotonic probability-bounded mapping for threshold selection & unified metrics.py evaluation
    val_probs = 1.0 - np.exp(-np.clip(val_scores, 0.0, 50.0))
    test_probs = 1.0 - np.exp(-np.clip(test_scores, 0.0, 50.0))

    opt_threshold = find_optimal_f1_threshold(y_val, val_probs)
    val_metrics = evaluate_predictions(y_val, val_probs, threshold=opt_threshold)
    test_metrics = evaluate_predictions(y_test, test_probs, threshold=opt_threshold)

    # Verify AutoencoderScorer online latency on CPU
    scorer = AutoencoderScorer.load(checkpoint_path, device="cpu")
    n_bench = min(50, df_test.height)
    bench_dicts = df_test.head(n_bench).select(numeric_features).to_dicts()
    single_row_cpu_ms = _benchmark_scorer_latency_ms(scorer, bench_dicts)

    benchmark_path = cfg.REPORTS_DIR / f"model_benchmark_{dataset}.json"
    metadata: dict[str, Any] = {
        "is_sample": sample,
        "unsupervised_protocol": "trained_and_early_stopped_on_target_eq_0_only",
        "device_used": str(device),
        "architecture": f"{len(numeric_features)}->64->32->16->32->64->{len(numeric_features)}",
        "loss_function": "SmoothL1Loss",
        "optimizer": "AdamW(lr=1e-3, weight_decay=1e-4) + CosineAnnealingLR",
        "epochs_requested": epochs,
        "epochs_trained": epochs_trained,
        "best_epoch": best_epoch,
        "best_val_legit_loss": round(best_val_loss, 6),
        "batch_size": batch_size,
        "train_legit_rows": int(np.sum(train_legit_mask)),
        "val_rows": int(y_val.size),
        "test_rows": int(y_test.size),
        "train_err_mean": round(train_err_mean, 6),
        "train_err_std": round(train_err_std, 6),
        "val_separation": val_separation,
        "train_seconds": train_seconds,
        "single_row_cpu_inference_ms": single_row_cpu_ms,
        "checkpoint_path": str(checkpoint_path),
        "hybrid_schema_path": str(hybrid_schema_path),
    }

    log_model_benchmark(
        model_name=AUTOENCODER_MODEL_NAME,
        dataset=dataset,
        val_metrics=val_metrics,
        test_metrics=test_metrics,
        metadata=metadata,
        report_path=benchmark_path,
    )

    logger.info(
        "Completed TabularAutoencoder training, scoring, and hybrid enrichment",
        extra={
            "dataset": dataset,
            "device_used": str(device),
            "best_epoch": best_epoch,
            "best_val_loss": round(best_val_loss, 6),
            "val_legit_median": round(val_separation["legit_median_score"], 5),
            "val_fraud_median": round(val_separation["fraud_median_score"], 5),
            "val_legit_p95": round(val_separation["legit_p95_score"], 5),
            "val_fraud_p95": round(val_separation["fraud_p95_score"], 5),
            "val_pr_auc": round(val_metrics["pr_auc"], 5),
            "test_pr_auc": round(test_metrics["pr_auc"], 5),
            "test_roc_auc": round(test_metrics["roc_auc"], 5),
            "single_row_cpu_ms": single_row_cpu_ms,
            "train_seconds": train_seconds,
        },
    )

    print(
        "\n" + "=" * 72
        + f"\nFraudShield AI — {AUTOENCODER_MODEL_NAME} ({dataset}) [{device}]"
        + f"\nTrain time: {train_seconds:.2f}s (best epoch {best_epoch}/{epochs_trained}) | "
        + f"CPU single-row: {single_row_cpu_ms:.4f} ms"
        + "\n" + "=" * 72
        + f"\nVal Anomaly Score Separation (MSE):"
        + f"\n  target==0 -> median={val_separation['legit_median_score']:.5f}, "
        + f"p95={val_separation['legit_p95_score']:.5f}"
        + f"\n  target==1 -> median={val_separation['fraud_median_score']:.5f}, "
        + f"p95={val_separation['fraud_p95_score']:.5f}"
        + "\n" + "-" * 72
        + f"\n{'Metric':<26} | {'Validation':>18} | {'Test (Untouched)':>18}"
        + "\n" + "-" * 72
        + f"\n{'PR-AUC (AP)':<26} | {val_metrics['pr_auc']:>18.5f} | {test_metrics['pr_auc']:>18.5f}"
        + f"\n{'ROC-AUC':<26} | {val_metrics['roc_auc']:>18.5f} | {test_metrics['roc_auc']:>18.5f}"
        + f"\n{'Precision@50':<26} | {val_metrics['precision_at_50']:>18.4f} | {test_metrics['precision_at_50']:>18.4f}"
        + f"\n{'Precision@100':<26} | {val_metrics['precision_at_100']:>18.4f} | {test_metrics['precision_at_100']:>18.4f}"
        + f"\n{'Precision@500':<26} | {val_metrics['precision_at_500']:>18.4f} | {test_metrics['precision_at_500']:>18.4f}"
        + f"\n{'Recall @ 1% FPR':<26} | {val_metrics['recall_at_fpr_1pct']:>18.5f} | {test_metrics['recall_at_fpr_1pct']:>18.5f}"
        + "\n" + "=" * 72
    )

    return AutoencoderRunResult(
        dataset=dataset,
        checkpoint_path=checkpoint_path,
        hybrid_schema_path=hybrid_schema_path,
        train_hybrid_path=train_hybrid_path,
        val_hybrid_path=val_hybrid_path,
        test_hybrid_path=test_hybrid_path,
        benchmark_path=benchmark_path,
        device_used=str(device),
        epochs_trained=epochs_trained,
        best_epoch=best_epoch,
        best_val_loss=best_val_loss,
        val_separation=val_separation,
        val_metrics=val_metrics,
        test_metrics=test_metrics,
        train_seconds=train_seconds,
        single_row_cpu_ms=single_row_cpu_ms,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for `python -m src.models.autoencoder`."""
    parser = argparse.ArgumentParser(
        prog="python -m src.models.autoencoder",
        description="FraudShield AI Day 03 Unsupervised Tabular PyTorch Autoencoder.",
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
        help="Run on a fast chronological subsample (60k train / 15k val / 15k test).",
    )
    parser.add_argument("--epochs", type=int, default=25, help="Maximum training epochs.")
    parser.add_argument("--batch-size", type=int, default=4096, help="Mini-batch size.")
    parser.add_argument("--patience", type=int, default=4, help="Early-stopping patience.")
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for `python -m src.models.autoencoder`."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    settings = get_settings()
    dataset: DatasetName = args.dataset or settings.PRIMARY_DATASET
    train_autoencoder(
        dataset=dataset,
        sample=bool(args.sample),
        epochs=int(args.epochs),
        batch_size=int(args.batch_size),
        patience=int(args.patience),
        settings=settings,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
