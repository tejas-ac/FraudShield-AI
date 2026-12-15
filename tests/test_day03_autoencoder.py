"""Tests for Day 03 (Part B): unsupervised PyTorch autoencoder, hybrid schema, parity, and <5ms CPU SLA."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

from src.features.offline_builder import build_offline_features
from src.models.autoencoder import (
    AUTOENCODER_MODEL_NAME,
    AutoencoderScorer,
    TabularAutoencoder,
    train_autoencoder,
)
from src.models.baseline import BASELINE_MODEL_NAME, train_baseline_logreg
from tests.test_day02_features import (
    _generate_multi_account_multiday_rows,
    _make_qa_settings,
    _write_splits,
)


def test_autoencoder_architecture_and_shapes() -> None:
    """Verify TabularAutoencoder bottleneck shape and reconstruction pass."""
    model = TabularAutoencoder(input_dim=42, hidden_dims=(64, 32), latent_dim=16, dropout=0.1)
    model.eval()
    x = torch.randn(8, 42, dtype=torch.float32)
    with torch.no_grad():
        z = model.encode(x)
        recon = model(x)
    assert z.shape == (8, 16)
    assert recon.shape == (8, 42)
    assert torch.all(torch.isfinite(recon))


def test_autoencoder_end_to_end_hybrid_parity_and_sub5ms_cpu(tmp_path: Path) -> None:
    """Verify unsupervised training, non-destructive benchmark merge, hybrid Parquet parity, and <5ms SLA."""
    rows = _generate_multi_account_multiday_rows(160, seed=77)
    cfg = _make_qa_settings(tmp_path)
    _write_splits(
        cfg.processed_dataset_dir("sparkov"),
        train_rows=rows[:100],
        val_rows=rows[100:130],
        test_rows=rows[130:],
    )
    build_offline_features("sparkov", settings=cfg)

    # Run baseline first to confirm benchmark JSON merges cleanly without overwriting
    train_baseline_logreg("sparkov", settings=cfg)

    res = train_autoencoder(
        "sparkov",
        epochs=6,
        batch_size=32,
        patience=3,
        settings=cfg,
    )

    assert res.checkpoint_path.exists()
    assert res.hybrid_schema_path.exists()
    assert res.train_hybrid_path.exists()
    assert res.val_hybrid_path.exists()
    assert res.test_hybrid_path.exists()

    # Check updated hybrid schema JSON
    hybrid_schema = json.loads(res.hybrid_schema_path.read_text(encoding="utf-8"))
    assert hybrid_schema["feature_count"] == 47
    assert hybrid_schema["numeric_features"][-2:] == ["ae_anomaly_score", "ae_anomaly_zscore"]

    # Check non-destructive benchmark merge
    bench = json.loads(res.benchmark_path.read_text(encoding="utf-8"))
    assert BASELINE_MODEL_NAME in bench["models"]
    assert AUTOENCODER_MODEL_NAME in bench["models"]
    ae_meta = bench["models"][AUTOENCODER_MODEL_NAME]["metadata"]
    assert ae_meta["unsupervised_protocol"] == "trained_and_early_stopped_on_target_eq_0_only"
    assert "val_separation" in ae_meta

    # Verify train/val/test hybrid Parquets have zero NaNs/Nulls/Infs in new AE columns
    for p in (res.train_hybrid_path, res.val_hybrid_path, res.test_hybrid_path):
        df_h = pl.read_parquet(p)
        for col in ("ae_anomaly_score", "ae_anomaly_zscore"):
            assert col in df_h.columns
            assert df_h[col].null_count() == 0
            assert df_h[col].is_nan().sum() == 0
            assert df_h[col].is_infinite().sum() == 0

    # Verify offline-vs-online AutoencoderScorer parity on test_hybrid.parquet
    scorer = AutoencoderScorer.load(res.checkpoint_path, device="cpu")
    df_test = pl.read_parquet(res.test_hybrid_path)
    base_num_cols = [
        c for c in hybrid_schema["numeric_features"] if c not in ("ae_anomaly_score", "ae_anomaly_zscore")
    ]
    sample_dicts = df_test.select(base_num_cols).to_dicts()

    for idx, d in enumerate(sample_dicts):
        s_online, z_online = scorer.score_single(d)
        s_off = float(df_test["ae_anomaly_score"][idx])
        z_off = float(df_test["ae_anomaly_zscore"][idx])
        assert math.isclose(s_online, s_off, rel_tol=1e-4, abs_tol=1e-4)
        assert math.isclose(z_online, z_off, rel_tol=1e-4, abs_tol=1e-4)

    # Verify resilience when input fields are missing or NaN
    s_nan, z_nan = scorer.score_single({"amount": float("nan"), "unknown_col": 999.0})
    assert math.isfinite(s_nan) and s_nan >= 0.0
    assert math.isfinite(z_nan)

    # Verify CPU single-row latency < 5.0 ms across 100 calls
    t0 = time.perf_counter()
    for i in range(100):
        scorer.score_single(sample_dicts[i % len(sample_dicts)])
    avg_ms = ((time.perf_counter() - t0) * 1000.0) / 100.0
    assert avg_ms < 5.0, f"AutoencoderScorer CPU latency {avg_ms:.3f} ms >= 5.0 ms SLA"
    assert res.single_row_cpu_ms < 5.0
