"""Tests for Day 04 (Part A): LightGBM, XGBoost, CatBoost, SMOTE ablation, and OOF predictions."""

from __future__ import annotations

import json
import math
from pathlib import Path

import catboost as cb
import lightgbm as lgb
import numpy as np
import polars as pl
import xgboost as xgb

from src.features.offline_builder import build_offline_features
from src.models.autoencoder import AUTOENCODER_MODEL_NAME, train_autoencoder
from src.models.baseline import BASELINE_MODEL_NAME, train_baseline_logreg
from src.models.train_boosters import (
    _load_hybrid_matrix_float32,
    train_boosters,
)
from tests.test_day02_features import (
    _generate_multi_account_multiday_rows,
    _make_qa_settings,
    _write_splits,
)


def test_train_boosters_end_to_end_and_smote_ablation(tmp_path: Path) -> None:
    """Verify all 3 boosters + SMOTE ablation, native reload parity, benchmark merge, and OOF preds."""
    rows = _generate_multi_account_multiday_rows(180, seed=314)
    cfg = _make_qa_settings(tmp_path)
    _write_splits(
        cfg.processed_dataset_dir("sparkov"),
        train_rows=rows[:110],
        val_rows=rows[110:145],
        test_rows=rows[145:],
    )
    build_offline_features("sparkov", settings=cfg)
    train_baseline_logreg("sparkov", settings=cfg)
    train_autoencoder("sparkov", epochs=4, batch_size=32, patience=2, settings=cfg)

    res = train_boosters(
        "sparkov",
        run_smote_ablation=True,
        n_estimators=40,
        early_stopping_rounds=10,
        settings=cfg,
    )

    expected_models = {
        "lightgbm_hybrid",
        "xgboost_hybrid",
        "catboost_hybrid",
        "lightgbm_smote_ablation",
    }
    assert set(res.models.keys()) == expected_models
    assert res.contract_path.exists()
    assert res.oof_preds_path.exists()
    assert res.benchmark_path.exists()

    # Verify native saved artifacts exist and reload cleanly for matching inference
    contract = json.loads(res.contract_path.read_text(encoding="utf-8"))
    x_test, y_test, _, _, _ = _load_hybrid_matrix_float32(
        cfg.features_dataset_dir("sparkov") / "test_hybrid.parquet",
        contract["numeric_features"],
        contract["categorical_features"],
        contract["categorical_vocab"],
    )

    oof_df = pl.read_parquet(res.oof_preds_path)
    assert oof_df.height == 70  # 35 val + 35 test
    assert set(oof_df["split"].unique().to_list()) == {"val", "test"}
    test_oof = oof_df.filter(pl.col("split") == "test")

    lgb_model = lgb.Booster(model_file=str(res.models["lightgbm_hybrid"].artifact_path))
    lgb_preds = lgb_model.predict(x_test)
    assert np.allclose(lgb_preds, test_oof["prob_lightgbm_hybrid"].to_numpy(), atol=1e-6)

    xgb_model = xgb.XGBClassifier()
    xgb_model.load_model(str(res.models["xgboost_hybrid"].artifact_path))
    xgb_preds = xgb_model.predict_proba(x_test)[:, 1]
    assert np.allclose(xgb_preds, test_oof["prob_xgboost_hybrid"].to_numpy(), atol=1e-6)

    cb_model = cb.CatBoostClassifier()
    cb_model.load_model(str(res.models["catboost_hybrid"].artifact_path))
    cb_preds = cb_model.predict_proba(x_test)[:, 1]
    assert np.allclose(cb_preds, test_oof["prob_catboost_hybrid"].to_numpy(), atol=1e-6)

    # Verify unseen categorical values map cleanly to unknown_code = 0
    assert contract["unknown_category_code"] == 0
    assert "category" in contract["categorical_vocab"]

    # Verify benchmark JSON preserved Day 03 models AND logged all Day 04 models with FP/FN
    bench = json.loads(res.benchmark_path.read_text(encoding="utf-8"))
    for prior_model in (BASELINE_MODEL_NAME, AUTOENCODER_MODEL_NAME):
        assert prior_model in bench["models"]
    for m_name in expected_models:
        assert m_name in bench["models"]
        tm = bench["models"][m_name]["test_metrics"]
        assert "FP" in tm and "FN" in tm
        assert "precision_at_50" in tm
        assert "recall_at_fpr_1pct" in tm
        assert math.isfinite(tm["pr_auc"])
        assert len(y_test) == tm["support"]
