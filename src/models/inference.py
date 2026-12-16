"""Unified low-latency production fraud scoring engine (`FraudEnsembleScorer`).

Connects:
  Day 02 `OnlineFeatureTransformer` (<0.2 ms pure-Python feature computation)
    -> Day 03 `AutoencoderScorer` (<0.7 ms CPU PyTorch anomaly scoring)
    -> Day 04 LightGBM + XGBoost + CatBoost single-thread inference + validation-fitted
       probability calibrators + PR-AUC optimal ensemble blend (~1-10 ms total on CPU).
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import catboost as cb
import joblib
import lightgbm as lgb
import numpy as np
import xgboost as xgb
from numpy.typing import NDArray
from sklearn.isotonic import IsotonicRegression

from src.config import DatasetName, Settings, get_logger, get_settings
from src.features.online_transformer import OnlineFeatureTransformer, RecentHistoryStore
from src.models.autoencoder import AutoencoderScorer
from src.models.ensemble import PlattCalibrator
from src.models.explainer import FraudShapExplainer
from src.models.threshold_optimizer import apply_decision_policy

logger = get_logger(__name__)


def _build_fast_scalar_calibrator(
    method: str,
    calibrator: Any,
    iso_knots: dict[str, list[float]] | None,
    platt_info: dict[str, float] | None,
) -> Callable[[float], float]:
    """Compile a zero-overhead scalar calibration closure matching sklearn to machine precision."""
    if method == "isotonic":
        if iso_knots is not None:
            xs = np.asarray(iso_knots["x"], dtype=np.float64)
            ys = np.asarray(iso_knots["y"], dtype=np.float64)
        elif isinstance(calibrator, IsotonicRegression):
            xs = np.asarray(calibrator.X_thresholds_, dtype=np.float64)
            ys = np.asarray(calibrator.y_thresholds_, dtype=np.float64)
        else:
            return lambda p: float(np.clip(calibrator.predict([p])[0], 0.0, 1.0))

        def _cal_iso(p: float) -> float:
            val = float(np.interp(float(p), xs, ys))
            return min(1.0, max(0.0, val))

        return _cal_iso

    if method == "platt":
        if platt_info is not None:
            coef = float(platt_info["coef"])
            intercept = float(platt_info["intercept"])
            eps = float(platt_info.get("eps", 1e-6))
        elif isinstance(calibrator, PlattCalibrator):
            coef = calibrator.coef_
            intercept = calibrator.intercept_
            eps = calibrator.eps
        else:
            return lambda p: float(np.clip(calibrator.predict([p])[0], 0.0, 1.0))

        def _cal_platt(p: float) -> float:
            clipped = min(1.0 - eps, max(eps, float(p)))
            logit = math.log(clipped / (1.0 - clipped))
            z = min(60.0, max(-60.0, coef * logit + intercept))
            return 1.0 / (1.0 + math.exp(-z))

        return _cal_platt

    return lambda p: float(np.clip(calibrator.predict([p])[0], 0.0, 1.0))


class FraudEnsembleScorer:
    """Production single-transaction and feature-dict scorer with single-threaded CPU fast paths."""

    def __init__(
        self,
        *,
        dataset: DatasetName,
        model_dir: Path,
        feature_transformer: OnlineFeatureTransformer,
        autoencoder_scorer: AutoencoderScorer,
        lgbm_booster: lgb.Booster,
        xgb_booster: xgb.Booster,
        xgb_end_iteration: int | None,
        catboost_model: cb.CatBoostClassifier,
        weights: dict[str, float],
        calibration_methods: dict[str, str],
        scalar_calibrators: dict[str, Callable[[float], float]],
        threshold: float,
        feature_names: tuple[str, ...],
        numeric_features: tuple[str, ...],
        categorical_features: tuple[str, ...],
        categorical_vocab: dict[str, dict[str, int]],
        unknown_category_code: int,
        imputation_fallbacks: dict[str, float],
    ) -> None:
        self.dataset = dataset
        self.model_dir = model_dir
        self.feature_transformer = feature_transformer
        self.autoencoder_scorer = autoencoder_scorer
        self.lgbm_booster = lgbm_booster
        self.xgb_booster = xgb_booster
        self.xgb_end_iteration = xgb_end_iteration
        self.catboost_model = catboost_model
        self.weights = weights
        self.calibration_methods = calibration_methods
        self.scalar_calibrators = scalar_calibrators
        self.threshold = float(threshold)
        self.feature_names = feature_names
        self.numeric_features = numeric_features
        self.categorical_features = categorical_features
        self.categorical_vocab = categorical_vocab
        self.unknown_category_code = int(unknown_category_code)
        self.imputation_fallbacks = imputation_fallbacks
        self._categorical_set = frozenset(categorical_features)
        self.decision_policy: dict[str, Any] = {
            "thresholds": {"review_threshold": self.threshold, "block_threshold": self.threshold}
        }
        self.explainer: FraudShapExplainer | None = None

    @classmethod
    def load(
        cls,
        model_dir: Path | str,
        *,
        dataset: DatasetName | None = None,
        settings: Settings | None = None,
        history_store: RecentHistoryStore | None = None,
    ) -> FraudEnsembleScorer:
        """Load Day 02 transformer, Day 03 autoencoder, and Day 04 calibrated ensemble once."""
        resolved_dir = Path(model_dir).resolve()
        config_path = resolved_dir / "ensemble_config.joblib"
        if not config_path.exists():
            raise FileNotFoundError(
                f"Ensemble configuration not found: {config_path}. "
                f"Run `python -m src.models.ensemble` first."
            )

        bundle: dict[str, Any] = joblib.load(config_path)
        ds: DatasetName = dataset or bundle.get("dataset", resolved_dir.name)  # type: ignore[assignment]

        # Locate sibling artifacts/features directory automatically when running in isolated tmp_path
        inferred_features_dir = resolved_dir.parent.parent / "features"
        schema_override = inferred_features_dir / f"{ds}_feature_schema.json"
        state_parquet_override = inferred_features_dir / f"{ds}_feature_state.parquet"
        state_json_override = inferred_features_dir / f"{ds}_feature_state.json"

        cfg = settings or get_settings()
        feature_transformer = OnlineFeatureTransformer(
            dataset=ds,
            settings=cfg,
            schema_path=schema_override if schema_override.exists() else None,
            state_path=(
                state_parquet_override
                if state_parquet_override.exists()
                else (state_json_override if state_json_override.exists() else None)
            ),
            history_store=history_store,
        )

        ae_path = resolved_dir / "autoencoder.pt"
        autoencoder_scorer = AutoencoderScorer.load(ae_path, device="cpu")

        lgbm_path = resolved_dir / "lgbm_hybrid.txt"
        xgb_path = resolved_dir / "xgb_hybrid.ubj"
        cb_path = resolved_dir / "catboost_hybrid.cbm"
        for p in (lgbm_path, xgb_path, cb_path):
            if not p.exists():
                raise FileNotFoundError(f"Missing native booster artifact: {p}")

        lgbm_booster = lgb.Booster(model_file=str(lgbm_path))

        xgb_booster = xgb.Booster()
        xgb_booster.load_model(str(xgb_path))
        xgb_booster.set_param({"nthread": 1})
        best_iter_attr = xgb_booster.attr("best_iteration")
        xgb_end_iter = (int(best_iter_attr) + 1) if best_iter_attr is not None else None

        catboost_model = cb.CatBoostClassifier()
        catboost_model.load_model(str(cb_path))

        methods: dict[str, str] = dict(bundle["calibration_methods"])
        calibrators: dict[str, Any] = dict(bundle["calibrators"])
        iso_knots: dict[str, dict[str, list[float]]] = dict(bundle.get("isotonic_knots", {}))
        platt_params: dict[str, dict[str, float]] = dict(bundle.get("platt_params", {}))

        scalar_cals = {
            key: _build_fast_scalar_calibrator(
                methods[key],
                calibrators[key],
                iso_knots.get(key),
                platt_params.get(key),
            )
            for key in ("lgbm", "xgb", "catboost")
        }

        fallbacks = dict(feature_transformer.imputation_medians)
        fallbacks.setdefault("ae_anomaly_score", autoencoder_scorer.train_err_mean)
        fallbacks.setdefault("ae_anomaly_zscore", 0.0)

        scorer = cls(
            dataset=ds,
            model_dir=resolved_dir,
            feature_transformer=feature_transformer,
            autoencoder_scorer=autoencoder_scorer,
            lgbm_booster=lgbm_booster,
            xgb_booster=xgb_booster,
            xgb_end_iteration=xgb_end_iter,
            catboost_model=catboost_model,
            weights={k: float(v) for k, v in bundle["weights"].items()},
            calibration_methods=methods,
            scalar_calibrators=scalar_cals,
            threshold=float(bundle["threshold"]),
            feature_names=tuple(str(c) for c in bundle["feature_names"]),
            numeric_features=tuple(str(c) for c in bundle["numeric_features"]),
            categorical_features=tuple(str(c) for c in bundle["categorical_features"]),
            categorical_vocab={
                str(col): {str(k): int(v) for k, v in mapping.items()}
                for col, mapping in bundle["categorical_vocab"].items()
            },
            unknown_category_code=int(bundle.get("unknown_category_code", 0)),
            imputation_fallbacks=fallbacks,
        )

        policy_path = resolved_dir / "decision_policy.json"
        if policy_path.exists():
            import json

            scorer.decision_policy = json.loads(policy_path.read_text(encoding="utf-8"))
        else:
            logger.warning(
                "decision_policy.json missing; using ensemble threshold for review and block",
                extra={"path": str(policy_path)},
            )
        scorer.explainer = FraudShapExplainer.from_lgbm(lgbm_booster, list(scorer.feature_names))

        # Warm up single-row C++ execution paths once at load time
        dummy = np.zeros((1, len(scorer.feature_names)), dtype=np.float32)
        _ = scorer._predict_raw_boosters(dummy)
        _ = scorer.explainer.explain_single(dummy)

        logger.info(
            "Loaded FraudEnsembleScorer ready for low-latency serving",
            extra={
                "dataset": ds,
                "model_dir": str(resolved_dir),
                "weights": scorer.weights,
                "calibration_methods": scorer.calibration_methods,
                "threshold": round(scorer.threshold, 6),
            },
        )
        return scorer

    def _encode_feature_vector(
        self,
        feature_dict: dict[str, Any],
        ae_score: float,
        ae_zscore: float,
    ) -> NDArray[np.float32]:
        """Pack dictionary features + AE scores into a `(1, D)` contiguous `np.float32` row."""
        row = np.empty((1, len(self.feature_names)), dtype=np.float32)
        cat_set = self._categorical_set
        vocab = self.categorical_vocab
        unk = float(self.unknown_category_code)
        fallbacks = self.imputation_fallbacks

        for idx, col in enumerate(self.feature_names):
            if col == "ae_anomaly_score":
                row[0, idx] = np.float32(ae_score)
                continue
            if col == "ae_anomaly_zscore":
                row[0, idx] = np.float32(ae_zscore)
                continue
            if col in cat_set:
                raw_cat = feature_dict.get(col)
                key = str(raw_cat).strip() if (raw_cat is not None and not isinstance(raw_cat, bool)) else ""
                row[0, idx] = np.float32(vocab.get(col, {}).get(key, unk))
                continue

            raw_val = feature_dict.get(col)
            if raw_val is None or isinstance(raw_val, bool):
                row[0, idx] = np.float32(fallbacks.get(col, 0.0))
            else:
                try:
                    fval = float(raw_val)
                    row[0, idx] = (
                        np.float32(fval) if math.isfinite(fval) else np.float32(fallbacks.get(col, 0.0))
                    )
                except (TypeError, ValueError):
                    row[0, idx] = np.float32(fallbacks.get(col, 0.0))

        return row

    def _predict_raw_boosters(self, x_row: NDArray[np.float32]) -> tuple[float, float, float]:
        """Run single-threaded LightGBM, XGBoost, and CatBoost on a `(1, D)` float32 row."""
        raw_lgbm = float(self.lgbm_booster.predict(x_row, num_threads=1)[0])

        if self.xgb_end_iteration is not None:
            raw_xgb = float(
                self.xgb_booster.inplace_predict(
                    x_row, iteration_range=(0, self.xgb_end_iteration)
                )[0]
            )
        else:
            raw_xgb = float(self.xgb_booster.inplace_predict(x_row)[0])

        raw_cat = float(self.catboost_model.predict_proba(x_row, thread_count=1)[0, 1])
        return raw_lgbm, raw_xgb, raw_cat

    def _score_feature_dict_internal(
        self,
        feature_dict: dict[str, Any],
        t_start: float,
        explain: bool = True,
    ) -> dict[str, Any]:
        """Shared scoring core used by both `predict_from_features` and `predict_raw_transaction`."""
        raw_ae = feature_dict.get("ae_anomaly_score")
        raw_ae_z = feature_dict.get("ae_anomaly_zscore")
        if (
            isinstance(raw_ae, (int, float))
            and isinstance(raw_ae_z, (int, float))
            and math.isfinite(float(raw_ae))
            and math.isfinite(float(raw_ae_z))
        ):
            ae_score = float(raw_ae)
            ae_zscore = float(raw_ae_z)
        else:
            ae_score, ae_zscore = self.autoencoder_scorer.score_single(feature_dict)

        x_row = self._encode_feature_vector(feature_dict, ae_score, ae_zscore)
        raw_lgbm, raw_xgb, raw_cat = self._predict_raw_boosters(x_row)

        cal_lgbm = self.scalar_calibrators["lgbm"](raw_lgbm)
        cal_xgb = self.scalar_calibrators["xgb"](raw_xgb)
        cal_cat = self.scalar_calibrators["catboost"](raw_cat)

        w = self.weights
        blended = (
            w["lgbm"] * cal_lgbm
            + w["xgb"] * cal_xgb
            + w["catboost"] * cal_cat
        )
        fraud_prob = min(1.0, max(0.0, float(blended)))
        latency_ms = round((time.perf_counter() - t_start) * 1000.0, 4)
        th = self.decision_policy["thresholds"]
        explanation = (
            self.explainer.explain_single(x_row, feature_dict)
            if (explain and self.explainer is not None)
            else None
        )

        return {
            "decision": apply_decision_policy(fraud_prob, self.decision_policy),
            "thresholds": {
                "review": float(th["review_threshold"]),
                "block": float(th["block_threshold"]),
            },
            "explanation": explanation,
            "fraud_prob": fraud_prob,
            "is_fraud_alert": bool(fraud_prob >= self.threshold),
            "decision_threshold": self.threshold,
            "model_scores": {
                "lgbm": cal_lgbm,
                "xgb": cal_xgb,
                "catboost": cal_cat,
            },
            "raw_model_scores": {
                "lgbm": raw_lgbm,
                "xgb": raw_xgb,
                "catboost": raw_cat,
            },
            "ae_anomaly_score": ae_score,
            "ae_anomaly_zscore": ae_zscore,
            "latency_ms": latency_ms,
        }

    def predict_from_features(
        self, feature_dict: dict[str, Any], explain: bool = True
    ) -> dict[str, Any]:
        """Score an engineered feature dictionary returning calibrated ensemble + component scores."""
        t0 = time.perf_counter()
        return self._score_feature_dict_internal(feature_dict, t_start=t0, explain=explain)

    def predict_raw_transaction(
        self,
        txn: dict[str, Any],
        user_history: list[dict[str, Any]] | None = None,
        merchant_recent_count_24h: int = 0,
        explain: bool = True,
    ) -> dict[str, Any]:
        """Score a raw live transaction end-to-end (Day 02 features -> Day 03 AE -> Day 04 ensemble)."""
        t0 = time.perf_counter()
        online_features = self.feature_transformer.transform_single(
            txn,
            user_history=user_history,
            merchant_recent_count_24h=merchant_recent_count_24h,
        )
        return self._score_feature_dict_internal(online_features, t_start=t0, explain=explain)
