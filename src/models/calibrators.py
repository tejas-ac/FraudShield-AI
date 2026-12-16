"""Picklable probability calibrators for FraudShield AI."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from sklearn.linear_model import LogisticRegression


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
