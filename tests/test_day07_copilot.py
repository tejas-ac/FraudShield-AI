"""Day 07 Gemini AI Fraud Copilot tests."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

from fastapi.testclient import TestClient

from src.api.main import app
from src.config import Settings
from src.copilot.gemini_copilot import FraudCopilot
from tests.test_day06_api import api_client  # noqa: F401
from tests.test_day04_ensemble import day04_fixture_env  # noqa: F401


def _sample_case() -> tuple[dict[str, Any], dict[str, Any]]:
    txn = {"amount": 420.50, "merchant": "fraud_TechStore", "category": "shopping_net", "state": "CA"}
    scoring = {
        "decision": "BLOCK",
        "fraud_prob": 0.94,
        "ae_anomaly_zscore": 3.8,
        "explanation": {
            "top_risk_drivers": [
                {"label": "Transaction Amount", "feature_value": 420.50, "shap_value": 2.4},
                {"label": "Autoencoder Behavioural Anomaly Score", "feature_value": 0.85, "shap_value": 1.1},
            ]
        },
    }
    return txn, scoring


def test_copilot_fallback_without_key(tmp_path) -> None:
    cfg = Settings(_env_file=None, BASE_DIR=tmp_path, GEMINI_API_KEY=None)
    copilot = FraudCopilot(settings=cfg)
    txn, scoring = _sample_case()
    out = copilot.summarize_case(txn, scoring)
    assert out["provider"] == "deterministic_fallback"
    assert "BLOCK" in out["summary"]
    assert len(out["key_factors"]) == 2
    assert out["recommended_action"]


def test_copilot_mocked_gemini_response(tmp_path) -> None:
    cfg = Settings(_env_file=None, BASE_DIR=tmp_path, GEMINI_API_KEY=None)
    copilot = FraudCopilot(settings=cfg)
    mock_payload = {
        "summary": "High-risk online purchase flagged due to elevated amount and autoencoder anomaly.",
        "recommended_action": "Block card and trigger SMS verification.",
        "key_factors": ["Transaction Amount ($420.50)", "Autoencoder Anomaly (3.8z)"],
    }
    copilot._client = SimpleNamespace(
        models=SimpleNamespace(
            generate_content=lambda **_: SimpleNamespace(text=json.dumps(mock_payload))
        )
    )
    txn, scoring = _sample_case()
    out = copilot.summarize_case(txn, scoring)
    assert out["provider"] == "gemini-2.5-flash"
    assert out["summary"] == mock_payload["summary"]


def test_copilot_api_endpoint(api_client: TestClient) -> None:  # noqa: F811
    txn, scoring = _sample_case()
    app.state.copilot = FraudCopilot(settings=Settings(_env_file=None, GEMINI_API_KEY=None))
    res = api_client.post("/copilot/explain", json={"transaction": txn, "scoring_result": scoring})
    assert res.status_code == 200
    body = res.json()
    assert body["provider"] == "deterministic_fallback"
    assert body["recommended_action"]
