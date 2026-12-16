"""Day 06 API & database integration tests."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from src.api.main import app
from src.db.database import init_db
from tests.test_day04_ensemble import day04_fixture_env  # noqa: F401


@pytest.fixture()
def api_client(day04_fixture_env: dict[str, Any], tmp_path: Path) -> TestClient:  # noqa: F811
    db_file = tmp_path / "test_fraudshield.db"
    engine = create_engine(f"sqlite:///{db_file}", connect_args={"check_same_thread": False}, future=True)
    init_db(engine)
    session_factory = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)

    app.state.settings = day04_fixture_env["cfg"]
    app.state.scorer = day04_fixture_env["scorer"]
    app.state.scorers = {"sparkov": day04_fixture_env["scorer"]}
    app.state.db_session_factory = session_factory
    with TestClient(app) as client:
        yield client


def test_health_endpoint(api_client: TestClient) -> None:
    res = api_client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True


def test_score_and_alert_review_flow(api_client: TestClient, day04_fixture_env: dict[str, Any]) -> None:  # noqa: F811
    raw = dict(day04_fixture_env["test_rows"][0])
    payload = {
        "account_id": str(raw["account_id"]),
        "merchant": str(raw["merchant"]),
        "category": str(raw["category"]),
        "amount": float(raw["amount"]),
        "unix_time": int(raw["unix_time"]),
        "lat": float(raw["lat"]),
        "long": float(raw["long"]),
        "merch_lat": float(raw["merch_lat"]),
        "merch_long": float(raw["merch_long"]),
        "city_pop": int(raw["city_pop"]),
        "dob": str(raw["dob"]),
        "gender": str(raw["gender"]),
        "state": str(raw["state"]),
        "zip": str(raw["zip"]),
        "explain": True,
    }
    res = api_client.post("/score", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert data["transaction_id"] >= 1
    assert 0.0 <= data["fraud_prob"] <= 1.0
    assert data["decision"] in {"APPROVE", "REVIEW", "BLOCK"}
    assert data["explanation"] is not None

    # Force a REVIEW/BLOCK alert by lowering threshold temporarily on the test scorer
    scorer = day04_fixture_env["scorer"]
    orig_policy = scorer.decision_policy
    scorer.decision_policy = {"thresholds": {"review_threshold": 0.0, "block_threshold": 0.999999}}
    try:
        res2 = api_client.post("/score", json=payload)
        assert res2.status_code == 200
        txn_id = res2.json()["transaction_id"]
        assert res2.json()["decision"] == "REVIEW"
    finally:
        scorer.decision_policy = orig_policy

    alerts = api_client.get("/alerts?status=PENDING").json()
    assert any(a["transaction_id"] == txn_id for a in alerts)

    rev = api_client.post(
        f"/alerts/{txn_id}/review",
        json={"status": "CONFIRMED_FRAUD", "analyst_note": "Verified with cardholder"},
    )
    assert rev.status_code == 200
    assert rev.json()["status"] == "CONFIRMED_FRAUD"


def test_analytics_summary_endpoint(api_client: TestClient) -> None:
    res = api_client.get("/analytics/summary")
    assert res.status_code == 200
    body = res.json()
    assert body["dataset"] == "sparkov"
