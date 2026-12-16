"""Day 08 Web UI serving & sharp-square styling verification tests."""

from __future__ import annotations

from fastapi.testclient import TestClient

from tests.test_day06_api import api_client  # noqa: F401
from tests.test_day04_ensemble import day04_fixture_env  # noqa: F401


def test_web_ui_served_at_root(api_client: TestClient) -> None:  # noqa: F811
    res = api_client.get("/")
    assert res.status_code == 200
    assert "text/html" in res.headers["content-type"]
    html = res.text
    assert "FraudShield AI" in html
    assert "border-radius: 0px !important" in html
    assert 'id="f-mlat" type="number" step="any"' in html
    assert "ULB (284K)" in html
    assert "/reports/export.csv" in html
    assert "api-status" not in html
    assert "GEMINI AI FRAUD COPILOT" not in html
    assert '<section class="kpi-grid">' not in html
    for endpoint in ("/score", "/alerts", "/analytics/summary", "/demo-samples"):
        assert endpoint in html


def test_export_csv_report(api_client: TestClient) -> None:  # noqa: F811
    res = api_client.get("/reports/export.csv")
    assert res.status_code == 200
    assert "text/csv" in res.headers["content-type"]
    assert "transaction_id,created_at,account_id" in res.text


def test_analytics_summary_includes_model_benchmark(api_client: TestClient) -> None:  # noqa: F811
    res = api_client.get("/analytics/summary")
    assert res.status_code == 200
    body = res.json()
    assert "model_benchmark" in body
    assert body["model_benchmark"] is not None
