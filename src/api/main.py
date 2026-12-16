"""FastAPI application for FraudShield AI real-time scoring, alerts, and analytics."""

from __future__ import annotations

import csv
import io
import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, StreamingResponse
from sqlalchemy.orm import Session

from src.api.schemas import (
    AlertItemResponse,
    CopilotExplainRequest,
    CopilotExplainResponse,
    ReviewDecisionRequest,
    ScoreTransactionRequest,
    ScoreTransactionResponse,
)
from src.config import DatasetName, Settings, get_logger, get_settings
from src.copilot.gemini_copilot import FraudCopilot
from src.db.database import get_db, init_db
from src.db.models import AlertReview, TransactionRecord
from src.models.inference import FraudEnsembleScorer

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize database tables and load available FraudEnsembleScorers once at startup."""
    cfg: Settings = getattr(app.state, "settings", None) or get_settings()
    app.state.settings = cfg
    if getattr(app.state, "db_session_factory", None) is None:
        init_db()
    scorers: dict[str, FraudEnsembleScorer] = dict(getattr(app.state, "scorers", None) or {})
    if getattr(app.state, "scorer", None) is not None:
        scorers.setdefault(cfg.PRIMARY_DATASET, app.state.scorer)
    for ds in ("sparkov", "ulb"):
        if ds not in scorers:
            model_dir = cfg.model_dataset_dir(ds)
            if (model_dir / "ensemble_config.joblib").exists():
                scorers[ds] = FraudEnsembleScorer.load(model_dir, dataset=ds, settings=cfg)
    app.state.scorers = scorers
    if cfg.PRIMARY_DATASET in scorers:
        app.state.scorer = scorers[cfg.PRIMARY_DATASET]
    logger.info(
        "FraudShield AI API ready",
        extra={"dataset": cfg.PRIMARY_DATASET, "loaded_datasets": sorted(scorers)},
    )
    yield


app = FastAPI(title="FraudShield AI", version="0.1.0", lifespan=lifespan)


def _get_scorer(request: Request, dataset: DatasetName | None = None) -> FraudEnsembleScorer:
    cfg: Settings = getattr(request.app.state, "settings", None) or get_settings()
    ds = dataset or cfg.PRIMARY_DATASET
    scorers: dict[str, FraudEnsembleScorer] = getattr(request.app.state, "scorers", None) or {}
    if ds in scorers:
        return scorers[ds]
    scorer = getattr(request.app.state, "scorer", None)
    if scorer is not None and (dataset is None or getattr(scorer, "dataset", None) == ds):
        return scorer
    raise HTTPException(status_code=503, detail=f"Model scorer for dataset {ds!r} is not loaded.")


def _get_db_session(request: Request):
    factory = getattr(request.app.state, "db_session_factory", None)
    if factory is not None:
        db = factory()
        try:
            yield db
        finally:
            db.close()
    else:
        yield from get_db()


@app.get("/", include_in_schema=False)
def web_ui() -> FileResponse:
    index_path = Path(__file__).resolve().parent.parent / "web" / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Web UI index.html not found.")
    return FileResponse(index_path)


@app.get("/health")
def health(request: Request) -> dict[str, Any]:
    cfg: Settings = getattr(request.app.state, "settings", None) or get_settings()
    scorers = getattr(request.app.state, "scorers", None) or {}
    scorer = getattr(request.app.state, "scorer", None)
    available = sorted(scorers.keys()) if scorers else ([cfg.PRIMARY_DATASET] if scorer is not None else [])
    return {
        "status": "ok",
        "dataset": cfg.PRIMARY_DATASET,
        "available_datasets": available,
        "model_loaded": bool(available),
    }


@app.post("/score", response_model=ScoreTransactionResponse)
def score_transaction(
    payload: ScoreTransactionRequest,
    request: Request,
    dataset: DatasetName | None = Query(None),
    db: Session = Depends(_get_db_session),
) -> ScoreTransactionResponse:
    cfg: Settings = getattr(request.app.state, "settings", None) or get_settings()
    ds: DatasetName = dataset or payload.dataset or cfg.PRIMARY_DATASET
    scorer = _get_scorer(request, ds)
    txn_dict = payload.model_dump(exclude={"dataset", "user_history", "merchant_recent_count_24h", "explain"})
    result = scorer.predict_raw_transaction(
        txn_dict,
        user_history=payload.user_history,
        merchant_recent_count_24h=payload.merchant_recent_count_24h,
        explain=payload.explain,
    )

    expl_json = json.dumps(result["explanation"]) if result["explanation"] is not None else None
    record = TransactionRecord(
        account_id="ulb_anon" if ds == "ulb" else payload.account_id,
        merchant="ULB Transaction" if ds == "ulb" else payload.merchant,
        category="ulb_anonymized" if ds == "ulb" else payload.category,
        amount=float(payload.amount),
        unix_time=int(payload.unix_time),
        fraud_prob=float(result["fraud_prob"]),
        decision=str(result["decision"]),
        ae_anomaly_score=float(result["ae_anomaly_score"]),
        latency_ms=float(result["latency_ms"]),
        explanation_json=expl_json,
    )
    db.add(record)
    db.flush()

    if record.decision in {"REVIEW", "BLOCK"}:
        db.add(AlertReview(transaction_id=record.id, status="PENDING"))

    db.commit()
    db.refresh(record)

    return ScoreTransactionResponse(
        transaction_id=record.id,
        fraud_prob=result["fraud_prob"],
        decision=result["decision"],
        thresholds=result["thresholds"],
        model_scores=result["model_scores"],
        ae_anomaly_score=result["ae_anomaly_score"],
        ae_anomaly_zscore=result["ae_anomaly_zscore"],
        latency_ms=result["latency_ms"],
        explanation=result["explanation"],
    )


@app.get("/alerts", response_model=list[AlertItemResponse])
def list_alerts(
    status: str | None = Query("PENDING"),
    limit: int = Query(50, ge=1, le=500),
    db: Session = Depends(_get_db_session),
) -> list[AlertItemResponse]:
    q = db.query(AlertReview).join(TransactionRecord)
    if status:
        q = q.filter(AlertReview.status == status)
    rows = q.order_by(AlertReview.id.desc()).limit(limit).all()
    out: list[AlertItemResponse] = []
    for alert in rows:
        txn = alert.transaction
        out.append(
            AlertItemResponse(
                alert_id=alert.id,
                transaction_id=txn.id,
                status=alert.status,
                analyst_note=alert.analyst_note,
                updated_at=alert.updated_at,
                account_id=txn.account_id,
                merchant=txn.merchant,
                category=txn.category,
                amount=txn.amount,
                unix_time=txn.unix_time,
                fraud_prob=txn.fraud_prob,
                decision=txn.decision,
                explanation=json.loads(txn.explanation_json) if txn.explanation_json else None,
            )
        )
    return out


@app.post("/alerts/{transaction_id}/review")
def review_alert(
    transaction_id: int,
    body: ReviewDecisionRequest,
    db: Session = Depends(_get_db_session),
) -> dict[str, Any]:
    alert = db.query(AlertReview).filter(AlertReview.transaction_id == transaction_id).first()
    if alert is None:
        raise HTTPException(status_code=404, detail=f"Alert for transaction {transaction_id} not found.")
    alert.status = body.status
    alert.analyst_note = body.analyst_note
    db.commit()
    db.refresh(alert)
    return {
        "transaction_id": transaction_id,
        "status": alert.status,
        "analyst_note": alert.analyst_note,
        "updated_at": alert.updated_at.isoformat(),
    }


def _read_json_if_exists(path: Path) -> Any:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


@app.get("/analytics/summary")
def analytics_summary(request: Request, dataset: DatasetName | None = Query(None)) -> dict[str, Any]:
    cfg: Settings = getattr(request.app.state, "settings", None) or get_settings()
    ds: DatasetName = dataset or cfg.PRIMARY_DATASET
    mdir = cfg.model_dataset_dir(ds)
    return {
        "dataset": ds,
        "decision_policy": _read_json_if_exists(mdir / "decision_policy.json"),
        "threshold_curve": _read_json_if_exists(mdir / "threshold_curve.json"),
        "global_shap_importance": _read_json_if_exists(mdir / "global_shap_importance.json"),
        "drift_baseline": _read_json_if_exists(cfg.REPORTS_DIR / f"drift_baseline_{ds}.json"),
        "model_benchmark": _read_json_if_exists(cfg.REPORTS_DIR / f"model_benchmark_{ds}.json"),
    }


@app.get("/demo-samples")
def demo_samples(request: Request, dataset: DatasetName | None = Query(None)) -> Any:
    cfg: Settings = getattr(request.app.state, "settings", None) or get_settings()
    ds: DatasetName = dataset or cfg.PRIMARY_DATASET
    filename = "demo_samples.json" if ds == "sparkov" else f"demo_samples_{ds}.json"
    path = cfg.ARTIFACTS_DIR / filename
    data = _read_json_if_exists(path)
    if data is None:
        raise HTTPException(status_code=404, detail=f"{filename} not found.")
    return data


@app.get("/reports/export.csv")
def export_csv_report(db: Session = Depends(_get_db_session)) -> StreamingResponse:
    """Export scored transaction history and analyst review statuses as a clean CSV report."""
    rows = db.query(TransactionRecord).order_by(TransactionRecord.id.desc()).all()
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "transaction_id",
            "created_at",
            "account_id",
            "merchant",
            "category",
            "amount",
            "unix_time",
            "fraud_prob",
            "decision",
            "ae_anomaly_score",
            "latency_ms",
            "review_status",
            "analyst_note",
        ]
    )
    for r in rows:
        alert = r.alert
        writer.writerow(
            [
                r.id,
                r.created_at.isoformat() if r.created_at else "",
                r.account_id,
                r.merchant,
                r.category,
                f"{r.amount:.2f}",
                r.unix_time,
                f"{r.fraud_prob:.6f}",
                r.decision,
                f"{r.ae_anomaly_score:.6f}",
                f"{r.latency_ms:.3f}",
                alert.status if alert else "AUTO_APPROVED",
                (alert.analyst_note or "") if alert else "",
            ]
        )
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=fraudshield_audit_report.csv"},
    )


@app.post("/copilot/explain", response_model=CopilotExplainResponse)
def copilot_explain(
    body: CopilotExplainRequest,
    request: Request,
    db: Session = Depends(_get_db_session),
) -> CopilotExplainResponse:
    cfg: Settings = getattr(request.app.state, "settings", None) or get_settings()
    copilot: FraudCopilot = getattr(request.app.state, "copilot", None) or FraudCopilot(settings=cfg)

    if body.transaction_id is not None:
        rec = db.query(TransactionRecord).filter(TransactionRecord.id == body.transaction_id).first()
        if rec is None:
            raise HTTPException(status_code=404, detail=f"Transaction {body.transaction_id} not found.")
        txn = {
            "amount": rec.amount,
            "merchant": rec.merchant,
            "category": rec.category,
        }
        scoring = {
            "decision": rec.decision,
            "fraud_prob": rec.fraud_prob,
            "ae_anomaly_zscore": 0.0,
            "explanation": json.loads(rec.explanation_json) if rec.explanation_json else None,
        }
    elif body.transaction is not None and body.scoring_result is not None:
        txn = body.transaction
        scoring = body.scoring_result
    else:
        raise HTTPException(
            status_code=422,
            detail="Provide either transaction_id or both transaction and scoring_result.",
        )

    return CopilotExplainResponse(**copilot.summarize_case(txn, scoring))
