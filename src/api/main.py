"""FastAPI core service, lifespan resource loader, CORS policy, and health check."""

from __future__ import annotations

import inspect
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request, Response, status
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import text
from sqlalchemy.orm import Session

from src.api.database import get_db, init_db
from src.api.schemas import DecisionThresholds, HealthResponse
from src.config import Settings, get_logger, get_settings
from src.models.inference import FraudEnsembleScorer

logger = get_logger(__name__)


def get_scorer(request: Request) -> FraudEnsembleScorer:
    """FastAPI dependency returning the pre-loaded `FraudEnsembleScorer` instance."""
    scorer: FraudEnsembleScorer | None = getattr(request.app.state, "scorer", None)
    if scorer is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="FraudEnsembleScorer is not loaded.",
        )
    return scorer


async def _resolve_scorer_for_health(request: Request) -> Any:
    """Resolve active scorer from `dependency_overrides[get_scorer]` or `app.state.scorer`."""
    override = request.app.dependency_overrides.get(get_scorer)
    if override is not None:
        try:
            sig = inspect.signature(override)
            result = override(request) if len(sig.parameters) >= 1 else override()
            if inspect.isawaitable(result):
                return await result
            return result
        except Exception:
            logger.exception("Scorer dependency override raised an error during /health check")
            return None
    return getattr(request.app.state, "scorer", None)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Initialize database tables and load `FraudEnsembleScorer` once on startup."""
    cfg: Settings = getattr(app.state, "settings", None) or get_settings()
    app.state.settings = cfg

    if get_db not in app.dependency_overrides:
        init_db()

    preinjected_scorer = getattr(app.state, "scorer", None)
    has_scorer_override = get_scorer in app.dependency_overrides
    loaded_by_lifespan = False

    if preinjected_scorer is None and not has_scorer_override:
        model_dir = cfg.model_dataset_dir(cfg.PRIMARY_DATASET)
        logger.info(
            "Loading FraudEnsembleScorer in FastAPI lifespan",
            extra={"dataset": cfg.PRIMARY_DATASET, "model_dir": str(model_dir)},
        )
        app.state.scorer = FraudEnsembleScorer.load(
            model_dir,
            dataset=cfg.PRIMARY_DATASET,
            settings=cfg,
        )
        loaded_by_lifespan = True

    try:
        yield
    finally:
        if loaded_by_lifespan:
            app.state.scorer = None


def create_app(settings_override: Settings | None = None) -> FastAPI:
    """Construct the FraudShield AI FastAPI application instance."""
    cfg = settings_override or get_settings()

    application = FastAPI(
        title="FraudShield AI API",
        description=(
            "Real-time million-row hybrid credit card fraud scoring, TreeSHAP explainability, "
            "and analyst investigation case management API."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )
    application.state.settings = cfg
    application.state.scorer = None

    application.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.allowed_origins_list(),
        allow_credentials=True,
        allow_methods=["GET", "POST", "PATCH", "OPTIONS"],
        allow_headers=["*"],
    )

    @application.get(
        "/health",
        response_model=HealthResponse,
        tags=["System"],
        summary="Check database connectivity and ML scorer + TreeSHAP readiness",
    )
    async def health_check(
        request: Request,
        response: Response,
        db: Session = Depends(get_db),
    ) -> HealthResponse:
        database_ok = False
        try:
            probe = db.execute(text("SELECT 1")).scalar()
            database_ok = probe == 1
        except Exception:
            logger.exception("Database connectivity probe failed during /health check")

        scorer = await _resolve_scorer_for_health(request)
        scorer_loaded = scorer is not None
        shap_explainer_loaded = bool(
            scorer is not None and getattr(scorer, "explainer", None) is not None
        )

        thresholds_model: DecisionThresholds | None = None
        dataset_name = str(getattr(scorer, "dataset", cfg.PRIMARY_DATASET))
        if scorer is not None:
            policy = getattr(scorer, "decision_policy", None)
            if isinstance(policy, dict) and isinstance(policy.get("thresholds"), dict):
                th = policy["thresholds"]
                if "review_threshold" in th and "block_threshold" in th:
                    thresholds_model = DecisionThresholds(
                        review=float(th["review_threshold"]),
                        block=float(th["block_threshold"]),
                    )

        is_healthy = database_ok and scorer_loaded and shap_explainer_loaded
        if not is_healthy:
            response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE

        return HealthResponse(
            status="healthy" if is_healthy else "degraded",
            dataset=dataset_name,
            database_ok=database_ok,
            scorer_loaded=scorer_loaded,
            shap_explainer_loaded=shap_explainer_loaded,
            decision_thresholds=thresholds_model,
            timestamp_utc=datetime.now(UTC),
        )

    return application


app = create_app()
