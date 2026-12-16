"""Day 07: Gemini AI Fraud Copilot for analyst-ready case summaries."""

from __future__ import annotations

import json
from typing import Any

from src.config import Settings, get_logger, get_settings

logger = get_logger(__name__)


class FraudCopilot:
    """Generates plain-English fraud investigation summaries from TreeSHAP + scoring outputs."""

    def __init__(self, settings: Settings | None = None, model_name: str = "gemini-2.5-flash") -> None:
        self.settings = settings or get_settings()
        self.model_name = model_name
        self._client: Any | None = None

        api_key = (
            self.settings.GEMINI_API_KEY.get_secret_value()
            if self.settings.GEMINI_API_KEY is not None
            else None
        )
        if api_key:
            try:
                from google import genai

                self._client = genai.Client(api_key=api_key)
            except Exception as exc:  # pragma: no cover - defensive import/init guard
                logger.warning("Failed to initialize Gemini client; using fallback", extra={"error": str(exc)})
                self._client = None

    @staticmethod
    def _extract_key_factors(scoring_result: dict[str, Any], top_k: int = 3) -> list[str]:
        expl = scoring_result.get("explanation") or {}
        drivers = expl.get("top_risk_drivers") or []
        factors: list[str] = []
        for d in drivers[:top_k]:
            label = d.get("label") or d.get("feature", "unknown")
            val = d.get("feature_value")
            shap_v = d.get("shap_value", 0.0)
            factors.append(f"{label} (value={val}, SHAP={shap_v:+.3f})")
        return factors

    @staticmethod
    def _fallback_summary(transaction: dict[str, Any], scoring_result: dict[str, Any]) -> dict[str, Any]:
        decision = str(scoring_result.get("decision", "REVIEW"))
        prob = float(scoring_result.get("fraud_prob", 0.0))
        amount = float(transaction.get("amount", 0.0))
        merchant = str(transaction.get("merchant", "unknown merchant"))
        category = str(transaction.get("category", "unknown"))
        factors = FraudCopilot._extract_key_factors(scoring_result)

        if decision == "BLOCK":
            action = "Auto-block transaction, freeze card temporarily, and send immediate out-of-band SMS/app verification."
        elif decision == "REVIEW":
            action = "Route to fraud analyst queue: verify recent cardholder travel/velocity and confirm merchant recognition."
        else:
            action = "Approve transaction; no analyst intervention required."

        driver_text = "; ".join(factors) if factors else "ensemble risk score"
        summary = (
            f"Transaction of ${amount:,.2f} at {merchant} ({category}) was scored {prob:.2%} "
            f"and assigned {decision}. Primary risk signals: {driver_text}."
        )
        return {
            "summary": summary,
            "recommended_action": action,
            "key_factors": factors,
            "provider": "deterministic_fallback",
        }

    def summarize_case(self, transaction: dict[str, Any], scoring_result: dict[str, Any]) -> dict[str, Any]:
        """Return a structured analyst case summary using Gemini, or deterministic fallback."""
        if self._client is None:
            return self._fallback_summary(transaction, scoring_result)

        factors = self._extract_key_factors(scoring_result)
        prompt = (
            "You are a senior credit card fraud analyst copilot. Given the transaction and model output below, "
            "respond ONLY with valid JSON containing keys: 'summary' (2-3 concise sentences), "
            "'recommended_action' (1 concrete next step), and 'key_factors' (list of up to 3 short strings).\n\n"
            f"Transaction: amount={transaction.get('amount')}, merchant={transaction.get('merchant')}, "
            f"category={transaction.get('category')}, state={transaction.get('state')}\n"
            f"Scoring: decision={scoring_result.get('decision')}, fraud_prob={scoring_result.get('fraud_prob')}, "
            f"ae_anomaly_zscore={scoring_result.get('ae_anomaly_zscore')}\n"
            f"Top SHAP Risk Drivers: {factors}\n"
        )
        try:
            resp = self._client.models.generate_content(model=self.model_name, contents=prompt)
            raw_text = (resp.text or "").strip()
            if raw_text.startswith("```"):
                raw_text = raw_text.strip("`").removeprefix("json").strip()
            parsed = json.loads(raw_text)
            return {
                "summary": str(parsed["summary"]),
                "recommended_action": str(parsed["recommended_action"]),
                "key_factors": [str(x) for x in parsed.get("key_factors", factors)],
                "provider": self.model_name,
            }
        except Exception as exc:
            logger.warning("Gemini generation failed; returning fallback", extra={"error": str(exc)})
            return self._fallback_summary(transaction, scoring_result)
