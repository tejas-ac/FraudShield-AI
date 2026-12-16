"""Day 05 combined report: decision policy, global SHAP drivers and PSI drift."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from src.config import DatasetName, Settings, get_settings

BADGES = {"STABLE": "🟢 STABLE", "MODERATE_DRIFT": "🟠 MODERATE_DRIFT", "SIGNIFICANT_DRIFT": "🔴 SIGNIFICANT_DRIFT"}


def _load(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Missing input for Day 05 report: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def render_day05_report(dataset: DatasetName = "sparkov", settings: Settings | None = None) -> Path:
    cfg = settings or get_settings()
    mdir = cfg.model_dataset_dir(dataset)
    policy = _load(mdir / "decision_policy.json")
    shap_doc = _load(mdir / "global_shap_importance.json")
    drift = _load(cfg.REPORTS_DIR / f"drift_baseline_{dataset}.json")

    th, cc = policy["thresholds"], policy["cost_config"]
    L: list[str] = [
        f"# FraudShield AI — Day 05 Decision, Explainability & Drift Report (`{dataset}`)",
        "",
        "## 1. Cost-Sensitive 3-Tier Decision Policy",
        "",
        f"- **Review threshold:** `{th['review_threshold']:.6f}`  |  **Block threshold:** `{th['block_threshold']:.6f}` (selected on `val` only)",
        f"- **Cost assumptions (illustrative):** investigation ₹{cc['investigation_cost_inr']:.0f}, false-block friction ₹{cc['false_block_friction_inr']:.0f}, "
        f"review recovery {cc['fraud_recovery_rate_on_review']:.0%}, FX ×{cc['currency_conversion_factor']:g}, review cap {cc['max_daily_review_rate']:.0%}",
        "",
        "| Split | APPROVE | REVIEW | BLOCK | Review rate | Fraud capture | False-block rate | Baseline loss (₹) | Policy cost (₹) | Savings (₹) | Savings % |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for s in ("val", "test"):
        d = policy[s]
        c = d["tier_counts"]
        L.append(
            f"| `{s}` | {c['APPROVE']:,} | {c['REVIEW']:,} | {c['BLOCK']:,} | {d['review_rate']:.2%} | "
            f"{d['fraud_capture_rate']:.2%} | {d['false_block_rate']:.4%} | {d['baseline_cost_inr']:,.0f} | "
            f"{d['policy_cost_inr']:,.0f} | {d['estimated_savings_inr']:,.0f} | {d['savings_pct']:.2f}% |"
        )
    L += [
        "",
        "> Savings are relative to a do-nothing baseline under an illustrative INR cost matrix.",
        "",
        f"## 2. Top 10 Global SHAP Fraud Drivers (`{shap_doc['explained_model']}`, {shap_doc['rows']:,} stratified `val` rows)",
        "",
        "| Rank | Feature | Label | Mean \\|SHAP\\| |",
        "| ---: | :--- | :--- | ---: |",
    ]
    for f in shap_doc["features"][:10]:
        L.append(f"| {f['rank']} | `{f['feature']}` | {f['label']} | {f['mean_abs_shap']:.4f} |")
    add = shap_doc.get("additivity_check", {})
    L += [
        "",
        f"- Additivity check: **{'PASS' if add.get('passed') else 'FAIL'}** (max abs error `{add.get('max_abs_error', float('nan')):.2e}`)",
        "",
        "## 3. Top 10 Features by Train-vs-Test PSI",
        "",
        "| Rank | Feature | PSI | Status |",
        "| ---: | :--- | ---: | :--- |",
    ]
    for i, r in enumerate(drift["train_vs_test"]["features"][:10], 1):
        L.append(f"| {i} | `{r['feature']}` | {r['psi']:.4f} | {BADGES[r['status']]} |")
    sd = drift["score_drift_val_vs_test"]
    L += [
        "",
        f"- **Train-vs-val summary:** {drift['train_vs_val']['summary']}",
        f"- **Train-vs-test summary:** {drift['train_vs_test']['summary']}",
        f"- **Score drift (`fraud_prob`, val → test):** PSI `{sd['psi']:.4f}` — {BADGES[sd['status']]}",
        "- Bands: `<0.10` STABLE, `0.10–0.25` MODERATE_DRIFT, `>=0.25` SIGNIFICANT_DRIFT.",
        "",
    ]
    out = cfg.REPORTS_DIR / f"day05_decision_explain_drift_{dataset}.md"
    out.write_text("\n".join(L), encoding="utf-8")
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Render Day 05 report.")
    p.add_argument("--dataset", choices=["sparkov", "paysim", "ulb"], default=None)
    args = p.parse_args(argv)
    s = get_settings()
    print(render_day05_report(args.dataset or s.PRIMARY_DATASET, s))
    return 0


if __name__ == "__main__":
    sys.exit(main())
