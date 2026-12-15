"""Render human-readable Markdown model benchmark report from `model_benchmark_{dataset}.json`.

Highlights top test `PR-AUC`, `Precision@100`, `Brier Score`, and single-row inference
latency across all logged Day 03 and Day 04 models (`logistic_regression_baseline`,
`pytorch_autoencoder_unsupervised`, `lightgbm_hybrid`, `xgboost_hybrid`, `catboost_hybrid`,
optional `lightgbm_smote_ablation`, and `calibrated_hybrid_ensemble`).
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.config import DatasetName, Settings, get_logger, get_settings

logger = get_logger(__name__)

BOOSTER_DIAG_MAP: dict[str, str] = {
    "lightgbm_hybrid": "lgbm",
    "xgboost_hybrid": "xgb",
    "catboost_hybrid": "catboost",
}


def _extract_brier(
    model_name: str,
    entry: dict[str, Any],
    all_models: dict[str, Any],
) -> float | None:
    """Resolve test Brier Score directly from test_metrics or ensemble per-booster diagnostics."""
    tm = entry.get("test_metrics", {})
    if isinstance(tm.get("brier_score"), (int, float)):
        return float(tm["brier_score"])

    short_key = BOOSTER_DIAG_MAP.get(model_name)
    ens_entry = all_models.get("calibrated_hybrid_ensemble", {})
    per_booster = ens_entry.get("metadata", {}).get("per_booster_calibration", {})
    if short_key and short_key in per_booster:
        raw_b = per_booster[short_key].get("test_raw_brier")
        if isinstance(raw_b, (int, float)):
            return float(raw_b)
    return None


def _extract_latency_ms(entry: dict[str, Any]) -> float | None:
    """Extract single-row inference latency (ms) from metadata or test_metrics."""
    meta = entry.get("metadata", {})
    tm = entry.get("test_metrics", {})
    for candidate in (
        meta.get("single_row_inference_ms"),
        meta.get("single_row_cpu_inference_ms"),
        tm.get("single_row_inference_ms"),
    ):
        if isinstance(candidate, (int, float)):
            return float(candidate)
    return None


def _extract_train_seconds(entry: dict[str, Any]) -> float | None:
    """Extract training/fitting wall-clock seconds."""
    meta = entry.get("metadata", {})
    tm = entry.get("test_metrics", {})
    for candidate in (
        meta.get("train_seconds"),
        meta.get("fit_seconds"),
        tm.get("train_seconds"),
    ):
        if isinstance(candidate, (int, float)):
            return float(candidate)
    return None


def render_model_benchmark_report(
    dataset: DatasetName = "sparkov",
    *,
    settings: Settings | None = None,
) -> Path:
    """Read `reports/model_benchmark_{dataset}.json` and write `reports/model_benchmark_{dataset}.md`."""
    cfg = settings or get_settings()
    json_path = cfg.REPORTS_DIR / f"model_benchmark_{dataset}.json"
    if not json_path.exists():
        raise FileNotFoundError(f"Benchmark JSON not found: {json_path}")

    doc = json.loads(json_path.read_text(encoding="utf-8"))
    models_dict: dict[str, Any] = doc.get("models", {})
    if not models_dict:
        raise ValueError(f"No model entries found in {json_path}")

    rows: list[dict[str, Any]] = []
    for name, entry in models_dict.items():
        vm = entry.get("val_metrics", {})
        tm = entry.get("test_metrics", {})
        fp = tm.get("FP", tm.get("false_positives", 0))
        fn = tm.get("FN", tm.get("false_negatives", 0))
        rows.append(
            {
                "model_name": name,
                "val_pr_auc": float(vm.get("pr_auc", 0.0)),
                "test_pr_auc": float(tm.get("pr_auc", 0.0)),
                "test_roc_auc": float(tm.get("roc_auc", 0.0)),
                "p_at_50": float(tm.get("precision_at_50", 0.0)),
                "p_at_100": float(tm.get("precision_at_100", 0.0)),
                "p_at_500": float(tm.get("precision_at_500", 0.0)),
                "recall_1pct_fpr": float(tm.get("recall_at_fpr_1pct", 0.0)),
                "test_f1": float(tm.get("f1", 0.0)),
                "precision": float(tm.get("precision", 0.0)),
                "recall": float(tm.get("recall", 0.0)),
                "threshold": float(tm.get("threshold", 0.5)),
                "fp": int(fp),
                "fn": int(fn),
                "brier": _extract_brier(name, entry, models_dict),
                "latency_ms": _extract_latency_ms(entry),
                "train_seconds": _extract_train_seconds(entry),
            }
        )

    # Sort leaderboard descending by untouched Test PR-AUC
    rows.sort(key=lambda r: r["test_pr_auc"], reverse=True)

    best_pr_auc = max(r["test_pr_auc"] for r in rows)
    best_p100 = max(r["p_at_100"] for r in rows)
    best_f1 = max(r["test_f1"] for r in rows)
    brier_candidates = [r["brier"] for r in rows if r["brier"] is not None]
    best_brier = min(brier_candidates) if brier_candidates else None
    lat_candidates = [r["latency_ms"] for r in rows if r["latency_ms"] is not None]
    best_latency = min(lat_candidates) if lat_candidates else None

    top_pr_model = next(r["model_name"] for r in rows if r["test_pr_auc"] == best_pr_auc)
    top_p100_models = [r["model_name"] for r in rows if abs(r["p_at_100"] - best_p100) < 1e-9]
    top_brier_model = (
        next(r["model_name"] for r in rows if r["brier"] == best_brier)
        if best_brier is not None
        else "N/A"
    )
    top_lat_model = (
        next(r["model_name"] for r in rows if r["latency_ms"] == best_latency)
        if best_latency is not None
        else "N/A"
    )

    sample_entry = next(iter(models_dict.values()))
    test_support = int(sample_entry.get("test_metrics", {}).get("support", 0))
    test_positives = int(sample_entry.get("test_metrics", {}).get("positives", 0))

    lines: list[str] = [
        f"# FraudShield AI — Model Benchmark Report (`{dataset}`)",
        "",
        f"- **Generated (UTC):** `{datetime.now(tz=UTC).strftime('%Y-%m-%dT%H:%M:%SZ')}`",
        f"- **Untouched Test Set:** `{test_support:,}` transactions (`{test_positives:,}` confirmed frauds)",
        "",
        "## 1. Champion Highlights (Untouched Test Split)",
        "",
        f"- **Top Test PR-AUC:** `{top_pr_model}` (**`{best_pr_auc:.5f}`**)",
        f"- **Top Precision@100:** **`{best_p100:.4f}`** ({', '.join(f'`{m}`' for m in top_p100_models)})",
        (
            f"- **Lowest (Best) Test Brier Score:** `{top_brier_model}` (**`{best_brier:.6f}`**)"
            if best_brier is not None
            else "- **Lowest (Best) Test Brier Score:** `N/A`"
        ),
        (
            f"- **Fastest Single-Row Inference:** `{top_lat_model}` (**`{best_latency:.4f} ms`**)"
            if best_latency is not None
            else "- **Fastest Single-Row Inference:** `N/A`"
        ),
        "",
        "## 2. Full Model Leaderboard",
        "",
        "| Rank | Model | Val PR-AUC | Test PR-AUC | ROC-AUC | P@100 | Recall@1%FPR | Test F1 | Brier Score | FP / FN | Train (s) | Latency (ms) |",
        "| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for rank, r in enumerate(rows, start=1):
        pr_str = (
            f"**{r['test_pr_auc']:.5f}**"
            if abs(r["test_pr_auc"] - best_pr_auc) < 1e-9
            else f"{r['test_pr_auc']:.5f}"
        )
        p100_str = (
            f"**{r['p_at_100']:.4f}**"
            if abs(r["p_at_100"] - best_p100) < 1e-9
            else f"{r['p_at_100']:.4f}"
        )
        f1_str = (
            f"**{r['test_f1']:.5f}**"
            if abs(r["test_f1"] - best_f1) < 1e-9
            else f"{r['test_f1']:.5f}"
        )
        if r["brier"] is not None:
            brier_str = (
                f"**{r['brier']:.6f}**"
                if best_brier is not None and abs(r["brier"] - best_brier) < 1e-12
                else f"{r['brier']:.6f}"
            )
        else:
            brier_str = "N/A"

        if r["latency_ms"] is not None:
            lat_str = (
                f"**{r['latency_ms']:.4f}**"
                if best_latency is not None and abs(r["latency_ms"] - best_latency) < 1e-9
                else f"{r['latency_ms']:.4f}"
            )
        else:
            lat_str = "N/A"

        tr_str = f"{r['train_seconds']:.2f}" if r["train_seconds"] is not None else "N/A"

        lines.append(
            f"| {rank} | `{r['model_name']}` | {r['val_pr_auc']:.5f} | {pr_str} | "
            f"{r['test_roc_auc']:.5f} | {p100_str} | {r['recall_1pct_fpr']:.5f} | "
            f"{f1_str} | {brier_str} | {r['fp']:,} / {r['fn']:,} | {tr_str} | {lat_str} |"
        )

    # Add calibration & ablation technical notes when ensemble / SMOTE entries exist
    if "calibrated_hybrid_ensemble" in models_dict:
        ens_meta = models_dict["calibrated_hybrid_ensemble"].get("metadata", {})
        weights = ens_meta.get("weights", {})
        methods = ens_meta.get("calibration_methods", {})
        brier_sum = ens_meta.get("brier_summary", {})
        lines.extend(
            [
                "",
                "## 3. Probability Calibration & Blending Summary",
                "",
                "- **Validation-Optimal Simplex Weights:** "
                + ", ".join(
                    f"`{k}={v:.4f}` (`{methods.get(k, 'isotonic')}`)"
                    for k, v in weights.items()
                ),
            ]
        )
        if "val_before" in brier_sum and "test_before" in brier_sum:
            lines.append(
                f"- **Ensemble Brier Score Reduction:** "
                f"Val `{brier_sum['val_before']:.6f}` -> **`{brier_sum['val_after_oof']:.6f}`** | "
                f"Test `{brier_sum['test_before']:.6f}` -> **`{brier_sum['test_after']:.6f}`**"
            )

    if "lightgbm_hybrid" in models_dict and "lightgbm_smote_ablation" in models_dict:
        lgb_tm = models_dict["lightgbm_hybrid"]["test_metrics"]
        sm_tm = models_dict["lightgbm_smote_ablation"]["test_metrics"]
        d_pr = float(lgb_tm["pr_auc"]) - float(sm_tm["pr_auc"])
        d_f1 = float(lgb_tm["f1"]) - float(sm_tm["f1"])
        lines.extend(
            [
                "",
                "## 4. Class-Weighting vs. SMOTE Ablation (Chawla et al., 2002)",
                "",
                f"- `lightgbm_hybrid` (full-train class weighting) vs. `lightgbm_smote_ablation` "
                f"(stratified `<=200k` train subsample + `SMOTE(0.1)`): "
                f"**`{d_pr:+.5f}` Test PR-AUC** and **`{d_f1:+.5f}` Test F1** "
                f"(`FP/FN`: `{lgb_tm['FP']}/{lgb_tm['FN']}` vs. `{sm_tm['FP']}/{sm_tm['FN']}`).",
            ]
        )

    lines.append("")
    md_path = cfg.REPORTS_DIR / f"model_benchmark_{dataset}.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")

    logger.info(
        "Rendered model benchmark Markdown report",
        extra={
            "dataset": dataset,
            "markdown_report": str(md_path),
            "models_rendered": len(rows),
            "top_pr_auc_model": top_pr_model,
        },
    )
    return md_path


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI parser for `python -m src.models.render_benchmark`."""
    parser = argparse.ArgumentParser(
        prog="python -m src.models.render_benchmark",
        description="Render FraudShield AI Markdown model benchmark comparison table.",
    )
    parser.add_argument(
        "--dataset",
        choices=["sparkov", "ulb"],
        default=None,
        help="Target dataset (defaults to PRIMARY_DATASET / 'sparkov').",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for `python -m src.models.render_benchmark`."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    settings = get_settings()
    dataset: DatasetName = args.dataset or settings.PRIMARY_DATASET
    render_model_benchmark_report(dataset, settings=settings)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
