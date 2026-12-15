"""Lazy Polars feature audit, target-separation ranking, and coverage report generator.

Implements Day 02 (Part C) of FraudShield AI:
- Lazily scans `data/features/{dataset}/{train,val,test}_features.parquet`.
- Verifies 0 Null / NaN / Inf values across all model features on every split.
- Ranks the Top 15 features by target separation (`|point-biserial correlation|` + class means,
  medians, and lift ratios) strictly on `train`.
- Audits frozen entity-risk coverage (% of `val` and `test` rows & unique merchants/categories
  seen during `train` vs. cold-start prior fallback rate).
- Reports Parquet file sizes and offline build runtime in `reports/feature_report_{dataset}.md`
  and `reports/feature_report_{dataset}.json`.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import polars as pl

from src.config import DatasetName, Settings, get_logger, get_settings

logger = get_logger(__name__)


def _format_mb(size_bytes: int) -> float:
    return round(size_bytes / (1024.0 * 1024.0), 3)


def _check_split_hygiene(
    lf: pl.LazyFrame,
    model_features: list[str],
) -> dict[str, Any]:
    """Lazily compute row count, null count, NaN count, and Inf count across model features."""
    schema = lf.collect_schema()
    float_cols = [c for c in model_features if schema[c].is_float()]

    exprs: list[pl.Expr] = [
        pl.len().alias("__rows"),
        *[pl.col(c).null_count().alias(f"__null_{c}") for c in model_features],
        *[pl.col(c).is_nan().sum().alias(f"__nan_{c}") for c in float_cols],
        *[pl.col(c).is_infinite().sum().alias(f"__inf_{c}") for c in float_cols],
    ]
    res_df = lf.select(exprs).collect(engine="streaming")
    row = res_df.row(0, named=True)

    null_by_col = {c: int(row[f"__null_{c}"] or 0) for c in model_features}
    nan_by_col = {c: int(row[f"__nan_{c}"] or 0) for c in float_cols}
    inf_by_col = {c: int(row[f"__inf_{c}"] or 0) for c in float_cols}

    total_nulls = sum(null_by_col.values())
    total_nans = sum(nan_by_col.values())
    total_infs = sum(inf_by_col.values())

    return {
        "rows": int(row["__rows"] or 0),
        "total_nulls": total_nulls,
        "total_nans": total_nans,
        "total_infs": total_infs,
        "non_zero_null_columns": {k: v for k, v in null_by_col.items() if v > 0},
        "non_zero_nan_columns": {k: v for k, v in nan_by_col.items() if v > 0},
        "non_zero_inf_columns": {k: v for k, v in inf_by_col.items() if v > 0},
    }


def _compute_feature_separation_ranking(
    train_lf: pl.LazyFrame,
    numeric_features: list[str],
    *,
    top_k: int = 15,
) -> list[dict[str, Any]]:
    """Rank numeric model features on `train` by |point-biserial correlation| with `target`."""
    target_f64 = pl.col("target").cast(pl.Float64)
    exprs: list[pl.Expr] = []
    for col in numeric_features:
        col_f64 = pl.col(col).cast(pl.Float64)
        exprs.extend(
            [
                pl.corr(col_f64, target_f64).alias(f"{col}__rpb"),
                col_f64.filter(pl.col("target") == 0).mean().alias(f"{col}__mean0"),
                col_f64.filter(pl.col("target") == 1).mean().alias(f"{col}__mean1"),
                col_f64.filter(pl.col("target") == 0).median().alias(f"{col}__med0"),
                col_f64.filter(pl.col("target") == 1).median().alias(f"{col}__med1"),
            ]
        )

    stats_row = train_lf.select(exprs).collect(engine="streaming").row(0, named=True)

    ranked: list[dict[str, Any]] = []
    for col in numeric_features:
        raw_rpb = stats_row[f"{col}__rpb"]
        rpb = float(raw_rpb) if (raw_rpb is not None and math.isfinite(float(raw_rpb))) else 0.0
        mean0 = float(stats_row[f"{col}__mean0"] or 0.0)
        mean1 = float(stats_row[f"{col}__mean1"] or 0.0)
        med0 = float(stats_row[f"{col}__med0"] or 0.0)
        med1 = float(stats_row[f"{col}__med1"] or 0.0)

        lift_ratio = round(mean1 / mean0, 4) if abs(mean0) > 1e-9 else None
        ranked.append(
            {
                "feature": col,
                "point_biserial_corr": round(rpb, 6),
                "abs_point_biserial_corr": round(abs(rpb), 6),
                "mean_target_0": round(mean0, 6),
                "mean_target_1": round(mean1, 6),
                "median_target_0": round(med0, 6),
                "median_target_1": round(med1, 6),
                "mean_lift_ratio": lift_ratio,
            }
        )

    ranked.sort(
        key=lambda d: (
            float(d["abs_point_biserial_corr"]),
            abs(float(d["mean_target_1"]) - float(d["mean_target_0"])),
        ),
        reverse=True,
    )
    for idx, item in enumerate(ranked, start=1):
        item["rank"] = idx
    return ranked[:top_k]


def _load_seen_entities(
    cfg: Settings,
    dataset: DatasetName,
    train_lf: pl.LazyFrame,
) -> tuple[set[str], set[str], float | None]:
    """Load frozen train merchant/category keys and global prior p0 from feature_state."""
    state_parquet = cfg.FEATURE_ARTIFACTS_DIR / f"{dataset}_feature_state.parquet"
    state_json = cfg.FEATURE_ARTIFACTS_DIR / f"{dataset}_feature_state.json"

    if state_parquet.exists():
        df = pl.read_parquet(state_parquet)
        seen_merchants = set(
            df.filter(pl.col("state_type") == "merchant_fraud_rate")["entity_key"].to_list()
        )
        seen_categories = set(
            df.filter(pl.col("state_type") == "category_fraud_rate")["entity_key"].to_list()
        )
        p0_df = df.filter(
            (pl.col("state_type") == "prior") & (pl.col("entity_key") == "global_prior_p0")
        )
        p0 = float(p0_df["numeric_value"][0]) if p0_df.height > 0 else None
        return seen_merchants, seen_categories, p0

    if state_json.exists():
        doc = json.loads(state_json.read_text(encoding="utf-8"))
        return (
            set(doc.get("merchant_fraud_rates", {}).keys()),
            set(doc.get("category_fraud_rates", {}).keys()),
            float(doc["global_prior_p0"]) if "global_prior_p0" in doc else None,
        )

    schema_names = set(train_lf.collect_schema().names())
    merchants: set[str] = set()
    categories: set[str] = set()
    if "merchant" in schema_names:
        merchants = set(
            train_lf.select(pl.col("merchant").unique()).collect(engine="streaming")["merchant"].to_list()
        )
    if "category" in schema_names:
        categories = set(
            train_lf.select(pl.col("category").unique()).collect(engine="streaming")["category"].to_list()
        )
    return merchants, categories, None


def _compute_entity_coverage(
    lf: pl.LazyFrame,
    col_name: str,
    seen_in_train: set[str],
) -> dict[str, Any]:
    """Compute transaction-level and distinct-entity coverage vs cold-start fallback rate."""
    seen_list = list(seen_in_train)
    is_seen_expr = pl.col(col_name).is_in(seen_list) if seen_list else pl.lit(False)

    agg = (
        lf.select(
            [
                pl.len().alias("total_rows"),
                is_seen_expr.cast(pl.Int64).sum().alias("seen_rows"),
                pl.col(col_name).n_unique().alias("distinct_entities"),
                pl.col(col_name).filter(is_seen_expr).n_unique().alias("distinct_seen_entities"),
            ]
        )
        .collect(engine="streaming")
        .row(0, named=True)
    )

    total_rows = int(agg["total_rows"] or 0)
    seen_rows = int(agg["seen_rows"] or 0)
    distinct_total = int(agg["distinct_entities"] or 0)
    distinct_seen = int(agg["distinct_seen_entities"] or 0)

    txn_cov_pct = round((seen_rows / total_rows) * 100.0, 4) if total_rows > 0 else 0.0
    txn_fallback_pct = round(100.0 - txn_cov_pct, 4) if total_rows > 0 else 0.0
    entity_cov_pct = (
        round((distinct_seen / distinct_total) * 100.0, 4) if distinct_total > 0 else 0.0
    )
    entity_fallback_pct = round(100.0 - entity_cov_pct, 4) if distinct_total > 0 else 0.0

    return {
        "train_known_entities": len(seen_in_train),
        "split_distinct_entities": distinct_total,
        "split_distinct_seen_in_train": distinct_seen,
        "distinct_entity_coverage_pct": entity_cov_pct,
        "distinct_entity_cold_start_pct": entity_fallback_pct,
        "total_transactions": total_rows,
        "seen_transactions": seen_rows,
        "cold_start_transactions": total_rows - seen_rows,
        "transaction_coverage_pct": txn_cov_pct,
        "cold_start_fallback_rate_pct": txn_fallback_pct,
    }


def _render_feature_report_markdown(report: dict[str, Any]) -> str:
    """Render a clean, executive-ready Markdown feature engineering report."""
    ds = report["dataset"]
    hygiene = report["hygiene_verification"]
    files = report["storage_and_runtime"]["parquet_files"]
    top_features = report["top_15_features_by_separation"]
    entity_cov = report["entity_risk_coverage"]

    build_rt = report["storage_and_runtime"]["offline_build_runtime_seconds"]
    build_rt_str = f"{build_rt:.3f} s" if isinstance(build_rt, (int, float)) else "N/A"

    lines: list[str] = [
        f"# FraudShield AI — Day 02 Feature Engineering Report (`{ds}`)",
        "",
        f"- **Generated (UTC):** `{report['generated_at_utc']}`",
        f"- **Total Model Features:** **{report['feature_counts']['total_model_features']}** "
        f"(`{report['feature_counts']['numeric_features']}` numeric + "
        f"`{report['feature_counts']['categorical_features']}` categorical)",
        f"- **Null / NaN / Inf Verification:** **{hygiene['status']}**",
        f"- **Offline Build Runtime:** `{build_rt_str}`",
        f"- **Total Feature Parquet Footprint:** `{report['storage_and_runtime']['total_parquet_size_mb']:.3f} MB`",
        "",
        "## 1. Split Hygiene & Storage Summary",
        "",
        "| Split | Rows | File Size (MB) | Nulls | NaNs | Infs | Status |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]

    for split_name in ("train", "val", "test"):
        h = hygiene["splits"][split_name]
        f = files[split_name]
        split_ok = "PASS" if (h["total_nulls"] == 0 and h["total_nans"] == 0 and h["total_infs"] == 0) else "FAIL"
        lines.append(
            f"| `{split_name}` | {h['rows']:,} | {f['size_mb']:.3f} | "
            f"{h['total_nulls']} | {h['total_nans']} | {h['total_infs']} | **{split_ok}** |"
        )

    lines.extend(
        [
            "",
            "## 2. Top 15 Features Ranked by Fraud Separation on `train`",
            "",
            "Ranked by absolute point-biserial correlation $|r_{pb}|$ between feature and `target` on `train`:",
            "",
            "| Rank | Feature | $r_{pb}$ | $|r_{pb}|$ | Mean (`target=0`) | Mean (`target=1`) | Median (`target=0`) | Median (`target=1`) | Mean Lift (`1/0`) |",
            "| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    for item in top_features:
        lift = f"{item['mean_lift_ratio']:.3f}x" if item["mean_lift_ratio"] is not None else "N/A"
        lines.append(
            f"| {item['rank']} | `{item['feature']}` | {item['point_biserial_corr']:+.4f} | "
            f"{item['abs_point_biserial_corr']:.4f} | {item['mean_target_0']:,.4f} | "
            f"{item['mean_target_1']:,.4f} | {item['median_target_0']:,.4f} | "
            f"{item['median_target_1']:,.4f} | {lift} |"
        )

    lines.extend(["", "## 3. Frozen Entity-Risk Coverage & Cold-Start Fallback Rates", ""])

    if entity_cov["available"]:
        p0_val = entity_cov.get("global_prior_p0")
        if isinstance(p0_val, (int, float)):
            lines.append(
                f"- **Frozen Train Global Fraud Prior (`p0`):** `{p0_val:.6f}` "
                f"(Laplace smoothing `m = 20.0`)"
            )
            lines.append("")
        lines.extend(
            [
                "| Entity | Split | Known in `train` | Distinct in Split | Distinct Seen (%) | Txn Coverage (%) | Cold-Start Fallback (%) |",
                "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for entity_name in ("merchant", "category"):
            if entity_name not in entity_cov["entities"]:
                continue
            for split_name in ("val", "test"):
                c = entity_cov["entities"][entity_name][split_name]
                lines.append(
                    f"| `{entity_name}` | `{split_name}` | {c['train_known_entities']:,} | "
                    f"{c['split_distinct_entities']:,} | {c['distinct_entity_coverage_pct']:.2f}% | "
                    f"{c['transaction_coverage_pct']:.2f}% | {c['cold_start_fallback_rate_pct']:.4f}% |"
                )
    else:
        lines.append(
            "- *No discrete entity risk columns (`merchant` / `category`) in this dataset schema.*"
        )

    lines.append("")
    return "\n".join(lines)


def generate_feature_report(
    dataset: DatasetName = "sparkov",
    *,
    settings: Settings | None = None,
    strict: bool = True,
) -> tuple[Path, Path, dict[str, Any]]:
    """Lazily audit engineered Parquet splits and write Markdown + JSON feature reports."""
    t0 = time.perf_counter()
    cfg = settings or get_settings()
    cfg.REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    feat_dir = cfg.features_dataset_dir(dataset)
    train_path = feat_dir / "train_features.parquet"
    val_path = feat_dir / "val_features.parquet"
    test_path = feat_dir / "test_features.parquet"

    for p in (train_path, val_path, test_path):
        if not p.exists():
            raise FileNotFoundError(
                f"Missing engineered feature Parquet: {p}. "
                f"Run `python -m src.features.offline_builder --dataset {dataset}` first."
            )

    schema_path = cfg.FEATURE_ARTIFACTS_DIR / f"{dataset}_feature_schema.json"
    if not schema_path.exists():
        raise FileNotFoundError(f"Missing feature schema JSON: {schema_path}")

    schema_doc = json.loads(schema_path.read_text(encoding="utf-8"))
    numeric_features: list[str] = list(schema_doc["numeric_features"])
    categorical_features: list[str] = list(schema_doc["categorical_features"])
    all_model_features: list[str] = list(schema_doc["all_model_features"])
    build_elapsed_seconds = schema_doc.get("build_elapsed_seconds")

    train_lf = pl.scan_parquet(train_path)
    val_lf = pl.scan_parquet(val_path)
    test_lf = pl.scan_parquet(test_path)

    split_hygiene = {
        "train": _check_split_hygiene(train_lf, all_model_features),
        "val": _check_split_hygiene(val_lf, all_model_features),
        "test": _check_split_hygiene(test_lf, all_model_features),
    }

    grand_nulls = sum(s["total_nulls"] for s in split_hygiene.values())
    grand_nans = sum(s["total_nans"] for s in split_hygiene.values())
    grand_infs = sum(s["total_infs"] for s in split_hygiene.values())
    hygiene_status = (
        "PASS" if (grand_nulls == 0 and grand_nans == 0 and grand_infs == 0) else "FAIL"
    )

    if strict and hygiene_status != "PASS":
        raise AssertionError(
            f"Feature hygiene check FAILED for {dataset}: "
            f"nulls={grand_nulls}, nans={grand_nans}, infs={grand_infs}"
        )

    top_15 = _compute_feature_separation_ranking(train_lf, numeric_features, top_k=15)

    parquet_cols = set(train_lf.collect_schema().names())
    seen_merchants, seen_categories, global_prior_p0 = _load_seen_entities(cfg, dataset, train_lf)

    entities_cov: dict[str, dict[str, Any]] = {}
    if "merchant" in parquet_cols:
        entities_cov["merchant"] = {
            "val": _compute_entity_coverage(val_lf, "merchant", seen_merchants),
            "test": _compute_entity_coverage(test_lf, "merchant", seen_merchants),
        }
    if "category" in parquet_cols:
        entities_cov["category"] = {
            "val": _compute_entity_coverage(val_lf, "category", seen_categories),
            "test": _compute_entity_coverage(test_lf, "category", seen_categories),
        }

    train_bytes = train_path.stat().st_size
    val_bytes = val_path.stat().st_size
    test_bytes = test_path.stat().st_size
    total_bytes = train_bytes + val_bytes + test_bytes

    report_elapsed = round(time.perf_counter() - t0, 3)

    report_payload: dict[str, Any] = {
        "dataset": dataset,
        "generated_at_utc": datetime.now(tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "is_sample": bool(schema_doc.get("is_sample", False)),
        "feature_counts": {
            "numeric_features": len(numeric_features),
            "categorical_features": len(categorical_features),
            "total_model_features": len(all_model_features),
        },
        "hygiene_verification": {
            "status": hygiene_status,
            "total_nulls": grand_nulls,
            "total_nans": grand_nans,
            "total_infs": grand_infs,
            "splits": split_hygiene,
        },
        "top_15_features_by_separation": top_15,
        "entity_risk_coverage": {
            "available": bool(entities_cov),
            "global_prior_p0": global_prior_p0,
            "entities": entities_cov,
        },
        "storage_and_runtime": {
            "offline_build_runtime_seconds": build_elapsed_seconds,
            "report_generation_seconds": report_elapsed,
            "total_parquet_size_bytes": total_bytes,
            "total_parquet_size_mb": _format_mb(total_bytes),
            "parquet_files": {
                "train": {
                    "path": str(train_path),
                    "size_bytes": train_bytes,
                    "size_mb": _format_mb(train_bytes),
                },
                "val": {
                    "path": str(val_path),
                    "size_bytes": val_bytes,
                    "size_mb": _format_mb(val_bytes),
                },
                "test": {
                    "path": str(test_path),
                    "size_bytes": test_bytes,
                    "size_mb": _format_mb(test_bytes),
                },
            },
        },
    }

    md_path = cfg.REPORTS_DIR / f"feature_report_{dataset}.md"
    json_path = cfg.REPORTS_DIR / f"feature_report_{dataset}.json"

    json_path.write_text(json.dumps(report_payload, indent=2), encoding="utf-8")
    md_path.write_text(_render_feature_report_markdown(report_payload), encoding="utf-8")

    logger.info(
        "Generated Day 02 feature audit report",
        extra={
            "dataset": dataset,
            "markdown_report": str(md_path),
            "json_report": str(json_path),
            "hygiene_status": hygiene_status,
            "total_features": len(all_model_features),
            "report_generation_seconds": report_elapsed,
        },
    )
    return md_path, json_path, report_payload


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for `python -m src.features.feature_report`."""
    parser = argparse.ArgumentParser(
        prog="python -m src.features.feature_report",
        description="Generate FraudShield AI Day 02 feature hygiene, ranking, and coverage report.",
    )
    parser.add_argument(
        "--dataset",
        choices=["sparkov", "ulb"],
        default=None,
        help="Dataset to audit (defaults to PRIMARY_DATASET / 'sparkov').",
    )
    args = parser.parse_args(argv)
    settings = get_settings()
    dataset: DatasetName = args.dataset or settings.PRIMARY_DATASET
    generate_feature_report(dataset, settings=settings)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
