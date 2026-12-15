"""Data quality and temporal-integrity audit report generator for FraudShield AI."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import polars as pl

from src.config import DatasetName, Settings, get_logger, get_settings

logger = get_logger(__name__)


@dataclass(slots=True)
class IngestionMetadata:
    """Summary metrics captured during raw-to-processed ingestion."""

    dataset: DatasetName
    raw_row_count: int
    duplicates_dropped: int
    quarantined_total: int
    quarantined_by_reason: dict[str, int] = field(default_factory=dict)
    dropped_unnamed_columns: list[str] = field(default_factory=list)
    dropped_pii_or_leaky_columns: list[str] = field(default_factory=list)
    t_val_start: int | None = None
    t_test_start: int | None = None
    is_sample: bool = False


def _format_utc(ts_val: Any, unix_val: int | None) -> str:
    """Format a formatted UTC string, datetime, or unix timestamp into a clean UTC string."""
    if isinstance(ts_val, str) and ts_val:
        return ts_val
    if isinstance(ts_val, datetime):
        dt = ts_val if ts_val.tzinfo is not None else ts_val.replace(tzinfo=UTC)
        return dt.astimezone(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")
    if unix_val is not None:
        return datetime.fromtimestamp(int(unix_val), tz=UTC).strftime("%Y-%m-%d %H:%M:%S UTC")
    return "N/A"


def _compute_split_stats(lf: pl.LazyFrame, total_clean_rows: int) -> dict[str, Any]:
    """Compute row count, share, UTC range, unix_time bounds, and fraud statistics lazily."""
    agg_df = lf.select(
        [
            pl.len().alias("rows"),
            pl.col("unix_time").min().alias("min_unix"),
            pl.col("unix_time").max().alias("max_unix"),
            pl.col("event_timestamp")
            .min()
            .dt.strftime("%Y-%m-%d %H:%M:%S UTC")
            .alias("min_ts"),
            pl.col("event_timestamp")
            .max()
            .dt.strftime("%Y-%m-%d %H:%M:%S UTC")
            .alias("max_ts"),
            (pl.col("target") == 1).sum().alias("fraud_count"),
        ]
    ).collect(engine="streaming")

    row = agg_df.row(0, named=True)
    rows = int(row["rows"] or 0)
    fraud_count = int(row["fraud_count"] or 0)
    min_unix = int(row["min_unix"]) if row["min_unix"] is not None else None
    max_unix = int(row["max_unix"]) if row["max_unix"] is not None else None

    pct_of_total = round((rows / total_clean_rows) * 100.0, 2) if total_clean_rows > 0 else 0.0
    fraud_rate_pct = round((fraud_count / rows) * 100.0, 4) if rows > 0 else 0.0

    return {
        "rows": rows,
        "pct_of_total": pct_of_total,
        "start_utc": _format_utc(row["min_ts"], min_unix),
        "end_utc": _format_utc(row["max_ts"], max_unix),
        "min_unix_time": min_unix,
        "max_unix_time": max_unix,
        "fraud_count": fraud_count,
        "fraud_rate_pct": fraud_rate_pct,
    }


def _compute_amount_distribution(combined_lf: pl.LazyFrame) -> dict[str, dict[str, float | int | None]]:
    """Compute min, median, p95, p99, max of amount for target=0 vs target=1."""
    dist_df = (
        combined_lf.group_by("target")
        .agg(
            [
                pl.len().alias("count"),
                pl.col("amount").min().alias("min"),
                pl.col("amount").median().alias("median"),
                pl.col("amount").quantile(0.95, interpolation="linear").alias("p95"),
                pl.col("amount").quantile(0.99, interpolation="linear").alias("p99"),
                pl.col("amount").max().alias("max"),
            ]
        )
        .sort("target")
        .collect(engine="streaming")
    )

    result: dict[str, dict[str, float | int | None]] = {
        "target=0": {"count": 0, "min": None, "median": None, "p95": None, "p99": None, "max": None},
        "target=1": {"count": 0, "min": None, "median": None, "p95": None, "p99": None, "max": None},
    }

    for r in dist_df.iter_rows(named=True):
        t_val = r["target"]
        key = f"target={t_val}"
        if key in result:
            result[key] = {
                "count": int(r["count"]),
                "min": round(float(r["min"]), 4) if r["min"] is not None else None,
                "median": round(float(r["median"]), 4) if r["median"] is not None else None,
                "p95": round(float(r["p95"]), 4) if r["p95"] is not None else None,
                "p99": round(float(r["p99"]), 4) if r["p99"] is not None else None,
                "max": round(float(r["max"]), 4) if r["max"] is not None else None,
            }
    return result


def _compute_null_counts(combined_lf: pl.LazyFrame) -> dict[str, int]:
    """Compute per-column null counts across the cleaned splits."""
    cols = combined_lf.collect_schema().names()
    null_df = combined_lf.select([pl.col(c).null_count().alias(c) for c in cols]).collect(
        engine="streaming"
    )
    row = null_df.row(0, named=True)
    return {col: int(row[col]) for col in cols}


def _render_markdown_report(audit_data: dict[str, Any]) -> str:
    """Render human-readable Markdown data audit report."""
    ds = audit_data["dataset"]
    splits = audit_data["splits"]
    leakage = audit_data["temporal_leakage_check"]
    amt_dist = audit_data["amount_distribution"]
    null_counts = audit_data["null_counts"]
    quarantined_reasons = audit_data["quarantined_by_reason"]
    dropped_cols = audit_data["dropped_pii_or_leaky_columns"]
    dropped_unnamed = audit_data["dropped_unnamed_columns"]

    lines: list[str] = [
        f"# FraudShield AI — Data Audit Report (`{ds}`)",
        "",
        f"- **Generated (UTC):** `{audit_data['generated_at_utc']}`",
        f"- **Sample Mode:** `{audit_data['is_sample']}`",
        f"- **Temporal Leakage Assertion:** **{audit_data['temporal_leakage_assertion']}**",
        "",
        "## 1. Ingestion & Hygiene Summary",
        "",
        "| Metric | Value |",
        "| :--- | ---: |",
        f"| Raw Row Count | {audit_data['raw_row_count']:,} |",
        f"| Exact Duplicates Dropped | {audit_data['duplicates_dropped']:,} |",
        f"| Quarantined Rows (Total) | {audit_data['quarantined_total']:,} |",
        f"| Clean Rows Retained | {audit_data['clean_row_count']:,} |",
        "",
        "### Dropped Columns",
        f"- **Dropped PII / Leaky Columns:** "
        f"{', '.join(f'`{c}`' for c in dropped_cols) if dropped_cols else 'None'}",
        f"- **Dropped Unnamed Index Columns:** "
        f"{', '.join(f'`{repr(c)}`' for c in dropped_unnamed) if dropped_unnamed else 'None'}",
        "",
        "### Quarantined Rows by Reason",
        "",
        "| Quarantine Reason | Row Count |",
        "| :--- | ---: |",
    ]

    if quarantined_reasons:
        for reason, cnt in quarantined_reasons.items():
            lines.append(f"| `{reason}` | {cnt:,} |")
    else:
        lines.append("| *(none)* | 0 |")

    lines.extend(
        [
            "",
            "## 2. Chronological Split Summary (70 / 15 / 15)",
            "",
            "| Split | Rows | % of Total | Start (UTC) | End (UTC) | Fraud Count | Fraud Rate (%) |",
            "| :--- | ---: | ---: | :--- | :--- | ---: | ---: |",
        ]
    )

    for split_name in ("train", "val", "test"):
        s = splits[split_name]
        lines.append(
            f"| `{split_name}` | {s['rows']:,} | {s['pct_of_total']:.2f}% | "
            f"{s['start_utc']} | {s['end_utc']} | "
            f"{s['fraud_count']:,} | {s['fraud_rate_pct']:.4f}% |"
        )

    lines.extend(
        [
            "",
            "### Temporal Leakage Verification",
            f"- **Result:** **{leakage['status']}**",
            f"- `max(train.unix_time)` (`{leakage['train_max_unix_time']}`) < "
            f"`min(val.unix_time)` (`{leakage['val_min_unix_time']}`): `{leakage['train_lt_val']}`",
            f"- `max(val.unix_time)` (`{leakage['val_max_unix_time']}`) < "
            f"`min(test.unix_time)` (`{leakage['test_min_unix_time']}`): `{leakage['val_lt_test']}`",
            "",
            "## 3. Amount Distribution by Target Class",
            "",
            "| Class | Count | Min | Median | P95 | P99 | Max |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    for cls_key in ("target=0", "target=1"):
        d = amt_dist[cls_key]
        fmt = lambda v: f"{v:,.2f}" if isinstance(v, (int, float)) else "N/A"
        lines.append(
            f"| `{cls_key}` | {d['count']:,} | {fmt(d['min'])} | {fmt(d['median'])} | "
            f"{fmt(d['p95'])} | {fmt(d['p99'])} | {fmt(d['max'])} |"
        )

    lines.extend(
        [
            "",
            "## 4. Null Counts per Column",
            "",
            "| Column | Null Count |",
            "| :--- | ---: |",
        ]
    )

    for col, n_null in null_counts.items():
        lines.append(f"| `{col}` | {n_null:,} |")

    lines.append("")
    return "\n".join(lines)


def generate_audit_report(
    dataset: DatasetName,
    *,
    settings: Settings | None = None,
    metadata: IngestionMetadata | None = None,
) -> tuple[Path, Path, dict[str, Any]]:
    """Generate Markdown and JSON audit reports for an ingested dataset."""
    cfg = settings or get_settings()
    processed_dir = cfg.processed_dataset_dir(dataset)
    cfg.REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    train_path = processed_dir / "train.parquet"
    val_path = processed_dir / "val.parquet"
    test_path = processed_dir / "test.parquet"
    quarantine_path = processed_dir / "quarantine.parquet"
    meta_path = processed_dir / "ingestion_metadata.json"

    for p in (train_path, val_path, test_path):
        if not p.exists():
            raise FileNotFoundError(f"Missing processed split file required for audit: {p}")

    if metadata is None and meta_path.exists():
        raw_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        metadata = IngestionMetadata(
            dataset=dataset,
            raw_row_count=int(raw_meta["raw_row_count"]),
            duplicates_dropped=int(raw_meta["duplicates_dropped"]),
            quarantined_total=int(raw_meta["quarantined_total"]),
            quarantined_by_reason=dict(raw_meta.get("quarantined_by_reason", {})),
            dropped_unnamed_columns=list(raw_meta.get("dropped_unnamed_columns", [])),
            dropped_pii_or_leaky_columns=list(raw_meta.get("dropped_pii_or_leaky_columns", [])),
            t_val_start=raw_meta.get("t_val_start"),
            t_test_start=raw_meta.get("t_test_start"),
            is_sample=bool(raw_meta.get("is_sample", False)),
        )

    train_lf = pl.scan_parquet(train_path)
    val_lf = pl.scan_parquet(val_path)
    test_lf = pl.scan_parquet(test_path)
    combined_lf = pl.concat([train_lf, val_lf, test_lf], how="vertical")

    clean_row_count = int(combined_lf.select(pl.len()).collect(engine="streaming").item())

    split_stats = {
        "train": _compute_split_stats(train_lf, clean_row_count),
        "val": _compute_split_stats(val_lf, clean_row_count),
        "test": _compute_split_stats(test_lf, clean_row_count),
    }

    train_max = split_stats["train"]["max_unix_time"]
    val_min = split_stats["val"]["min_unix_time"]
    val_max = split_stats["val"]["max_unix_time"]
    test_min = split_stats["test"]["min_unix_time"]

    train_lt_val = (
        train_max is not None and val_min is not None and int(train_max) < int(val_min)
    )
    val_lt_test = (
        val_max is not None and test_min is not None and int(val_max) < int(test_min)
    )
    leakage_status = "PASS" if (train_lt_val and val_lt_test) else "FAIL"

    amount_dist = _compute_amount_distribution(combined_lf)
    null_counts = _compute_null_counts(combined_lf)

    if metadata is None:
        quarantined_total = 0
        quarantined_reasons: dict[str, int] = {}
        if quarantine_path.exists():
            q_df = pl.read_parquet(quarantine_path)
            quarantined_total = q_df.height
            if "quarantine_reason" in q_df.columns and q_df.height > 0:
                counts = q_df.group_by("quarantine_reason").len()
                quarantined_reasons = {
                    str(r["quarantine_reason"]): int(r["len"])
                    for r in counts.iter_rows(named=True)
                }
        metadata = IngestionMetadata(
            dataset=dataset,
            raw_row_count=clean_row_count + quarantined_total,
            duplicates_dropped=0,
            quarantined_total=quarantined_total,
            quarantined_by_reason=quarantined_reasons,
        )

    audit_payload: dict[str, Any] = {
        "dataset": dataset,
        "generated_at_utc": datetime.now(tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "is_sample": metadata.is_sample,
        "raw_row_count": metadata.raw_row_count,
        "duplicates_dropped": metadata.duplicates_dropped,
        "quarantined_total": metadata.quarantined_total,
        "quarantined_by_reason": metadata.quarantined_by_reason,
        "clean_row_count": clean_row_count,
        "dropped_unnamed_columns": metadata.dropped_unnamed_columns,
        "dropped_pii_or_leaky_columns": metadata.dropped_pii_or_leaky_columns,
        "dropped_columns": [
            *metadata.dropped_unnamed_columns,
            *metadata.dropped_pii_or_leaky_columns,
        ],
        "splits": split_stats,
        "amount_distribution": amount_dist,
        "null_counts": null_counts,
        "temporal_leakage_assertion": leakage_status,
        "temporal_leakage_check": {
            "status": leakage_status,
            "train_max_unix_time": train_max,
            "val_min_unix_time": val_min,
            "val_max_unix_time": val_max,
            "test_min_unix_time": test_min,
            "train_lt_val": train_lt_val,
            "val_lt_test": val_lt_test,
            "t_val_start": metadata.t_val_start,
            "t_test_start": metadata.t_test_start,
        },
    }

    md_path = cfg.REPORTS_DIR / f"data_audit_{dataset}.md"
    json_path = cfg.REPORTS_DIR / f"data_audit_{dataset}.json"

    json_path.write_text(json.dumps(audit_payload, indent=2), encoding="utf-8")
    md_path.write_text(_render_markdown_report(audit_payload), encoding="utf-8")

    logger.info(
        "Generated data audit reports",
        extra={
            "dataset": dataset,
            "markdown_report": str(md_path),
            "json_report": str(json_path),
            "temporal_leakage_assertion": leakage_status,
        },
    )
    return md_path, json_path, audit_payload


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for standalone audit generation."""
    parser = argparse.ArgumentParser(description="Generate FraudShield AI data audit reports.")
    parser.add_argument(
        "--dataset",
        choices=["sparkov", "paysim", "ulb"],
        default="sparkov",
        help="Dataset name to audit.",
    )
    args = parser.parse_args(argv)
    generate_audit_report(args.dataset)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
