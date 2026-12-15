"""Polars lazy/streaming data ingestion, quarantine, and strict chronological splitting."""

from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

import polars as pl

from src.config import DatasetName, Settings, get_logger, get_settings
from src.data.audit import IngestionMetadata, generate_audit_report
from src.data.schemas import get_adapter

logger = get_logger(__name__)

QUARANTINE_REASON_ORDER: tuple[str, ...] = (
    "null_target",
    "non_binary_target",
    "null_amount",
    "nan_amount",
    "inf_amount",
    "negative_amount",
    "null_timestamp",
)


@dataclass(slots=True)
class IngestionResult:
    """Paths and summary metrics produced by run_ingestion."""

    dataset: DatasetName
    train_path: Path
    val_path: Path
    test_path: Path
    quarantine_path: Path
    audit_md_path: Path
    audit_json_path: Path
    metadata: IngestionMetadata


def _sink_or_write_parquet(lf: pl.LazyFrame, path: Path) -> None:
    """Stream a LazyFrame to Snappy-compressed Parquet with low peak RAM."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        lf.sink_parquet(path, compression="snappy")
    except Exception:
        df = lf.collect(engine="streaming")
        df.write_parquet(path, compression="snappy")


def compute_chronological_cutoffs(
    distinct_counts_df: pl.DataFrame,
    *,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> tuple[int, int]:
    """Compute timestamp cut-offs (t_val_start, t_test_start) with zero second-straddling.

    Given a sorted DataFrame of distinct `unix_time` values and their row `len`,
    finds `t_val_start < t_test_start` minimizing squared deviation from the target
    70% / 85% cumulative row boundaries while guaranteeing:
      - train (`unix_time < t_val_start`) is non-empty
      - val (`t_val_start <= unix_time < t_test_start`) is non-empty
      - test (`unix_time >= t_test_start`) is non-empty
      - identical-second transactions never straddle two splits.
    """
    m = distinct_counts_df.height
    if m < 3:
        raise ValueError(
            f"Chronological 3-way split requires at least 3 distinct unix_time values; got {m}."
        )

    unix_times: list[int] = distinct_counts_df["unix_time"].to_list()
    counts: list[int] = distinct_counts_df["len"].to_list()
    total_rows = sum(counts)

    # cum_before[k] = number of rows with unix_time < unix_times[k]
    cum_before: list[int] = [0] * m
    running = 0
    for k in range(m):
        cum_before[k] = running
        running += counts[k]

    target_val_idx = train_ratio * total_rows
    target_test_idx = (train_ratio + val_ratio) * total_rows

    best_i = 1
    best_i_cost = (cum_before[1] - target_val_idx) ** 2

    best_pair: tuple[int, int] = (1, 2)
    best_total_cost = float("inf")

    for j in range(2, m):
        cand_i = j - 1
        cand_i_cost = (cum_before[cand_i] - target_val_idx) ** 2
        if cand_i_cost < best_i_cost:
            best_i = cand_i
            best_i_cost = cand_i_cost

        j_cost = (cum_before[j] - target_test_idx) ** 2
        total_cost = best_i_cost + j_cost
        if total_cost < best_total_cost:
            best_total_cost = total_cost
            best_pair = (best_i, j)

    i_idx, j_idx = best_pair
    return int(unix_times[i_idx]), int(unix_times[j_idx])


def _build_quarantine_expressions() -> dict[str, pl.Expr]:
    """Return boolean Polars expressions for each data-hygiene quarantine rule."""
    amt = pl.col("amount")
    tgt = pl.col("target")
    return {
        "null_target": tgt.is_null(),
        "non_binary_target": tgt.is_not_null() & (~tgt.is_in([0, 1])),
        "null_amount": amt.is_null(),
        "nan_amount": amt.is_not_null() & amt.is_nan(),
        "inf_amount": amt.is_not_null() & amt.is_infinite(),
        "negative_amount": amt.is_not_null() & amt.is_finite() & (amt < 0.0),
        "null_timestamp": pl.col("unix_time").is_null(),
    }


def generate_synthetic_sample_files(dataset: DatasetName, raw_dir: Path) -> list[Path]:
    """Create deterministic synthetic raw CSVs when `--sample` runs without downloaded data."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(42)

    if dataset == "sparkov":
        train_csv = raw_dir / "fraudTrain.csv"
        test_csv = raw_dir / "fraudTest.csv"
        categories = [
            "grocery_pos",
            "shopping_net",
            "gas_transport",
            "misc_net",
            "entertainment",
            "food_dining",
            "health_fitness",
            "travel",
        ]
        states = ["CA", "NY", "TX", "FL", "IL", "WA", "PA", "OH"]
        cards = [f"4532{100000000000 + i:012d}" for i in range(60)]
        merchants = [f"fraud_Merchant_{i:03d}" for i in range(80)]
        base_dt = datetime(2019, 1, 1, 0, 0, 0, tzinfo=UTC)

        def _write_sparkov_part(path: Path, start_idx: int, n_rows: int, start_offset_s: int) -> None:
            header = (
                ",trans_date_trans_time,cc_num,merchant,category,amt,first,last,gender,"
                "street,city,state,zip,lat,long,city_pop,job,dob,trans_num,unix_time,"
                "merch_lat,merch_long,is_fraud\n"
            )
            lines = [header]
            curr_s = start_offset_s
            duplicate_buffer: list[str] = []

            for idx in range(start_idx, start_idx + n_rows):
                # Occasionally emit burst transactions sharing the exact same second
                if idx % 7 != 0:
                    curr_s += rng.randint(15, 600)
                dt = base_dt + timedelta(seconds=curr_s)
                ts_str = dt.strftime("%Y-%m-%d %H:%M:%S")
                cc = rng.choice(cards)
                merch = rng.choice(merchants)
                cat = rng.choice(categories)
                is_fraud = 1 if rng.random() < 0.015 else 0
                if is_fraud == 1:
                    amt_val = round(rng.uniform(180.0, 1450.0), 2)
                else:
                    amt_val = round(math.exp(rng.gauss(3.5, 0.9)), 2)

                amt_str = f"{amt_val:.2f}"
                fraud_str = str(is_fraud)

                # Inject deterministic dirty rows in fraudTrain.csv to exercise quarantine
                if path == train_csv:
                    if idx == 10:
                        amt_str = "-42.50"
                    elif idx == 20:
                        amt_str = "NaN"
                    elif idx == 30:
                        amt_str = "Inf"
                    elif idx == 40:
                        fraud_str = "2"

                gender = "F" if idx % 2 == 0 else "M"
                state = rng.choice(states)
                zip_code = f"{10001 + (idx % 89999):05d}"
                lat = round(34.0 + rng.uniform(-5.0, 8.0), 4)
                lon = round(-98.0 + rng.uniform(-20.0, 20.0), 4)
                m_lat = round(lat + rng.uniform(-0.5, 0.5), 4)
                m_lon = round(lon + rng.uniform(-0.5, 0.5), 4)
                city_pop = rng.randint(2500, 1_500_000)

                row_line = (
                    f"{idx},{ts_str},{cc},{merch},{cat},{amt_str},Alice,Smith,{gender},"
                    f"123 Main St,Metropolis,{state},{zip_code},{lat},{lon},{city_pop},"
                    f"Engineer,1985-06-15,tx_{idx:08x},{int(dt.timestamp())},"
                    f"{m_lat},{m_lon},{fraud_str}\n"
                )
                lines.append(row_line)
                if path == train_csv and idx in (50, 51, 52):
                    duplicate_buffer.append(row_line)

            lines.extend(duplicate_buffer)
            path.write_text("".join(lines), encoding="utf-8")

        _write_sparkov_part(train_csv, 0, 3500, 0)
        _write_sparkov_part(test_csv, 3500, 1500, 3500 * 320)
        logger.info(
            "Generated synthetic Sparkov sample CSVs",
            extra={"files": [str(train_csv), str(test_csv)]},
        )
        return [train_csv, test_csv]

    if dataset == "paysim":
        sample_csv = raw_dir / "paysim_sample.csv"
        lines = [
            "step,type,amount,nameOrig,oldbalanceOrg,newbalanceOrig,"
            "nameDest,oldbalanceDest,newbalanceDest,isFraud\n"
        ]
        for idx in range(2000):
            step = 1 + (idx // 8)
            tx_type = rng.choice(["PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT"])
            is_fraud = 1 if (tx_type in ("TRANSFER", "CASH_OUT") and rng.random() < 0.02) else 0
            amt = round(rng.uniform(10.0, 5000.0), 2)
            lines.append(
                f"{step},{tx_type},{amt:.2f},C{100000 + idx},10000.0,{10000.0 - amt:.2f},"
                f"M{200000 + (idx % 200)},0.0,{amt:.2f},{is_fraud}\n"
            )
        sample_csv.write_text("".join(lines), encoding="utf-8")
        return [sample_csv]

    if dataset == "ulb":
        sample_csv = raw_dir / "creditcard.csv"
        v_headers = ",".join(f"V{i}" for i in range(1, 29))
        lines = [f"Time,{v_headers},Amount,Class\n"]
        for idx in range(2000):
            t_sec = idx * 15
            v_vals = ",".join(f"{rng.gauss(0.0, 1.0):.5f}" for _ in range(28))
            is_fraud = 1 if rng.random() < 0.01 else 0
            amt = round(rng.uniform(1.0, 600.0), 2)
            lines.append(f"{t_sec},{v_vals},{amt:.2f},{is_fraud}\n")
        sample_csv.write_text("".join(lines), encoding="utf-8")
        return [sample_csv]

    raise ValueError(f"Unsupported dataset: {dataset!r}")


def run_ingestion(
    dataset: DatasetName = "sparkov",
    *,
    sample: bool = False,
    sample_rows_per_file: int = 25_000,
    drop_leaky_balances: bool = True,
    settings: Settings | None = None,
    raw_files: list[Path] | None = None,
) -> IngestionResult:
    """Execute end-to-end Polars lazy/streaming ingestion, quarantine, split, and audit."""
    cfg = settings or get_settings()
    cfg.ensure_directories(dataset)

    raw_dir = cfg.raw_dataset_dir(dataset)
    processed_dir = cfg.processed_dataset_dir(dataset)
    staging_dir = processed_dir / "_staging"
    staging_dir.mkdir(parents=True, exist_ok=True)

    adapter = get_adapter(dataset, drop_leaky_balances=drop_leaky_balances)

    if raw_files is not None:
        files = raw_files
    else:
        try:
            files = adapter.resolve_files(raw_dir)
        except FileNotFoundError:
            if not sample:
                raise
            sample_dir = cfg.RAW_DATA_DIR / f"{dataset}_sample"
            existing_sample_csvs = sorted(sample_dir.glob("*.csv")) if sample_dir.exists() else []
            if existing_sample_csvs:
                logger.info(
                    "Raw CSVs not found; using existing synthetic sample CSVs",
                    extra={"dataset": dataset, "sample_files": [str(p) for p in existing_sample_csvs]},
                )
                files = existing_sample_csvs
            else:
                logger.info(
                    "Raw CSVs not found; generating deterministic synthetic sample",
                    extra={"dataset": dataset, "sample_dir": str(sample_dir)},
                )
                files = generate_synthetic_sample_files(dataset, sample_dir)

    logger.info(
        "Starting dataset ingestion",
        extra={
            "dataset": dataset,
            "sample": sample,
            "drop_leaky_balances": drop_leaky_balances,
            "source_files": [str(f) for f in files],
        },
    )

    adapted = adapter.scan(files)
    lf = adapted.lazy_frame
    if sample and raw_files is None:
        # Cap rows when sampling large existing CSVs while preserving both train/test tails
        per_file_frames = [
            adapter.scan([f]).lazy_frame.head(sample_rows_per_file) for f in files
        ]
        lf = (
            pl.concat(per_file_frames, how="diagonal_relaxed")
            if len(per_file_frames) > 1
            else per_file_frames[0]
        )

    staging_raw = staging_dir / "01_adapted.parquet"
    staging_dedup = staging_dir / "02_dedup.parquet"
    staging_clean_sorted = staging_dir / "03_clean_sorted.parquet"

    try:
        # Stage 1: Materialize canonical adapted stream once
        _sink_or_write_parquet(lf, staging_raw)
        raw_row_count = int(
            pl.scan_parquet(staging_raw).select(pl.len()).collect(engine="streaming").item()
        )

        # Stage 2: Exact duplicate removal
        dedup_lf = pl.scan_parquet(staging_raw).unique(maintain_order=True)
        _sink_or_write_parquet(dedup_lf, staging_dedup)
        dedup_row_count = int(
            pl.scan_parquet(staging_dedup).select(pl.len()).collect(engine="streaming").item()
        )
        duplicates_dropped = raw_row_count - dedup_row_count

        logger.info(
            "Deduplication complete",
            extra={
                "dataset": dataset,
                "raw_row_count": raw_row_count,
                "dedup_row_count": dedup_row_count,
                "duplicates_dropped": duplicates_dropped,
            },
        )

        # Stage 3: Quarantine invalid target / amount / timestamp rows
        q_exprs = _build_quarantine_expressions()
        any_invalid_expr = pl.any_horizontal(list(q_exprs.values()))

        # Exact count per quarantine reason in a single streaming scan
        reason_count_df = (
            pl.scan_parquet(staging_dedup)
            .select(
                [
                    *[expr.cast(pl.Int64).sum().alias(name) for name, expr in q_exprs.items()],
                    any_invalid_expr.cast(pl.Int64).sum().alias("__quarantined_total"),
                ]
            )
            .collect(engine="streaming")
        )
        reason_row = reason_count_df.row(0, named=True)
        quarantined_total = int(reason_row["__quarantined_total"] or 0)
        quarantined_by_reason: dict[str, int] = {
            name: int(reason_row[name] or 0)
            for name in QUARANTINE_REASON_ORDER
            if name != "null_timestamp" or int(reason_row[name] or 0) > 0
        }

        reason_label_expr = (
            pl.concat_str(
                [
                    pl.when(expr).then(pl.lit(name)).otherwise(pl.lit(""))
                    for name, expr in q_exprs.items()
                ],
                separator="|",
            )
            .str.replace_all(r"\|+", "|")
            .str.strip_chars("|")
            .alias("quarantine_reason")
        )

        quarantine_path = processed_dir / "quarantine.parquet"
        quarantine_lf = (
            pl.scan_parquet(staging_dedup)
            .filter(any_invalid_expr)
            .with_columns(reason_label_expr)
        )
        _sink_or_write_parquet(quarantine_lf, quarantine_path)

        logger.info(
            "Quarantine filtering complete",
            extra={
                "dataset": dataset,
                "quarantined_total": quarantined_total,
                "quarantined_by_reason": quarantined_by_reason,
                "quarantine_path": str(quarantine_path),
            },
        )

        # Stage 4: Global chronological sort by unix_time ascending
        clean_sorted_lf = (
            pl.scan_parquet(staging_dedup)
            .filter(~any_invalid_expr)
            .sort("unix_time", descending=False, maintain_order=True)
        )
        _sink_or_write_parquet(clean_sorted_lf, staging_clean_sorted)

        # Compute non-straddling timestamp cut-offs
        distinct_ts_counts = (
            pl.scan_parquet(staging_clean_sorted)
            .group_by("unix_time")
            .len()
            .sort("unix_time")
            .collect(engine="streaming")
        )
        t_val_start, t_test_start = compute_chronological_cutoffs(
            distinct_ts_counts, train_ratio=0.70, val_ratio=0.15
        )

        train_path = processed_dir / "train.parquet"
        val_path = processed_dir / "val.parquet"
        test_path = processed_dir / "test.parquet"

        sorted_scan = pl.scan_parquet(staging_clean_sorted)
        _sink_or_write_parquet(
            sorted_scan.filter(pl.col("unix_time") < t_val_start),
            train_path,
        )
        _sink_or_write_parquet(
            sorted_scan.filter(
                (pl.col("unix_time") >= t_val_start) & (pl.col("unix_time") < t_test_start)
            ),
            val_path,
        )
        _sink_or_write_parquet(
            sorted_scan.filter(pl.col("unix_time") >= t_test_start),
            test_path,
        )

        # Hard-assert strict chronological ordering & zero boundary overlap
        bounds_df = pl.DataFrame(
            {
                "split": ["train", "val", "test"],
                "rows": [
                    pl.scan_parquet(train_path).select(pl.len()).collect().item(),
                    pl.scan_parquet(val_path).select(pl.len()).collect().item(),
                    pl.scan_parquet(test_path).select(pl.len()).collect().item(),
                ],
                "min_unix": [
                    pl.scan_parquet(train_path).select(pl.col("unix_time").min()).collect().item(),
                    pl.scan_parquet(val_path).select(pl.col("unix_time").min()).collect().item(),
                    pl.scan_parquet(test_path).select(pl.col("unix_time").min()).collect().item(),
                ],
                "max_unix": [
                    pl.scan_parquet(train_path).select(pl.col("unix_time").max()).collect().item(),
                    pl.scan_parquet(val_path).select(pl.col("unix_time").max()).collect().item(),
                    pl.scan_parquet(test_path).select(pl.col("unix_time").max()).collect().item(),
                ],
            }
        )
        b = {r["split"]: r for r in bounds_df.iter_rows(named=True)}

        if b["train"]["rows"] == 0 or b["val"]["rows"] == 0 or b["test"]["rows"] == 0:
            raise AssertionError(f"Chronological split produced an empty partition: {b}")

        if not (int(b["train"]["max_unix"]) < int(b["val"]["min_unix"])):
            raise AssertionError(
                f"Temporal leakage assertion failed: max(train.unix_time)={b['train']['max_unix']} "
                f">= min(val.unix_time)={b['val']['min_unix']}"
            )
        if not (int(b["val"]["max_unix"]) < int(b["test"]["min_unix"])):
            raise AssertionError(
                f"Temporal leakage assertion failed: max(val.unix_time)={b['val']['max_unix']} "
                f">= min(test.unix_time)={b['test']['min_unix']}"
            )

        logger.info(
            "Chronological splits verified and written (Snappy Parquet)",
            extra={
                "dataset": dataset,
                "t_val_start": t_val_start,
                "t_test_start": t_test_start,
                "train_rows": b["train"]["rows"],
                "val_rows": b["val"]["rows"],
                "test_rows": b["test"]["rows"],
                "train_max_unix": b["train"]["max_unix"],
                "val_min_unix": b["val"]["min_unix"],
                "val_max_unix": b["val"]["max_unix"],
                "test_min_unix": b["test"]["min_unix"],
            },
        )

        metadata = IngestionMetadata(
            dataset=dataset,
            raw_row_count=raw_row_count,
            duplicates_dropped=duplicates_dropped,
            quarantined_total=quarantined_total,
            quarantined_by_reason=quarantined_by_reason,
            dropped_unnamed_columns=adapted.dropped_unnamed_columns,
            dropped_pii_or_leaky_columns=adapted.dropped_pii_or_leaky_columns,
            t_val_start=t_val_start,
            t_test_start=t_test_start,
            is_sample=sample,
        )

        meta_path = processed_dir / "ingestion_metadata.json"
        meta_path.write_text(json.dumps(asdict(metadata), indent=2), encoding="utf-8")

        audit_md_path, audit_json_path, _ = generate_audit_report(
            dataset, settings=cfg, metadata=metadata
        )

        return IngestionResult(
            dataset=dataset,
            train_path=train_path,
            val_path=val_path,
            test_path=test_path,
            quarantine_path=quarantine_path,
            audit_md_path=audit_md_path,
            audit_json_path=audit_json_path,
            metadata=metadata,
        )
    finally:
        for temp_file in (staging_raw, staging_dedup, staging_clean_sorted):
            try:
                temp_file.unlink(missing_ok=True)
            except OSError:
                pass
        try:
            if staging_dir.exists() and not any(staging_dir.iterdir()):
                staging_dir.rmdir()
        except OSError:
            # Windows OneDrive/antivirus indexers may briefly hold a handle on _staging
            pass


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for `python -m src.data.ingest`."""
    parser = argparse.ArgumentParser(
        prog="python -m src.data.ingest",
        description="FraudShield AI Polars streaming ingestion & chronological split pipeline.",
    )
    parser.add_argument(
        "--dataset",
        choices=["sparkov", "paysim", "ulb"],
        default=None,
        help="Target dataset adapter (defaults to PRIMARY_DATASET from .env / 'sparkov').",
    )
    parser.add_argument(
        "--sample",
        action="store_true",
        help="Run on a bounded sample (generates deterministic synthetic sample if raw CSVs absent).",
    )
    parser.add_argument(
        "--drop-leaky-balances",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Drop PaySim leaky balance columns (oldbalanceOrg, newbalanceOrig, etc.). Default: True.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for `python -m src.data.ingest`."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    settings = get_settings()
    dataset: DatasetName = args.dataset or settings.PRIMARY_DATASET
    run_ingestion(
        dataset=dataset,
        sample=bool(args.sample),
        drop_leaky_balances=bool(args.drop_leaky_balances),
        settings=settings,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
