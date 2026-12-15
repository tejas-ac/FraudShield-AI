"""Canonical target schema and dataset adapters for Sparkov, PaySim, and ULB."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import polars as pl

from src.config import DatasetName, get_logger

logger = get_logger(__name__)

UNNAMED_INDEX_COLUMNS: tuple[str, ...] = ("", "Unnamed: 0", "unnamed: 0")

SPARKOV_PII_COLUMNS: tuple[str, ...] = (
    "first",
    "last",
    "street",
    "trans_num",
    "cc_num",
)

SPARKOV_PRESERVED_COLUMNS: tuple[tuple[str, pl.DataType], ...] = (
    ("merchant", pl.String),
    ("category", pl.String),
    ("lat", pl.Float64),
    ("long", pl.Float64),
    ("merch_lat", pl.Float64),
    ("merch_long", pl.Float64),
    ("city_pop", pl.Int64),
    ("dob", pl.String),
    ("gender", pl.String),
    ("state", pl.String),
    ("zip", pl.String),
)

PAYSIM_LEAKY_BALANCE_COLUMNS: tuple[str, ...] = (
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
)

ULB_PCA_COLUMNS: tuple[str, ...] = tuple(f"V{i}" for i in range(1, 29))

CANONICAL_CORE_SCHEMA: dict[str, pl.DataType] = {
    "event_timestamp": pl.Datetime("us", "UTC"),
    "unix_time": pl.Int64,
    "amount": pl.Float64,
    "target": pl.Int8,
}


@dataclass(slots=True)
class AdaptationResult:
    """Result of adapting a raw LazyFrame into the canonical FraudShield schema."""

    lazy_frame: pl.LazyFrame
    dataset: DatasetName
    source_files: list[Path] = field(default_factory=list)
    dropped_unnamed_columns: list[str] = field(default_factory=list)
    dropped_pii_or_leaky_columns: list[str] = field(default_factory=list)


class DatasetAdapter(Protocol):
    """Protocol implemented by each dataset schema adapter."""

    dataset: DatasetName

    def resolve_files(self, raw_dir: Path) -> list[Path]:
        """Locate raw CSV files for this dataset within raw_dir."""
        ...

    def scan(self, files: list[Path]) -> AdaptationResult:
        """Scan CSV files lazily and adapt to the canonical schema."""
        ...

    def adapt_lazy(
        self, lf: pl.LazyFrame, source_files: list[Path] | None = None
    ) -> AdaptationResult:
        """Adapt an existing Polars LazyFrame to the canonical schema."""
        ...


def hash_account_id(raw_value: str | int) -> str:
    """Deterministically SHA-256 hash a raw card/account identifier to 16 hex chars."""
    normalized = str(raw_value).strip()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]


def _sha256_prefix16_batch(series: pl.Series) -> pl.Series:
    """Vectorized/cached batch mapper hashing raw account/card strings to 16 hex chars."""
    cache: dict[str, str] = {}
    hashed_values: list[str | None] = []
    for val in series.to_list():
        if val is None:
            hashed_values.append(None)
            continue
        key = str(val).strip()
        if not key:
            hashed_values.append(None)
            continue
        digest = cache.get(key)
        if digest is None:
            digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]
            cache[key] = digest
        hashed_values.append(digest)
    return pl.Series(name=series.name, values=hashed_values, dtype=pl.String)


def _drop_unnamed_columns(lf: pl.LazyFrame) -> tuple[pl.LazyFrame, list[str]]:
    """Drop unnamed CSV index columns ('' or 'Unnamed: 0') if present."""
    schema_names = lf.collect_schema().names()
    to_drop = [
        col
        for col in schema_names
        if col in UNNAMED_INDEX_COLUMNS or col.strip().lower().startswith("unnamed:")
    ]
    if to_drop:
        lf = lf.drop(to_drop)
    return lf, to_drop


def _parse_target_expr(raw_col: str) -> pl.Expr:
    """Parse target column into Int8 while keeping non-binary integers intact for quarantine.

    Non-integer floats (e.g. 1.5) or unparseable non-null strings become -127 (Int8)
    so quarantine distinguishes non-binary targets from genuine null targets.
    """
    raw_str = pl.col(raw_col).cast(pl.String).str.strip_chars()
    is_missing = pl.col(raw_col).is_null() | (raw_str == "")
    as_float = raw_str.cast(pl.Float64, strict=False)
    is_exact_int = (
        as_float.is_not_null()
        & as_float.is_finite()
        & (as_float == as_float.floor())
        & (as_float >= -126)
        & (as_float <= 127)
    )
    return (
        pl.when(is_missing)
        .then(pl.lit(None, dtype=pl.Int8))
        .when(is_exact_int)
        .then(as_float.cast(pl.Int8, strict=False))
        .otherwise(pl.lit(-127, dtype=pl.Int8))
        .alias("target")
    )


def _parse_amount_expr(raw_col: str) -> pl.Expr:
    """Parse amount column into Float64, preserving NaN/Inf/negative values for quarantine."""
    raw_str = pl.col(raw_col).cast(pl.String).str.strip_chars()
    lower = raw_str.str.to_lowercase()
    return (
        pl.when(pl.col(raw_col).is_null() | (raw_str == ""))
        .then(pl.lit(None, dtype=pl.Float64))
        .when(lower.is_in(["nan", "+nan", "-nan"]))
        .then(pl.lit(float("nan"), dtype=pl.Float64))
        .when(lower.is_in(["inf", "+inf", "infinity", "+infinity"]))
        .then(pl.lit(float("inf"), dtype=pl.Float64))
        .when(lower.is_in(["-inf", "-infinity"]))
        .then(pl.lit(float("-inf"), dtype=pl.Float64))
        .otherwise(pl.col(raw_col).cast(pl.Float64, strict=False))
        .alias("amount")
    )


class SparkovAdapter:
    """Adapter for the Sparkov simulated credit card fraud dataset."""

    dataset: DatasetName = "sparkov"

    def resolve_files(self, raw_dir: Path) -> list[Path]:
        """Resolve fraudTrain.csv + fraudTest.csv (or fallback CSVs in raw_dir)."""
        train_path = raw_dir / "fraudTrain.csv"
        test_path = raw_dir / "fraudTest.csv"
        expected = [p for p in (train_path, test_path) if p.exists()]
        if expected:
            return expected
        csvs = sorted(raw_dir.glob("*.csv"))
        if not csvs:
            raise FileNotFoundError(
                f"No Sparkov CSV files (fraudTrain.csv / fraudTest.csv) found in {raw_dir}"
            )
        return csvs

    def scan(self, files: list[Path]) -> AdaptationResult:
        """Lazily scan and concatenate Sparkov CSV files, then adapt schema."""
        if not files:
            raise ValueError("SparkovAdapter.scan requires at least one CSV file.")
        frames: list[pl.LazyFrame] = []
        for path in files:
            lf_part = pl.scan_csv(
                path,
                schema_overrides={
                    "cc_num": pl.String,
                    "zip": pl.String,
                    "amt": pl.String,
                    "is_fraud": pl.String,
                    "trans_date_trans_time": pl.String,
                },
                infer_schema_length=10_000,
                ignore_errors=False,
                null_values=["", "NULL", "null", "None"],
            )
            frames.append(lf_part)
        combined = pl.concat(frames, how="diagonal_relaxed") if len(frames) > 1 else frames[0]
        return self.adapt_lazy(combined, source_files=files)

    def adapt_lazy(
        self, lf: pl.LazyFrame, source_files: list[Path] | None = None
    ) -> AdaptationResult:
        """Transform raw Sparkov LazyFrame into canonical PII-free schema."""
        lf, dropped_unnamed = _drop_unnamed_columns(lf)
        cols = set(lf.collect_schema().names())

        required = {"cc_num", "amt", "is_fraud"}
        missing = required - cols
        if missing:
            raise ValueError(f"Sparkov dataset missing required columns: {sorted(missing)}")
        if "trans_date_trans_time" not in cols and "unix_time" not in cols:
            raise ValueError(
                "Sparkov dataset requires either 'trans_date_trans_time' or 'unix_time'."
            )

        dropped_pii = [c for c in SPARKOV_PII_COLUMNS if c in cols]

        # Parse UTC timestamp & epoch unix_time consistently
        if "trans_date_trans_time" in cols:
            ts_str = pl.col("trans_date_trans_time").cast(pl.String).str.strip_chars()
            parsed_ts = pl.coalesce(
                [
                    ts_str.str.to_datetime("%Y-%m-%d %H:%M:%S", time_zone="UTC", strict=False),
                    ts_str.str.to_datetime("%Y-%m-%d %H:%M:%S%.f", time_zone="UTC", strict=False),
                    ts_str.str.to_datetime("%Y-%m-%dT%H:%M:%S", time_zone="UTC", strict=False),
                    ts_str.str.to_datetime("%Y-%m-%dT%H:%M:%S%.f", time_zone="UTC", strict=False),
                    ts_str.str.to_datetime("%Y-%m-%dT%H:%M:%SZ", time_zone="UTC", strict=False),
                ]
            ).dt.cast_time_unit("us")

            if "unix_time" in cols:
                fallback_ts = (
                    pl.from_epoch(pl.col("unix_time").cast(pl.Int64, strict=False), time_unit="s")
                    .dt.replace_time_zone("UTC")
                    .dt.cast_time_unit("us")
                )
                event_ts_expr = pl.coalesce([parsed_ts, fallback_ts]).alias("event_timestamp")
            else:
                event_ts_expr = parsed_ts.alias("event_timestamp")
        else:
            event_ts_expr = (
                pl.from_epoch(pl.col("unix_time").cast(pl.Int64, strict=False), time_unit="s")
                .dt.replace_time_zone("UTC")
                .dt.cast_time_unit("us")
                .alias("event_timestamp")
            )

        account_id_expr = (
            pl.col("cc_num")
            .cast(pl.String)
            .map_batches(_sha256_prefix16_batch, return_dtype=pl.String, is_elementwise=True)
            .alias("account_id")
        )

        select_exprs: list[pl.Expr] = [
            event_ts_expr,
            account_id_expr,
            _parse_amount_expr("amt"),
            _parse_target_expr("is_fraud"),
        ]

        for col_name, dtype in SPARKOV_PRESERVED_COLUMNS:
            if col_name in cols:
                select_exprs.append(pl.col(col_name).cast(dtype, strict=False).alias(col_name))

        adapted = lf.select(select_exprs).with_columns(
            pl.col("event_timestamp").dt.epoch(time_unit="s").cast(pl.Int64).alias("unix_time")
        )

        # Reorder canonical columns first
        final_cols = adapted.collect_schema().names()
        ordered_head = ["event_timestamp", "unix_time", "account_id", "amount", "target"]
        ordered_tail = [c for c in final_cols if c not in ordered_head]
        adapted = adapted.select([*ordered_head, *ordered_tail])

        logger.info(
            "Adapted Sparkov schema",
            extra={
                "dataset": self.dataset,
                "dropped_unnamed_columns": dropped_unnamed,
                "dropped_pii_columns": dropped_pii,
            },
        )
        return AdaptationResult(
            lazy_frame=adapted,
            dataset=self.dataset,
            source_files=source_files or [],
            dropped_unnamed_columns=dropped_unnamed,
            dropped_pii_or_leaky_columns=dropped_pii,
        )


class PaySimAdapter:
    """Adapter for the PaySim mobile money fraud dataset."""

    dataset: DatasetName = "paysim"

    def __init__(self, drop_leaky_balances: bool = True) -> None:
        self.drop_leaky_balances = drop_leaky_balances

    def resolve_files(self, raw_dir: Path) -> list[Path]:
        """Locate PaySim CSV file(s) in raw_dir."""
        csvs = sorted(raw_dir.glob("*.csv"))
        if not csvs:
            raise FileNotFoundError(f"No PaySim CSV files found in {raw_dir}")
        return csvs

    def scan(self, files: list[Path]) -> AdaptationResult:
        """Lazily scan PaySim CSV file(s) and adapt schema."""
        if not files:
            raise ValueError("PaySimAdapter.scan requires at least one CSV file.")
        frames = [
            pl.scan_csv(
                path,
                schema_overrides={
                    "nameOrig": pl.String,
                    "nameDest": pl.String,
                    "type": pl.String,
                    "amount": pl.String,
                    "isFraud": pl.String,
                },
                infer_schema_length=10_000,
                null_values=["", "NULL", "null", "None"],
            )
            for path in files
        ]
        combined = pl.concat(frames, how="diagonal_relaxed") if len(frames) > 1 else frames[0]
        return self.adapt_lazy(combined, source_files=files)

    def adapt_lazy(
        self, lf: pl.LazyFrame, source_files: list[Path] | None = None
    ) -> AdaptationResult:
        """Transform raw PaySim LazyFrame into canonical schema."""
        lf, dropped_unnamed = _drop_unnamed_columns(lf)
        cols = set(lf.collect_schema().names())

        required = {"step", "nameOrig", "nameDest", "type", "amount", "isFraud"}
        missing = required - cols
        if missing:
            raise ValueError(f"PaySim dataset missing required columns: {sorted(missing)}")

        dropped_leaky: list[str] = []
        if self.drop_leaky_balances:
            dropped_leaky = [c for c in PAYSIM_LEAKY_BALANCE_COLUMNS if c in cols]

        step_expr = pl.col("step").cast(pl.Int64, strict=False).alias("step")
        unix_expr = (pl.col("step").cast(pl.Int64, strict=False) * 3600).alias("unix_time")
        event_ts_expr = (
            pl.from_epoch(pl.col("step").cast(pl.Int64, strict=False) * 3600, time_unit="s")
            .dt.replace_time_zone("UTC")
            .dt.cast_time_unit("us")
            .alias("event_timestamp")
        )

        select_exprs: list[pl.Expr] = [
            event_ts_expr,
            unix_expr,
            step_expr,
            pl.col("nameOrig").cast(pl.String).alias("account_id"),
            pl.col("nameDest").cast(pl.String).alias("merchant"),
            pl.col("type").cast(pl.String).alias("category"),
            _parse_amount_expr("amount"),
            _parse_target_expr("isFraud"),
        ]

        if not self.drop_leaky_balances:
            for bal_col in PAYSIM_LEAKY_BALANCE_COLUMNS:
                if bal_col in cols:
                    select_exprs.append(
                        pl.col(bal_col).cast(pl.Float64, strict=False).alias(bal_col)
                    )

        adapted = lf.select(select_exprs)

        logger.info(
            "Adapted PaySim schema",
            extra={
                "dataset": self.dataset,
                "drop_leaky_balances": self.drop_leaky_balances,
                "dropped_unnamed_columns": dropped_unnamed,
                "dropped_leaky_columns": dropped_leaky,
            },
        )
        return AdaptationResult(
            lazy_frame=adapted,
            dataset=self.dataset,
            source_files=source_files or [],
            dropped_unnamed_columns=dropped_unnamed,
            dropped_pii_or_leaky_columns=dropped_leaky,
        )


class ULBAdapter:
    """Adapter for the ULB European credit card fraud dataset (creditcard.csv)."""

    dataset: DatasetName = "ulb"

    def resolve_files(self, raw_dir: Path) -> list[Path]:
        """Locate ULB creditcard.csv (or fallback CSVs in raw_dir)."""
        default_file = raw_dir / "creditcard.csv"
        if default_file.exists():
            return [default_file]
        csvs = sorted(raw_dir.glob("*.csv"))
        if not csvs:
            raise FileNotFoundError(f"No ULB CSV files (creditcard.csv) found in {raw_dir}")
        return csvs

    def scan(self, files: list[Path]) -> AdaptationResult:
        """Lazily scan ULB CSV file(s) and adapt schema."""
        if not files:
            raise ValueError("ULBAdapter.scan requires at least one CSV file.")
        frames = [
            pl.scan_csv(
                path,
                schema_overrides={
                    "Time": pl.String,
                    "Amount": pl.String,
                    "Class": pl.String,
                },
                infer_schema_length=10_000,
                null_values=["", "NULL", "null", "None"],
            )
            for path in files
        ]
        combined = pl.concat(frames, how="diagonal_relaxed") if len(frames) > 1 else frames[0]
        return self.adapt_lazy(combined, source_files=files)

    def adapt_lazy(
        self, lf: pl.LazyFrame, source_files: list[Path] | None = None
    ) -> AdaptationResult:
        """Transform raw ULB LazyFrame into canonical schema keeping V1-V28."""
        lf, dropped_unnamed = _drop_unnamed_columns(lf)
        cols = set(lf.collect_schema().names())

        required = {"Time", "Amount", "Class"}
        missing = required - cols
        if missing:
            raise ValueError(f"ULB dataset missing required columns: {sorted(missing)}")

        unix_expr = (
            pl.col("Time")
            .cast(pl.Float64, strict=False)
            .round(0)
            .cast(pl.Int64, strict=False)
            .alias("unix_time")
        )
        event_ts_expr = (
            pl.from_epoch(
                pl.col("Time").cast(pl.Float64, strict=False).round(0).cast(pl.Int64, strict=False),
                time_unit="s",
            )
            .dt.replace_time_zone("UTC")
            .dt.cast_time_unit("us")
            .alias("event_timestamp")
        )

        select_exprs: list[pl.Expr] = [
            event_ts_expr,
            unix_expr,
            _parse_amount_expr("Amount"),
            _parse_target_expr("Class"),
        ]

        for v_col in ULB_PCA_COLUMNS:
            if v_col in cols:
                select_exprs.append(pl.col(v_col).cast(pl.Float64, strict=False).alias(v_col))

        adapted = lf.select(select_exprs)

        logger.info(
            "Adapted ULB schema",
            extra={
                "dataset": self.dataset,
                "dropped_unnamed_columns": dropped_unnamed,
            },
        )
        return AdaptationResult(
            lazy_frame=adapted,
            dataset=self.dataset,
            source_files=source_files or [],
            dropped_unnamed_columns=dropped_unnamed,
            dropped_pii_or_leaky_columns=[],
        )


def get_adapter(dataset: DatasetName, *, drop_leaky_balances: bool = True) -> DatasetAdapter:
    """Factory returning the appropriate schema adapter for the requested dataset."""
    if dataset == "sparkov":
        return SparkovAdapter()
    if dataset == "paysim":
        return PaySimAdapter(drop_leaky_balances=drop_leaky_balances)
    if dataset == "ulb":
        return ULBAdapter()
    raise ValueError(f"Unsupported dataset: {dataset!r}")
