"""Fast Day 01 unit & integration tests for FraudShield AI (<5s)."""

from __future__ import annotations

import hashlib
import io
import json
import logging
from datetime import UTC, datetime, timedelta
from pathlib import Path

import polars as pl
import pytest

from scripts.check_dataset import check_datasets
from src.config import Settings, StructuredJsonFormatter
from src.data.ingest import build_arg_parser, compute_chronological_cutoffs, run_ingestion
from src.data.schemas import PaySimAdapter, SparkovAdapter, ULBAdapter, hash_account_id


def _make_test_settings(tmp_path: Path) -> Settings:
    """Build isolated Settings rooted in pytest tmp_path."""
    return Settings(
        _env_file=None,
        PRIMARY_DATASET="sparkov",
        DATABASE_URL=f"sqlite:///{tmp_path.as_posix()}/test.db",
        GEMINI_API_KEY="AQ.TestSuperSecretKeyValue12345",
        BASE_DIR=tmp_path,
    )


def _write_sparkov_fixtures(
    raw_dir: Path,
    *,
    include_dirty_and_duplicates: bool = False,
    tie_at_cutoffs: bool = False,
) -> tuple[Path, Path, list[str]]:
    """Create synthetic fraudTrain.csv (unnamed '') and fraudTest.csv ('Unnamed: 0')."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    train_csv = raw_dir / "fraudTrain.csv"
    test_csv = raw_dir / "fraudTest.csv"

    raw_cards = [
        "4532015112830366",
        "4916338506082834",
        "4992346398065154184",  # 19-digit Sparkov-style card number
    ]

    base_dt = datetime(2020, 1, 1, 0, 0, 0, tzinfo=UTC)

    # Build 60 clean chronological timestamps (40 in train CSV, 20 in test CSV)
    offsets: list[int] = [i * 60 for i in range(60)]
    if tie_at_cutoffs:
        # Force 6 identical-second rows straddling the 70% mark (index 42 of 60)
        for idx in range(39, 45):
            offsets[idx] = 42 * 60
        # Force 5 identical-second rows straddling the 85% mark (index 51 of 60)
        for idx in range(49, 54):
            offsets[idx] = 51 * 60

    train_header = (
        ",trans_date_trans_time,cc_num,merchant,category,amt,first,last,gender,"
        "street,city,state,zip,lat,long,city_pop,job,dob,trans_num,unix_time,"
        "merch_lat,merch_long,is_fraud\n"
    )
    test_header = train_header.replace(",trans_date_trans_time", "Unnamed: 0,trans_date_trans_time")

    train_lines = [train_header]
    test_lines = [test_header]

    for i in range(60):
        dt = base_dt + timedelta(seconds=offsets[i])
        ts_str = dt.strftime("%Y-%m-%d %H:%M:%S")
        cc = raw_cards[i % len(raw_cards)]
        is_fraud = 1 if i % 10 == 0 else 0
        amt = 250.50 + i if is_fraud else 15.25 + i
        row = (
            f"{i},{ts_str},{cc},fraud_Kuhn_LLC,grocery_pos,{amt:.2f},Jane,Doe,F,"
            f"742 Evergreen Terrace,Springfield,IL,62704,39.7817,-89.6501,114394,"
            f"Scientist,1988-04-12,trans_{i:05d},{int(dt.timestamp())},"
            f"39.8001,-89.6205,{is_fraud}\n"
        )
        if i < 40:
            train_lines.append(row)
        else:
            test_lines.append(row)

    if include_dirty_and_duplicates:
        # Add 2 exact duplicates of existing clean row 5
        train_lines.append(train_lines[6])
        train_lines.append(train_lines[6])

        # Add dirty rows that must be quarantined: negative, NaN, Inf, null target, non-binary target
        dirty_specs = [
            (901, "2020-01-01 00:05:30", "-19.99", "0"),
            (902, "2020-01-01 00:06:30", "NaN", "0"),
            (903, "2020-01-01 00:07:30", "Inf", "1"),
            (904, "2020-01-01 00:08:30", "-Inf", "0"),
            (905, "2020-01-01 00:09:30", "45.00", ""),
            (906, "2020-01-01 00:10:30", "55.00", "3"),
        ]
        for idx, ts_str, amt_str, tgt_str in dirty_specs:
            train_lines.append(
                f"{idx},{ts_str},{raw_cards[0]},fraud_Dirty,misc_net,{amt_str},John,Smith,M,"
                f"99 Elm St,Gotham,NY,10001,40.7128,-74.0060,8000000,"
                f"Analyst,1990-01-01,trans_{idx:05d},1577837130,40.71,-74.00,{tgt_str}\n"
            )

    train_csv.write_text("".join(train_lines), encoding="utf-8")
    test_csv.write_text("".join(test_lines), encoding="utf-8")
    return train_csv, test_csv, raw_cards


def test_settings_secret_protection(tmp_path: Path) -> None:
    """GEMINI_API_KEY must load as SecretStr and never leak in repr, str, or structured logs."""
    secret_val = "AQ.TestSuperSecretKeyValue12345"
    settings = _make_test_settings(tmp_path)

    assert settings.GEMINI_API_KEY is not None
    assert settings.GEMINI_API_KEY.get_secret_value() == secret_val
    assert secret_val not in repr(settings)
    assert secret_val not in str(settings)
    assert secret_val not in json.dumps(settings.safe_dict())
    assert isinstance(settings.DATA_DIR, Path)
    assert isinstance(settings.REPORTS_DIR, Path)

    # Verify structured JSON logger redacts secret values and GEMINI_API_KEY=... strings
    stream = io.StringIO()
    formatter = StructuredJsonFormatter(secrets=(secret_val,))
    handler = logging.StreamHandler(stream)
    handler.setFormatter(formatter)

    test_logger = logging.getLogger("fraudshield.test_secret")
    test_logger.handlers.clear()
    test_logger.addHandler(handler)
    test_logger.setLevel(logging.INFO)
    test_logger.propagate = False

    test_logger.info(
        f"Loaded config with GEMINI_API_KEY={secret_val}",
        extra={"settings": settings, "raw_secret_leak": secret_val},
    )
    logged_output = stream.getvalue()
    assert secret_val not in logged_output
    assert "[REDACTED]" in logged_output


def test_sparkov_and_ulb_and_paysim_schema_mapping(tmp_path: Path) -> None:
    """Verify Sparkov, ULB, and PaySim adapters map schemas, drop unnamed indexes, and strip PII/leaks."""
    # 1. Sparkov adapter: fraudTrain.csv ('') + fraudTest.csv ('Unnamed: 0')
    sparkov_dir = tmp_path / "raw" / "sparkov"
    train_csv, test_csv, raw_cards = _write_sparkov_fixtures(sparkov_dir)

    sparkov_res = SparkovAdapter().scan([train_csv, test_csv])
    df_sparkov = sparkov_res.lazy_frame.collect()

    assert df_sparkov.height == 60
    assert "" not in df_sparkov.columns
    assert "Unnamed: 0" not in df_sparkov.columns

    # Direct PII & raw card numbers must be absent
    for forbidden_col in ("first", "last", "street", "trans_num", "cc_num"):
        assert forbidden_col not in df_sparkov.columns
        assert forbidden_col in sparkov_res.dropped_pii_or_leaky_columns

    # Required canonical + preserved Sparkov columns & types
    assert df_sparkov.schema["event_timestamp"] == pl.Datetime("us", "UTC")
    assert df_sparkov.schema["unix_time"] == pl.Int64
    assert df_sparkov.schema["amount"] == pl.Float64
    assert df_sparkov.schema["target"] == pl.Int8
    for preserved in (
        "merchant",
        "category",
        "lat",
        "long",
        "merch_lat",
        "merch_long",
        "city_pop",
        "dob",
        "gender",
        "state",
        "zip",
    ):
        assert preserved in df_sparkov.columns

    # Deterministic SHA-256 16-hex-char account_id verification
    expected_hashes = {hashlib.sha256(c.encode("utf-8")).hexdigest()[:16] for c in raw_cards}
    actual_account_ids = set(df_sparkov["account_id"].to_list())
    assert actual_account_ids == expected_hashes
    for raw_cc in raw_cards:
        assert raw_cc not in actual_account_ids
        assert hash_account_id(raw_cc) in actual_account_ids
    assert all(len(aid) == 16 for aid in actual_account_ids)

    # 2. ULB adapter: unnamed index + Time/Amount/Class + V1..V28
    ulb_csv = tmp_path / "creditcard.csv"
    v_cols = [f"V{i}" for i in range(1, 29)]
    ulb_header = ",".join(["Unnamed: 0", "Time", *v_cols, "Amount", "Class"])
    ulb_rows = [ulb_header]
    for idx in range(10):
        v_vals = ",".join(f"{0.1 * i:.3f}" for i in range(1, 29))
        ulb_rows.append(f"{idx},{idx * 30.0},{v_vals},{12.5 + idx:.2f},{1 if idx == 7 else 0}")
    ulb_csv.write_text("\n".join(ulb_rows) + "\n", encoding="utf-8")

    ulb_res = ULBAdapter().scan([ulb_csv])
    df_ulb = ulb_res.lazy_frame.collect()
    assert df_ulb.height == 10
    assert "Unnamed: 0" not in df_ulb.columns
    assert "Unnamed: 0" in ulb_res.dropped_unnamed_columns
    assert df_ulb.schema["unix_time"] == pl.Int64
    assert df_ulb.schema["amount"] == pl.Float64
    assert df_ulb.schema["target"] == pl.Int8
    for v_col in v_cols:
        assert v_col in df_ulb.columns

    # 3. PaySim adapter: drops leaky balances by default, keeps if drop_leaky_balances=False
    paysim_csv = tmp_path / "paysim.csv"
    paysim_csv.write_text(
        "step,type,amount,nameOrig,oldbalanceOrg,newbalanceOrig,nameDest,oldbalanceDest,newbalanceDest,isFraud\n"
        "1,TRANSFER,181.0,C123,181.0,0.0,C456,0.0,0.0,1\n"
        "2,PAYMENT,42.5,C789,500.0,457.5,M999,0.0,42.5,0\n",
        encoding="utf-8",
    )
    df_paysim_safe = PaySimAdapter(drop_leaky_balances=True).scan([paysim_csv]).lazy_frame.collect()
    for leaky in ("oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"):
        assert leaky not in df_paysim_safe.columns
    assert df_paysim_safe["account_id"].to_list() == ["C123", "C789"]
    assert df_paysim_safe["merchant"].to_list() == ["C456", "M999"]
    assert df_paysim_safe["category"].to_list() == ["TRANSFER", "PAYMENT"]

    df_paysim_kept = PaySimAdapter(drop_leaky_balances=False).scan([paysim_csv]).lazy_frame.collect()
    for leaky in ("oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"):
        assert leaky in df_paysim_kept.columns


def test_quarantine_and_dedup_and_audit_reports(tmp_path: Path) -> None:
    """Negative, NaN, Inf amounts and invalid targets must be quarantined; reports generated."""
    settings = _make_test_settings(tmp_path)
    raw_sparkov_dir = settings.raw_dataset_dir("sparkov")
    _write_sparkov_fixtures(raw_sparkov_dir, include_dirty_and_duplicates=True)

    result = run_ingestion("sparkov", settings=settings)

    # 60 clean + 2 exact duplicates + 6 dirty = 68 raw rows
    assert result.metadata.raw_row_count == 68
    assert result.metadata.duplicates_dropped == 2
    assert result.metadata.quarantined_total == 6

    reasons = result.metadata.quarantined_by_reason
    assert reasons["negative_amount"] == 1
    assert reasons["nan_amount"] == 1
    assert reasons["inf_amount"] == 2  # +Inf and -Inf
    assert reasons["null_target"] == 1
    assert reasons["non_binary_target"] == 1

    q_df = pl.read_parquet(result.quarantine_path)
    assert q_df.height == 6
    assert "quarantine_reason" in q_df.columns

    # Ensure zero invalid amounts or targets remain in train/val/test
    clean_df = pl.concat(
        [
            pl.read_parquet(result.train_path),
            pl.read_parquet(result.val_path),
            pl.read_parquet(result.test_path),
        ]
    )
    assert clean_df.height == 60
    assert clean_df["amount"].is_null().sum() == 0
    assert clean_df["amount"].is_nan().sum() == 0
    assert clean_df["amount"].is_infinite().sum() == 0
    assert (clean_df["amount"] < 0).sum() == 0
    assert set(clean_df["target"].unique().to_list()).issubset({0, 1})

    # Verify Audit Markdown & JSON report generation
    assert result.audit_md_path.exists()
    assert result.audit_json_path.exists()

    md_text = result.audit_md_path.read_text(encoding="utf-8")
    audit_json = json.loads(result.audit_json_path.read_text(encoding="utf-8"))

    assert "PASS" in md_text
    assert "target=0" in md_text and "target=1" in md_text
    assert "`first`" in md_text and "`street`" in md_text

    assert audit_json["raw_row_count"] == 68
    assert audit_json["duplicates_dropped"] == 2
    assert audit_json["quarantined_total"] == 6
    assert audit_json["clean_row_count"] == 60
    assert audit_json["temporal_leakage_assertion"] == "PASS"
    assert set(audit_json["splits"].keys()) == {"train", "val", "test"}
    assert set(audit_json["amount_distribution"].keys()) == {"target=0", "target=1"}
    for stat_key in ("min", "median", "p95", "p99", "max"):
        assert stat_key in audit_json["amount_distribution"]["target=0"]
        assert stat_key in audit_json["amount_distribution"]["target=1"]


def test_strict_chronological_split_no_cutoff_second_overlap(tmp_path: Path) -> None:
    """Identical-second rows at the 70% and 85% boundaries must never straddle splits."""
    settings = _make_test_settings(tmp_path)
    raw_sparkov_dir = settings.raw_dataset_dir("sparkov")
    _write_sparkov_fixtures(raw_sparkov_dir, tie_at_cutoffs=True)

    result = run_ingestion("sparkov", settings=settings)

    train_df = pl.read_parquet(result.train_path)
    val_df = pl.read_parquet(result.val_path)
    test_df = pl.read_parquet(result.test_path)

    assert train_df.height + val_df.height + test_df.height == 60
    assert train_df["unix_time"].is_sorted()
    assert val_df["unix_time"].is_sorted()
    assert test_df["unix_time"].is_sorted()

    train_max = int(train_df["unix_time"].max())  # type: ignore[arg-type]
    val_min = int(val_df["unix_time"].min())  # type: ignore[arg-type]
    val_max = int(val_df["unix_time"].max())  # type: ignore[arg-type]
    test_min = int(test_df["unix_time"].min())  # type: ignore[arg-type]

    assert train_max < val_min
    assert val_max < test_min

    train_ts = set(train_df["unix_time"].to_list())
    val_ts = set(val_df["unix_time"].to_list())
    test_ts = set(test_df["unix_time"].to_list())
    assert train_ts.isdisjoint(val_ts)
    assert val_ts.isdisjoint(test_ts)
    assert train_ts.isdisjoint(test_ts)


def test_cli_flags_and_insufficient_timestamps_guard() -> None:
    """Verify CLI flag defaults and loud failure when <3 distinct timestamps exist."""
    parser = build_arg_parser()
    args_default = parser.parse_args(["--dataset", "sparkov", "--sample"])
    assert args_default.dataset == "sparkov"
    assert args_default.sample is True
    assert args_default.drop_leaky_balances is True

    args_keep = parser.parse_args(["--dataset", "paysim", "--no-drop-leaky-balances"])
    assert args_keep.dataset == "paysim"
    assert args_keep.drop_leaky_balances is False

    too_few_ts = pl.DataFrame({"unix_time": [1000, 2000], "len": [50, 50]})
    with pytest.raises(ValueError, match="at least 3 distinct unix_time"):
        compute_chronological_cutoffs(too_few_ts)


def test_check_dataset_missing_and_present(tmp_path: Path) -> None:
    """Verify scripts/check_dataset.py generates sparkov_sample/sample.csv when missing and inspects when present."""
    settings = _make_test_settings(tmp_path)

    # 1. Missing raw Sparkov CSVs -> generates sample.csv
    status_missing = check_datasets(settings=settings, sample_rows=100)
    assert status_missing["sparkov_ready"] is False
    sample_path = tmp_path / "data" / "raw" / "sparkov_sample" / "sample.csv"
    assert sample_path.exists()
    assert pl.scan_csv(sample_path).select(pl.len()).collect().item() == 100

    # 2. Present raw Sparkov CSVs -> lazily verifies headers and first 5 rows
    _write_sparkov_fixtures(settings.raw_dataset_dir("sparkov"))
    status_present = check_datasets(settings=settings, sample_rows=100)
    assert status_present["sparkov_ready"] is True


