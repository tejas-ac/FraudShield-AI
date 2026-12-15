"""Pre-ingestion raw dataset readiness checker for FraudShield AI (Day 01).

Checks `data/raw/sparkov/` for `fraudTrain.csv` and `fraudTest.csv` (plus optional
`data/raw/ulb/creditcard.csv`), lazily inspects headers, delimiter, schema, and the
first 5 rows via Polars `scan_csv`, or prints Kaggle download instructions and
generates a 5,000-row realistic synthetic sample at `data/raw/sparkov_sample/sample.csv`.
"""

from __future__ import annotations

import argparse
import csv
import math
import random
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import polars as pl

from src.config import Settings, get_logger, get_settings

logger = get_logger(__name__)

EXPECTED_SPARKOV_COLUMNS: tuple[str, ...] = (
    "trans_date_trans_time",
    "cc_num",
    "merchant",
    "category",
    "amt",
    "first",
    "last",
    "gender",
    "street",
    "city",
    "state",
    "zip",
    "lat",
    "long",
    "city_pop",
    "job",
    "dob",
    "trans_num",
    "unix_time",
    "merch_lat",
    "merch_long",
    "is_fraud",
)

EXPECTED_ULB_COLUMNS: tuple[str, ...] = (
    "Time",
    *(f"V{i}" for i in range(1, 29)),
    "Amount",
    "Class",
)

UNNAMED_INDEX_NAMES: frozenset[str] = frozenset({"", "Unnamed: 0", "unnamed: 0"})


@dataclass(slots=True)
class CsvInspectionReport:
    """Metadata collected lazily from a single CSV file."""

    path: Path
    size_bytes: int
    delimiter: str
    columns: list[str]
    schema: dict[str, str]
    missing_expected_columns: list[str]
    extra_columns: list[str]
    preview_df: pl.DataFrame


def _human_size(size_bytes: int) -> str:
    """Format byte size into human-readable units (B, KB, MB, GB)."""
    if size_bytes < 1024:
        return f"{size_bytes} B"
    value = float(size_bytes)
    for unit in ("KB", "MB", "GB", "TB"):
        value /= 1024.0
        if value < 1024.0 or unit == "TB":
            return f"{value:,.2f} {unit}"
    return f"{size_bytes} B"


def detect_csv_delimiter(path: Path, sample_bytes: int = 8192) -> str:
    """Detect CSV delimiter from the first few kilobytes without reading the full file."""
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        snippet = fh.read(sample_bytes)
    try:
        dialect = csv.Sniffer().sniff(snippet, delimiters=[",", "\t", ";", "|"])
        return dialect.delimiter
    except csv.Error:
        return ","


def inspect_csv_lazily(
    path: Path,
    expected_columns: tuple[str, ...],
    *,
    preview_rows: int = 5,
) -> CsvInspectionReport:
    """Lazily inspect header, schema, and only the first `preview_rows` rows via `pl.scan_csv`."""
    size_bytes = path.stat().st_size
    delimiter = detect_csv_delimiter(path)

    lf = pl.scan_csv(
        path,
        separator=delimiter,
        infer_schema_length=1000,
        schema_overrides={"cc_num": pl.String, "zip": pl.String}
        if "cc_num" in expected_columns
        else None,
    )
    schema_obj = lf.collect_schema()
    columns = list(schema_obj.names())
    schema_map = {col: str(dtype) for col, dtype in schema_obj.items()}

    expected_set = set(expected_columns)
    present_set = set(columns)
    missing = [c for c in expected_columns if c not in present_set]
    extra = [
        c
        for c in columns
        if c not in expected_set
        and c not in UNNAMED_INDEX_NAMES
        and not c.strip().lower().startswith("unnamed:")
    ]

    preview_df = lf.head(preview_rows).collect()

    return CsvInspectionReport(
        path=path,
        size_bytes=size_bytes,
        delimiter=delimiter,
        columns=columns,
        schema=schema_map,
        missing_expected_columns=missing,
        extra_columns=extra,
        preview_df=preview_df,
    )


def generate_sparkov_synthetic_sample(
    output_path: Path,
    *,
    n_rows: int = 5_000,
    seed: int = 42,
) -> Path:
    """Generate a realistic 5,000-row synthetic Sparkov CSV at `output_path`."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    categories = [
        "grocery_pos",
        "shopping_net",
        "gas_transport",
        "misc_net",
        "entertainment",
        "food_dining",
        "health_fitness",
        "personal_care",
        "home",
        "travel",
    ]
    first_names = ["Alice", " Marcus", "Priya", "Carlos", "Elena", "David", "Liam", "Sophia"]
    last_names = ["Smith", "Johnson", "Patel", "Garcia", "Kim", "Chen", "Walker", "kowalski"]
    cities_states: list[tuple[str, str, str, float, float, int]] = [
        ("Los Angeles", "CA", "90001", 33.9731, -118.2479, 3_898_747),
        ("New York", "NY", "10001", 40.7506, -73.9972, 8_804_190),
        ("Austin", "TX", "78701", 30.2711, -97.7437, 961_855),
        ("Miami", "FL", "33101", 25.7743, -80.1937, 442_241),
        ("Chicago", "IL", "60601", 41.8853, -87.6216, 2_746_388),
        ("Seattle", "WA", "98101", 47.6101, -122.3344, 737_015),
        ("Pittsburgh", "PA", "15201", 40.4673, -79.9608, 302_971),
        ("Columbus", "OH", "43201", 39.9889, -82.9988, 905_748),
    ]
    jobs = [
        "Data Engineer",
        "Registered Nurse",
        "Mechanical Engineer",
        "Teacher",
        "Financial Analyst",
        "Software Developer",
        "Pharmacist",
        "Architect",
    ]

    # Pre-generate 80 realistic cardholder profiles
    profiles: list[dict[str, str | int | float]] = []
    for p_idx in range(80):
        city, state, zip_code, lat, lon, pop = cities_states[p_idx % len(cities_states)]
        profiles.append(
            {
                "cc_num": f"4532{100000000000 + p_idx * 7919:012d}",
                "first": first_names[p_idx % len(first_names)].strip(),
                "last": last_names[(p_idx * 3) % len(last_names)].title(),
                "gender": "F" if p_idx % 2 == 0 else "M",
                "street": f"{100 + p_idx * 7} Oakwood Ave",
                "city": city,
                "state": state,
                "zip": zip_code,
                "lat": round(lat + rng.uniform(-0.08, 0.08), 4),
                "long": round(lon + rng.uniform(-0.08, 0.08), 4),
                "city_pop": pop,
                "job": jobs[p_idx % len(jobs)],
                "dob": f"{1958 + (p_idx % 42):04d}-{1 + (p_idx % 12):02d}-{1 + (p_idx % 28):02d}",
            }
        )

    merchants = [f"fraud_Merchant_{m:03d}" for m in range(120)]
    base_dt = datetime(2019, 1, 1, 0, 0, 0, tzinfo=UTC)

    header = ",".join(["", *EXPECTED_SPARKOV_COLUMNS]) + "\n"
    lines: list[str] = [header]
    elapsed_seconds = 0

    for idx in range(n_rows):
        # Include occasional simultaneous-second transactions to test chronological tie handling
        if idx % 9 != 0:
            elapsed_seconds += rng.randint(20, 540)
        dt = base_dt + timedelta(seconds=elapsed_seconds)
        ts_str = dt.strftime("%Y-%m-%d %H:%M:%S")
        unix_ts = int(dt.timestamp())

        prof = profiles[rng.randrange(len(profiles))]
        merch = merchants[rng.randrange(len(merchants))]
        cat = categories[rng.randrange(len(categories))]

        is_fraud = 1 if rng.random() < 0.012 else 0
        if is_fraud == 1:
            amt = round(rng.uniform(210.0, 1480.0), 2)
        else:
            amt = round(max(1.05, math.exp(rng.gauss(3.45, 0.85))), 2)

        m_lat = round(float(prof["lat"]) + rng.uniform(-0.65, 0.65), 6)
        m_lon = round(float(prof["long"]) + rng.uniform(-0.65, 0.65), 6)
        trans_num = f"{rng.getrandbits(128):032x}"

        lines.append(
            f"{idx},{ts_str},{prof['cc_num']},{merch},{cat},{amt:.2f},"
            f"{prof['first']},{prof['last']},{prof['gender']},{prof['street']},"
            f"{prof['city']},{prof['state']},{prof['zip']},{prof['lat']},{prof['long']},"
            f"{prof['city_pop']},{prof['job']},{prof['dob']},{trans_num},{unix_ts},"
            f"{m_lat},{m_lon},{is_fraud}\n"
        )

    output_path.write_text("".join(lines), encoding="utf-8")
    logger.info(
        "Generated 5,000-row synthetic Sparkov sample",
        extra={"path": str(output_path), "rows": n_rows, "size_bytes": output_path.stat().st_size},
    )
    return output_path


def _print_inspection_report(label: str, report: CsvInspectionReport) -> None:
    """Print human-readable summary of a lazily inspected CSV file."""
    col_status = (
        "OK (all expected columns verified)"
        if not report.missing_expected_columns
        else f"MISSING COLUMNS: {report.missing_expected_columns}"
    )
    print(f"\n--- {label}: {report.path} ---")
    print(f"  File Size          : {_human_size(report.size_bytes)} ({report.size_bytes:,} bytes)")
    print(f"  Detected Delimiter : {report.delimiter!r}")
    print(f"  Column Count       : {len(report.columns)}")
    print(f"  Column Verification: {col_status}")
    if report.extra_columns:
        print(f"  Extra Columns      : {report.extra_columns}")
    print("  Detected Schema    :")
    for col_name, dtype_str in report.schema.items():
        display_col = col_name if col_name != "" else "<unnamed_index ''>"
        print(f"    - {display_col:<24} : {dtype_str}")
    print(f"  First {report.preview_df.height} Rows Preview (lazy scan_csv.head(5)):")
    with pl.Config(tbl_cols=10, tbl_width_chars=120):
        print(report.preview_df)


def _print_kaggle_download_instructions(sparkov_dir: Path) -> None:
    """Print step-by-step Kaggle CLI and browser download instructions."""
    rel_dir = "data/raw/sparkov"
    print("\n" + "=" * 78)
    print("SPARKOV RAW DATASET STATUS: MISSING")
    print(f"Expected files not found in: {sparkov_dir}")
    print("  - fraudTrain.csv (~351 MB, 1,296,675 rows)")
    print("  - fraudTest.csv  (~150 MB,   555,719 rows)")
    print("=" * 78)
    print("\nHOW TO DOWNLOAD KAGGLE DATASET `kartik2112/fraud-detection`:")
    print("\nOption A — Using Kaggle CLI (Recommended):")
    print("  1. Install Kaggle CLI into your virtual environment:")
    print("       uv pip install kaggle")
    print("     (or `pip install kaggle`)")
    print("  2. Configure your Kaggle API credentials:")
    print("     - Go to https://www.kaggle.com/settings -> API -> 'Create New Token'")
    print("     - Save `kaggle.json` to `C:\\Users\\<YourUser>\\.kaggle\\kaggle.json`")
    print("       (or `~/.kaggle/kaggle.json` on Linux/macOS, `chmod 600 ~/.kaggle/kaggle.json`)")
    print("  3. Download and unzip directly into `data/raw/sparkov`:")
    print(
        f"       kaggle datasets download -d kartik2112/fraud-detection -p {rel_dir} --unzip"
    )
    print("\nOption B — Manual Browser Download:")
    print("  1. Open https://www.kaggle.com/datasets/kartik2112/fraud-detection in your browser.")
    print("  2. Sign in to Kaggle and click 'Download' (downloads `archive.zip`, ~202 MB).")
    print(f"  3. Extract `fraudTrain.csv` and `fraudTest.csv` into `{sparkov_dir}`.")
    print("  4. Re-run this checker to confirm readiness:")
    print("       python -m scripts.check_dataset")
    print("=" * 78)


def check_datasets(
    *,
    settings: Settings | None = None,
    sample_rows: int = 5_000,
) -> dict[str, object]:
    """Verify Sparkov (and optional ULB) raw dataset readiness."""
    cfg = settings or get_settings()
    sparkov_dir = cfg.RAW_DATA_DIR / "sparkov"
    train_csv = sparkov_dir / "fraudTrain.csv"
    test_csv = sparkov_dir / "fraudTest.csv"

    ulb_csv = cfg.RAW_DATA_DIR / "ulb" / "creditcard.csv"
    sample_csv = cfg.RAW_DATA_DIR / "sparkov_sample" / "sample.csv"

    print("FraudShield AI — Day 01 Raw Dataset Readiness Check")
    print("=" * 78)

    status: dict[str, object] = {
        "sparkov_ready": False,
        "ulb_ready": False,
        "synthetic_sample_path": None,
    }

    # 1. Check Sparkov primary dataset
    if train_csv.exists() and test_csv.exists():
        train_report = inspect_csv_lazily(train_csv, EXPECTED_SPARKOV_COLUMNS)
        test_report = inspect_csv_lazily(test_csv, EXPECTED_SPARKOV_COLUMNS)

        print(f"[FOUND] Sparkov CSVs located in {sparkov_dir}")
        _print_inspection_report("Sparkov Train", train_report)
        _print_inspection_report("Sparkov Test", test_report)

        cols_valid = (
            not train_report.missing_expected_columns
            and not test_report.missing_expected_columns
        )
        status["sparkov_ready"] = cols_valid
    else:
        missing_files = [p.name for p in (train_csv, test_csv) if not p.exists()]
        print(f"[MISSING] Sparkov files absent in {sparkov_dir}: {missing_files}")
        _print_kaggle_download_instructions(sparkov_dir)

        generated = generate_sparkov_synthetic_sample(sample_csv, n_rows=sample_rows)
        sample_report = inspect_csv_lazily(generated, EXPECTED_SPARKOV_COLUMNS)
        print(
            f"\n[GENERATED] {sample_rows:,}-row synthetic Sparkov sample ready for immediate testing:"
        )
        _print_inspection_report("Synthetic Sparkov Sample", sample_report)
        print("\nRun Day 01 ingestion immediately against the sample with:")
        print("  python -m src.data.ingest --dataset sparkov --sample")
        status["synthetic_sample_path"] = str(generated)

    # 2. Check optional ULB dataset
    print("\n" + "-" * 78)
    if ulb_csv.exists():
        ulb_report = inspect_csv_lazily(ulb_csv, EXPECTED_ULB_COLUMNS)
        print(f"[OPTIONAL - FOUND] ULB dataset located at {ulb_csv}")
        _print_inspection_report("ULB Credit Card", ulb_report)
        status["ulb_ready"] = not ulb_report.missing_expected_columns
    else:
        print(f"[OPTIONAL - NOT PRESENT] ULB dataset not found at {ulb_csv} (optional).")

    print("=" * 78)
    return status


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for `python scripts/check_dataset.py`."""
    parser = argparse.ArgumentParser(
        description="Verify raw dataset readiness before FraudShield AI Day 01 ingestion."
    )
    parser.add_argument(
        "--sample-rows",
        type=int,
        default=5_000,
        help="Number of rows to generate for data/raw/sparkov_sample/sample.csv if Sparkov CSVs are missing.",
    )
    args = parser.parse_args(argv)
    check_datasets(sample_rows=args.sample_rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
