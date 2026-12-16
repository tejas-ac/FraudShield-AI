# FraudShield AI

Million-row credit card fraud lakehouse built with Python 3.12+, Polars lazy/streaming execution, and Pydantic Settings.

## Key Features

- **Multi-Dataset Schema Adapters**: Unified ingestion for `sparkov`, `paysim`, and `ulb` raw CSV datasets into a canonical core schema (`event_timestamp`, `unix_time`, `amount`, `target`) while automatically dropping unnamed CSV index columns.
- **PII Stripping & Leakage Prevention**:
  - **Sparkov**: Drops direct PII columns (`first`, `last`, `street`, `trans_num`, `cc_num`) and deterministically hashes `cc_num` into a 16-hex-character SHA-256 `account_id`.
  - **PaySim**: Drops post-transaction leaky balance columns (`oldbalanceOrg`, `newbalanceOrig`, `oldbalanceDest`, `newbalanceDest`) by default (configurable via `--no-drop-leaky-balances`).
- **Low-Memory Polars Streaming**: Uses `pl.LazyFrame.sink_parquet` (with a `collect(engine="streaming")` fallback) to write Snappy-compressed Parquet partitions.
- **Exact Deduplication & Quarantine**: Removes exact duplicate rows and routes invalid records to `quarantine.parquet` with pipe-delimited `quarantine_reason` labels (`null_target`, `non_binary_target`, `null_amount`, `nan_amount`, `inf_amount`, `negative_amount`, `null_timestamp`).
- **Strict Chronological 70 / 15 / 15 Splits**: Computes non-straddling timestamp cutoffs (`t_val_start`, `t_test_start`) so identical-second transactions never cross split boundaries, and enforces hard assertions verifying `max(train.unix_time) < min(val.unix_time)` and `max(val.unix_time) < min(test.unix_time)`.
- **Automated Data Audit Reports**: Generates Markdown and JSON audit reports (`reports/data_audit_<dataset>.md` and `.json`) detailing hygiene metrics, split boundaries, fraud rates, amount distributions, and column null counts.
- **Secret-Safe Configuration & Logging**: Typed `pydantic-settings` configuration paired with `StructuredJsonFormatter` JSON stderr logging that redacts `GEMINI_API_KEY` and any `api_key` or `secret` fields.

## Project Structure

```text
.
├── .env.example                  # Sample environment variables
├── .gitignore
├── pyproject.toml                # Package metadata, dependencies, and pytest config
├── README.md
├── data/
│   ├── raw/<dataset>/            # Raw input CSVs (gitignored)
│   └── processed/<dataset>/      # Train/val/test/quarantine Parquet + metadata (gitignored)
├── reports/
│   └── data_audit_<dataset>.{md,json}
├── src/
│   ├── __init__.py
│   ├── config.py                 # Pydantic Settings & secret-redacting JSON logger
│   └── data/
│       ├── __init__.py
│       ├── audit.py              # Markdown & JSON data audit report generator
│       ├── ingest.py             # Streaming ingestion, quarantine, and chronological split
│       └── schemas.py            # Canonical schema & Sparkov/PaySim/ULB adapters
└── tests/
    └── test_day01_data.py        # Unit & integration tests
```

## Supported Datasets & Canonical Schema

### Canonical Core Schema

| Column | Polars Type | Description |
| :--- | :--- | :--- |
| `event_timestamp` | `Datetime("us", "UTC")` | UTC event timestamp |
| `unix_time` | `Int64` | Unix epoch timestamp in seconds |
| `amount` | `Float64` | Transaction amount |
| `target` | `Int8` | Binary fraud label (`0` = legitimate, `1` = fraud) |

### Dataset Adapters

| Dataset | Expected Raw Files (`data/raw/<dataset>/`) | Schema Mapping & Handling |
| :--- | :--- | :--- |
| `sparkov` | `fraudTrain.csv`, `fraudTest.csv` (or `*.csv`) | Drops `first`, `last`, `street`, `trans_num`, `cc_num`; hashes `cc_num` to 16-char SHA-256 `account_id`; preserves `merchant`, `category`, `lat`, `long`, `merch_lat`, `merch_long`, `city_pop`, `dob`, `gender`, `state`, `zip`. |
| `paysim` | Any `*.csv` | Maps `step` (`unix_time = step * 3600`), `nameOrig` -> `account_id`, `nameDest` -> `merchant`, `type` -> `category`, `amount`, `isFraud` -> `target`; drops leaky balance columns by default. |
| `ulb` | `creditcard.csv` (or `*.csv`) | Maps `Time` (rounded seconds) -> `unix_time` & `event_timestamp`, `Amount` -> `amount`, `Class` -> `target`; preserves PCA features `V1`–`V28` as `Float64`. |

## Installation & Setup

Requires **Python >= 3.12**.

### 1. Create a Virtual Environment and Install

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### 2. Configure Environment Variables

Copy `.env.example` to `.env` and fill in values as needed:

```powershell
Copy-Item .env.example .env
```

| Variable | Default | Description |
| :--- | :--- | :--- |
| `PRIMARY_DATASET` | `sparkov` | Default dataset adapter (`sparkov`, `paysim`, or `ulb`) |
| `DATABASE_URL` | `sqlite:///data/fraudshield.db` | Database connection URL |
| `GEMINI_API_KEY` | `None` | Optional API key (`SecretStr`, automatically redacted in logs) |
| `BASE_DIR` | Repository root | Base directory for resolving default paths |
| `DATA_DIR` | `<BASE_DIR>/data` | Root data directory |
| `RAW_DATA_DIR` | `<DATA_DIR>/raw` | Root raw CSV directory |
| `PROCESSED_DATA_DIR` | `<DATA_DIR>/processed` | Root processed Parquet directory |
| `REPORTS_DIR` | `<BASE_DIR>/reports` | Directory for generated audit reports |

## Usage

### Sample Quickstart

Run the pipeline in sample mode (generates deterministic synthetic sample CSVs in `data/raw/<dataset>/` if raw files are absent, or caps ingestion at `25,000` rows per file if raw files already exist):

```bash
python -m src.data.ingest --dataset sparkov --sample
```

### Full Dataset Ingestion

Place raw CSV files in `data/raw/<dataset>/`, then run:

```bash
# Sparkov (default)
python -m src.data.ingest --dataset sparkov

# PaySim (drops leaky balance columns by default)
python -m src.data.ingest --dataset paysim

# PaySim (keep leaky balance columns)
python -m src.data.ingest --dataset paysim --no-drop-leaky-balances

# ULB European Credit Card Fraud
python -m src.data.ingest --dataset ulb
```

Omit `--dataset` to use `PRIMARY_DATASET` from `.env`.

### Standalone Audit Report Generation

Regenerate Markdown and JSON audit reports from existing processed Parquet splits:

```bash
python -m src.data.audit --dataset sparkov
```

### Pipeline Outputs

For a given `<dataset>`, ingestion writes:

- `data/processed/<dataset>/train.parquet` (~70% oldest transactions)
- `data/processed/<dataset>/val.parquet` (~15% middle transactions)
- `data/processed/<dataset>/test.parquet` (~15% newest transactions)
- `data/processed/<dataset>/quarantine.parquet` (quarantined rows with `quarantine_reason`)
- `data/processed/<dataset>/ingestion_metadata.json`
- `reports/data_audit_<dataset>.md`
- `reports/data_audit_<dataset>.json`

## Testing

Run the test suite with `pytest`:

```bash
pytest
```

`tests/test_day01_data.py` covers:
- `Settings` secret protection and `StructuredJsonFormatter` redaction
- `SparkovAdapter`, `ULBAdapter`, and `PaySimAdapter` schema mapping, PII stripping, and leaky column handling
- Exact deduplication, quarantine classification, and Markdown/JSON audit report generation
- Strict chronological splitting with tie-breaking at the 70% and 85% boundaries
- CLI argument defaults and the minimum distinct-timestamp (`>= 3`) guard

## Days 02–08 Architecture & Serving

- **Day 02 — Feature Engineering (`src/features/`):** DuckDB out-of-core offline builder (`offline_builder.py`) and sub-millisecond `OnlineFeatureTransformer` (`online_transformer.py`) with strict trailing velocity, Haversine travel velocity, and train-only APATE entity risk.
- **Day 03 — Baseline & Unsupervised Anomaly Detection (`src/models/`):** Linear baseline (`baseline.py`) and PyTorch `TabularAutoencoder` (`autoencoder.py`) producing `ae_anomaly_score` and `ae_anomaly_zscore`.
- **Day 04 — Calibrated Hybrid Ensemble (`src/models/`):** LightGBM, XGBoost, and CatBoost (`train_boosters.py`) with validation-only Isotonic calibration and simplex blending (`ensemble.py` -> **0.9833 Test PR-AUC**), served via `FraudEnsembleScorer` (`inference.py`).
- **Day 05 — Decision Policy, TreeSHAP & PSI Drift:** Cost-sensitive 3-tier `APPROVE`/`REVIEW`/`BLOCK` optimizer (`threshold_optimizer.py`), real-time TreeSHAP explainer (`explainer.py`), and PSI drift baseline (`drift.py`).
- **Day 06–07 — FastAPI, Persistence & Gemini Copilot (`src/api/`, `src/db/`, `src/copilot/`):** REST endpoints (`/score`, `/alerts`, `/alerts/{id}/review`, `/analytics/summary`, `/demo-samples`, `/copilot/explain`) backed by SQLAlchemy and `FraudCopilot` (`gemini-2.5-flash` with deterministic fallback).
- **Day 08 — Executive Radar Web UI (`src/web/index.html`):** Clean sharp-square SaaS dashboard served directly at `GET /`.

### Launch the Web Dashboard & API

```powershell
.\.venv\Scripts\uvicorn.exe src.api.main:app --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000** (or **http://127.0.0.1:8000/docs** for interactive OpenAPI docs).
