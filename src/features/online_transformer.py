"""Real-time online feature transformer with exact offline DuckDB parity (<5 ms SLA).

Implements Day 02 (Part B) of FraudShield AI:
- Loads frozen feature schema (`{dataset}_feature_schema.json`) and train-only feature state
  (`{dataset}_feature_state.parquet` / `.json`) once at startup into O(1) lookup dictionaries.
- Provides optional lightweight `InMemoryHistoryStore` and `SQLiteHistoryStore` for per-account
  and per-merchant trailing state.
- Computes the exact 45-feature `sparkov` vector (or 46-feature `ulb` vector) in sub-millisecond
  pure Python without spinning up DuckDB or DataFrame engines per transaction.
"""

from __future__ import annotations

import json
import math
import sqlite3
from collections import defaultdict
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Protocol

import polars as pl

from src.config import DatasetName, Settings, get_logger, get_settings
from src.features.offline_builder import (
    EARTH_RADIUS_KM,
    LAPLACE_SMOOTHING_M,
    MAX_SECONDS_SINCE_LAST_TXN,
    MAX_TRAVEL_SPEED_KMH,
    RATIO_EPSILON,
)

logger = get_logger(__name__)

FeatureValue = float | str


class RecentHistoryStore(Protocol):
    """Protocol for lightweight recent transaction history stores."""

    def get_user_history(self, account_id: str, before_unix_time: int) -> list[dict[str, Any]]:
        """Return prior transactions for `account_id` with `unix_time < before_unix_time`."""
        ...

    def get_merchant_count_24h(self, merchant: str, before_unix_time: int) -> int:
        """Return count of transactions at `merchant` in `[before_unix_time - 86400, before_unix_time - 1]`."""
        ...

    def record_transaction(self, txn: dict[str, Any]) -> None:
        """Append a newly observed transaction into the history store."""
        ...


def _parse_finite_float(value: Any) -> float | None:
    """Convert value to a finite Python float, returning None for null/bool/NaN/Inf/invalid."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        fval = float(value)
        return fval if math.isfinite(fval) else None
    if isinstance(value, str):
        s = value.strip()
        if not s:
            return None
        try:
            fval = float(s)
            return fval if math.isfinite(fval) else None
        except ValueError:
            return None
    return None


def _normalize_category_str(value: Any, default: str) -> str:
    """Normalize a categorical input value to a non-empty string with fallback."""
    if value is None or isinstance(value, bool):
        return default
    s = str(value).strip()
    return s if s else default


def _parse_iso_date(value: Any) -> date | None:
    """Fast ISO-8601 `YYYY-MM-DD` date parser returning None on invalid inputs."""
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        s = value.strip()
        if len(s) >= 10:
            try:
                return date.fromisoformat(s[:10])
            except ValueError:
                return None
    return None


def _parse_timestamp_utc(txn: dict[str, Any]) -> tuple[int | None, datetime | None]:
    """Resolve `(unix_time, event_timestamp_utc)` consistently across raw and canonical payloads."""
    # If raw Sparkov `trans_date_trans_time` is provided without canonical `event_timestamp`,
    # prefer parsing `trans_date_trans_time` in UTC to match Day 01 SparkovAdapter.
    raw_tdtt = txn.get("trans_date_trans_time")
    event_ts = txn.get("event_timestamp")
    unix_raw = txn.get("unix_time", txn.get("Time"))

    if event_ts is None and isinstance(raw_tdtt, str) and raw_tdtt.strip():
        dt = _parse_datetime_string_utc(raw_tdtt.strip())
        if dt is not None:
            return int(dt.timestamp()), dt

    if unix_raw is not None and not isinstance(unix_raw, bool):
        u_float = _parse_finite_float(unix_raw)
        if u_float is not None:
            u_int = int(round(u_float))
            return u_int, datetime.fromtimestamp(u_int, tz=UTC)

    for candidate in (event_ts, raw_tdtt):
        if isinstance(candidate, datetime):
            dt = candidate if candidate.tzinfo is not None else candidate.replace(tzinfo=UTC)
            dt_utc = dt.astimezone(UTC)
            return int(dt_utc.timestamp()), dt_utc
        if isinstance(candidate, str) and candidate.strip():
            dt = _parse_datetime_string_utc(candidate.strip())
            if dt is not None:
                return int(dt.timestamp()), dt

    return None, None


def _parse_datetime_string_utc(text: str) -> datetime | None:
    """Parse common ISO / Sparkov UTC timestamp strings quickly."""
    normalized = text[:-1] + "+00:00" if text.endswith("Z") else text
    if normalized.endswith(" UTC"):
        normalized = normalized[:-4] + "+00:00"
    try:
        dt = datetime.fromisoformat(normalized)
        if dt.tzinfo is None:
            return dt.replace(tzinfo=UTC)
        return dt.astimezone(UTC)
    except ValueError:
        return None


def haversine_distance_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute exact spherical Haversine distance in kilometers matching DuckDB SQL."""
    dlat = math.radians(lat2 - lat1) * 0.5
    dlon = math.radians(lon2 - lon1) * 0.5
    sin_dlat = math.sin(dlat)
    sin_dlon = math.sin(dlon)
    a = (
        sin_dlat * sin_dlat
        + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * sin_dlon * sin_dlon
    )
    return 2.0 * EARTH_RADIUS_KM * math.asin(min(1.0, math.sqrt(max(0.0, a))))


class InMemoryHistoryStore:
    """Fast O(K) in-memory recent-history store keyed by `account_id` and `merchant`."""

    def __init__(self, max_window_seconds: int = 604_800) -> None:
        self.max_window_seconds = max_window_seconds
        self._user_txns: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self._user_merchant_first_seen: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
        self._merchant_timestamps: dict[str, list[int]] = defaultdict(list)

    def record_transaction(self, txn: dict[str, Any]) -> None:
        """Record a transaction in memory and prune expired 7d/24h entries."""
        unix_ts, _ = _parse_timestamp_utc(txn)
        if unix_ts is None:
            return
        amt = _parse_finite_float(txn.get("amount", txn.get("amt")))
        if amt is None or amt < 0.0:
            return

        acct = _normalize_category_str(txn.get("account_id"), "")
        merch = _normalize_category_str(txn.get("merchant"), "UNKNOWN")
        mlat = _parse_finite_float(txn.get("merch_lat"))
        mlon = _parse_finite_float(txn.get("merch_long"))

        entry: dict[str, Any] = {
            "unix_time": unix_ts,
            "amount": amt,
            "merchant": merch,
            "merch_lat": mlat,
            "merch_long": mlon,
        }

        if acct:
            known = self._user_merchant_first_seen[acct]
            prev_first = known.get(merch)
            if prev_first is None or unix_ts < int(prev_first["unix_time"]):
                known[merch] = entry

            bucket = self._user_txns[acct]
            bucket.append(entry)
            cutoff = unix_ts - self.max_window_seconds
            # Keep all 7-day entries PLUS at least the single latest transaction
            if len(bucket) > 64 and bucket[0]["unix_time"] < cutoff:
                latest_prior = max(bucket, key=lambda r: int(r["unix_time"]))
                pruned = [r for r in bucket if int(r["unix_time"]) >= cutoff]
                if not pruned:
                    pruned = [latest_prior]
                self._user_txns[acct] = pruned

        m_bucket = self._merchant_timestamps[merch]
        m_bucket.append(unix_ts)
        m_cutoff = unix_ts - 86_400
        if len(m_bucket) > 128 and m_bucket[0] < m_cutoff:
            self._merchant_timestamps[merch] = [ts for ts in m_bucket if ts >= m_cutoff]

    def get_user_history(self, account_id: str, before_unix_time: int) -> list[dict[str, Any]]:
        """Return compact prior history (`unix_time < before_unix_time`) including merchant memory."""
        if not account_id:
            return []
        recent = [
            r for r in self._user_txns.get(account_id, ()) if int(r["unix_time"]) < before_unix_time
        ]
        recent_ids = {id(r) for r in recent}
        older_merchants = [
            entry
            for entry in self._user_merchant_first_seen.get(account_id, {}).values()
            if int(entry["unix_time"]) < before_unix_time and id(entry) not in recent_ids
        ]
        if not older_merchants:
            return recent
        combined = [*older_merchants, *recent]
        combined.sort(key=lambda r: int(r["unix_time"]))
        return combined

    def get_merchant_count_24h(self, merchant: str, before_unix_time: int) -> int:
        """Count strict trailing 24h transactions at `merchant` (`[t - 86400, t - 1]`)."""
        low = before_unix_time - 86_400
        return sum(
            1
            for ts in self._merchant_timestamps.get(merchant, ())
            if low <= ts < before_unix_time
        )


class SQLiteHistoryStore:
    """Lightweight SQLite-backed recent-history store for persistent single-node serving."""

    def __init__(self, db_path: Path | str = ":memory:") -> None:
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS txn_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                account_id TEXT NOT NULL,
                merchant TEXT NOT NULL,
                unix_time INTEGER NOT NULL,
                amount REAL NOT NULL,
                merch_lat REAL,
                merch_long REAL
            );
            """
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_acct_ts ON txn_history(account_id, unix_time);"
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_merch_ts ON txn_history(merchant, unix_time);"
        )
        self._conn.commit()

    def record_transaction(self, txn: dict[str, Any]) -> None:
        """Persist a transaction into SQLite history."""
        unix_ts, _ = _parse_timestamp_utc(txn)
        amt = _parse_finite_float(txn.get("amount", txn.get("amt")))
        if unix_ts is None or amt is None or amt < 0.0:
            return
        acct = _normalize_category_str(txn.get("account_id"), "")
        merch = _normalize_category_str(txn.get("merchant"), "UNKNOWN")
        mlat = _parse_finite_float(txn.get("merch_lat"))
        mlon = _parse_finite_float(txn.get("merch_long"))
        self._conn.execute(
            """
            INSERT INTO txn_history (account_id, merchant, unix_time, amount, merch_lat, merch_long)
            VALUES (?, ?, ?, ?, ?, ?);
            """,
            (acct, merch, unix_ts, amt, mlat, mlon),
        )
        self._conn.commit()

    def get_user_history(self, account_id: str, before_unix_time: int) -> list[dict[str, Any]]:
        """Query prior transactions for `account_id` strictly before `before_unix_time`."""
        if not account_id:
            return []
        cur = self._conn.execute(
            """
            SELECT unix_time, amount, merchant, merch_lat, merch_long
            FROM txn_history
            WHERE account_id = ? AND unix_time < ?
            ORDER BY unix_time ASC, id ASC;
            """,
            (account_id, before_unix_time),
        )
        return [
            {
                "unix_time": int(r[0]),
                "amount": float(r[1]),
                "merchant": str(r[2]),
                "merch_lat": float(r[3]) if r[3] is not None else None,
                "merch_long": float(r[4]) if r[4] is not None else None,
            }
            for r in cur.fetchall()
        ]

    def get_merchant_count_24h(self, merchant: str, before_unix_time: int) -> int:
        """Count strict trailing 24h transactions at `merchant`."""
        cur = self._conn.execute(
            """
            SELECT COUNT(*)
            FROM txn_history
            WHERE merchant = ? AND unix_time >= ? AND unix_time < ?;
            """,
            (merchant, before_unix_time - 86_400, before_unix_time),
        )
        row = cur.fetchone()
        return int(row[0]) if row is not None else 0

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        self._conn.close()


class OnlineFeatureTransformer:
    """Real-time single-transaction feature transformer with exact Part A DuckDB parity."""

    def __init__(
        self,
        dataset: DatasetName = "sparkov",
        *,
        settings: Settings | None = None,
        schema_path: Path | None = None,
        state_path: Path | None = None,
        history_store: RecentHistoryStore | None = None,
    ) -> None:
        cfg = settings or get_settings()
        self.dataset: DatasetName = dataset
        self.history_store: RecentHistoryStore | None = history_store

        resolved_schema_path = (
            schema_path or cfg.FEATURE_ARTIFACTS_DIR / f"{dataset}_feature_schema.json"
        )
        if not resolved_schema_path.exists():
            raise FileNotFoundError(
                f"Feature schema artifact not found: {resolved_schema_path}. "
                f"Run `python -m src.features.offline_builder --dataset {dataset}` first."
            )

        schema_doc = json.loads(resolved_schema_path.read_text(encoding="utf-8"))
        self.numeric_features: tuple[str, ...] = tuple(schema_doc["numeric_features"])
        self.categorical_features: tuple[str, ...] = tuple(schema_doc["categorical_features"])
        self.all_model_features: tuple[str, ...] = tuple(schema_doc["all_model_features"])
        self.feature_dtypes: dict[str, str] = dict(schema_doc["feature_dtypes"])

        # Load frozen train-only state from Parquet (preferred) or JSON
        default_parquet_state = cfg.FEATURE_ARTIFACTS_DIR / f"{dataset}_feature_state.parquet"
        default_json_state = cfg.FEATURE_ARTIFACTS_DIR / f"{dataset}_feature_state.json"
        resolved_state_path = state_path or (
            default_parquet_state if default_parquet_state.exists() else default_json_state
        )
        if not resolved_state_path.exists():
            raise FileNotFoundError(
                f"Feature state artifact not found: {resolved_state_path}. "
                f"Run `python -m src.features.offline_builder --dataset {dataset}` first."
            )

        self.global_prior_p0: float = 0.005
        self.laplace_smoothing_m: float = LAPLACE_SMOOTHING_M
        self.train_max_unix_time: int = 0
        self.cardholder_age_median: float = 40.0
        self.imputation_medians: dict[str, float] = {}
        self.merchant_fraud_rates: dict[str, float] = {}
        self.category_fraud_rates: dict[str, float] = {}

        self._load_feature_state(resolved_state_path)

        logger.info(
            "Initialized OnlineFeatureTransformer",
            extra={
                "dataset": self.dataset,
                "feature_count": len(self.all_model_features),
                "merchant_rates_loaded": len(self.merchant_fraud_rates),
                "category_rates_loaded": len(self.category_fraud_rates),
                "global_prior_p0": round(self.global_prior_p0, 6),
                "has_history_store": self.history_store is not None,
            },
        )

    def _load_feature_state(self, path: Path) -> None:
        """Populate in-memory O(1) lookup dictionaries from `.parquet` or `.json` state."""
        if path.suffix.lower() == ".parquet":
            df = pl.read_parquet(path)
            for row in df.iter_rows(named=True):
                stype = row["state_type"]
                key = str(row["entity_key"])
                val = float(row["numeric_value"]) if row["numeric_value"] is not None else 0.0
                if stype == "prior" and key == "global_prior_p0":
                    self.global_prior_p0 = val
                elif stype == "hyperparameter" and key == "laplace_smoothing_m":
                    self.laplace_smoothing_m = val
                elif stype == "cutoff" and key == "train_max_unix_time":
                    self.train_max_unix_time = int(val)
                elif stype == "demographic_fallback" and key == "cardholder_age_median":
                    self.cardholder_age_median = val
                elif stype == "imputation_median":
                    self.imputation_medians[key] = val
                elif stype == "merchant_fraud_rate":
                    self.merchant_fraud_rates[key] = val
                elif stype == "category_fraud_rate":
                    self.category_fraud_rates[key] = val
        else:
            doc = json.loads(path.read_text(encoding="utf-8"))
            self.global_prior_p0 = float(doc.get("global_prior_p0", 0.005))
            self.laplace_smoothing_m = float(doc.get("laplace_smoothing_m", LAPLACE_SMOOTHING_M))
            self.train_max_unix_time = int(doc.get("train_max_unix_time", 0))
            if doc.get("cardholder_age_median") is not None:
                self.cardholder_age_median = float(doc["cardholder_age_median"])
            self.imputation_medians = {
                str(k): float(v) for k, v in doc.get("imputation_medians", {}).items()
            }
            self.merchant_fraud_rates = {
                str(k): float(v) for k, v in doc.get("merchant_fraud_rates", {}).items()
            }
            self.category_fraud_rates = {
                str(k): float(v) for k, v in doc.get("category_fraud_rates", {}).items()
            }

    def transform_single(
        self,
        txn: dict[str, Any],
        user_history: list[dict[str, Any]] | None = None,
        merchant_recent_count_24h: int = 0,
    ) -> dict[str, FeatureValue]:
        """Compute an exact offline-parity feature dictionary in `< 5 ms` pure Python."""
        if self.dataset == "ulb":
            return self._transform_single_ulb(txn, user_history=user_history)
        return self._transform_single_sparkov(
            txn,
            user_history=user_history,
            merchant_recent_count_24h=merchant_recent_count_24h,
        )

    def _transform_single_sparkov(
        self,
        txn: dict[str, Any],
        *,
        user_history: list[dict[str, Any]] | None,
        merchant_recent_count_24h: int,
    ) -> dict[str, FeatureValue]:
        medians = self.imputation_medians
        p0 = self.global_prior_p0

        # 1. Base transaction values & graceful fallback to frozen train medians
        raw_amt = _parse_finite_float(txn.get("amount", txn.get("amt")))
        amount = raw_amt if (raw_amt is not None and raw_amt >= 0.0) else medians.get("amount", 0.0)

        raw_pop = _parse_finite_float(txn.get("city_pop"))
        city_pop = raw_pop if (raw_pop is not None and raw_pop >= 0.0) else medians.get("city_pop", 0.0)

        category = _normalize_category_str(txn.get("category"), "UNKNOWN")
        gender = _normalize_category_str(txn.get("gender"), "U")
        state = _normalize_category_str(txn.get("state"), "UNK")
        merchant = _normalize_category_str(txn.get("merchant"), "UNKNOWN")
        account_id = _normalize_category_str(txn.get("account_id"), "")

        unix_time, dt_utc = _parse_timestamp_utc(txn)
        if dt_utc is not None and unix_time is not None:
            txn_hour_int = dt_utc.hour
            txn_dow_int = dt_utc.weekday()
            event_date: date | None = dt_utc.date()
        else:
            txn_hour_int = int(round(medians.get("txn_hour", 12.0))) % 24
            txn_dow_int = int(round(medians.get("txn_dayofweek", 3.0))) % 7
            unix_time = self.train_max_unix_time
            event_date = None

        # Group 1: Temporal, cyclical, demographic & amount features
        txn_hour = float(txn_hour_int)
        txn_dayofweek = float(txn_dow_int)
        is_weekend = 1.0 if txn_dow_int >= 5 else 0.0
        is_night_txn = 1.0 if 0 <= txn_hour_int <= 5 else 0.0

        hour_angle = 2.0 * math.pi * txn_hour / 24.0
        dow_angle = 2.0 * math.pi * txn_dayofweek / 7.0
        hour_sin = math.sin(hour_angle)
        hour_cos = math.cos(hour_angle)
        dow_sin = math.sin(dow_angle)
        dow_cos = math.cos(dow_angle)

        dob_date = _parse_iso_date(txn.get("dob"))
        if dob_date is not None and event_date is not None:
            raw_age = (event_date - dob_date).days / 365.25
            if 10.0 <= raw_age <= 120.0:
                cardholder_age = max(18.0, min(100.0, raw_age))
            else:
                cardholder_age = max(18.0, min(100.0, self.cardholder_age_median))
        else:
            cardholder_age = max(18.0, min(100.0, self.cardholder_age_median))

        log_amount = math.log(1.0 + amount)
        amount_cents_is_round = 1.0 if abs(amount - round(amount)) < 1e-6 else 0.0

        # Resolve history source if `user_history` was omitted and a store is attached
        if user_history is None and self.history_store is not None:
            history_seq = self.history_store.get_user_history(account_id, unix_time)
            if merchant_recent_count_24h == 0:
                merchant_recent_count_24h = self.history_store.get_merchant_count_24h(
                    merchant, unix_time
                )
        else:
            history_seq = user_history or ()

        # Group 2 & Group 3: Single-pass O(K) strict trailing windows (`h_unix < unix_time`) & lags
        c_1h = c_6h = c_24h = c_7d = 0
        s_1h = s_6h = s_24h = s_7d = 0.0
        mx_1h = mx_6h = mx_24h = mx_7d = 0.0

        last_unix: int | None = None
        last_amt: float = 0.0
        last_mlat: float | None = None
        last_mlon: float | None = None
        seen_curr_merchant = False

        for h in history_seq:
            h_unix, _ = _parse_timestamp_utc(h)
            if h_unix is None or h_unix >= unix_time:
                continue

            h_merch = _normalize_category_str(h.get("merchant"), "UNKNOWN")
            if h_merch == merchant:
                seen_curr_merchant = True

            h_amt = _parse_finite_float(h.get("amount", h.get("amt")))
            valid_amt = h_amt if (h_amt is not None and h_amt >= 0.0) else None

            if last_unix is None or h_unix >= last_unix:
                last_unix = h_unix
                last_amt = valid_amt if valid_amt is not None else 0.0
                last_mlat = _parse_finite_float(h.get("merch_lat"))
                last_mlon = _parse_finite_float(h.get("merch_long"))

            dt_sec = unix_time - h_unix
            if valid_amt is not None and dt_sec <= 604_800:
                c_7d += 1
                s_7d += valid_amt
                if c_7d == 1 or valid_amt > mx_7d:
                    mx_7d = valid_amt
                if dt_sec <= 86_400:
                    c_24h += 1
                    s_24h += valid_amt
                    if c_24h == 1 or valid_amt > mx_24h:
                        mx_24h = valid_amt
                    if dt_sec <= 21_600:
                        c_6h += 1
                        s_6h += valid_amt
                        if c_6h == 1 or valid_amt > mx_6h:
                            mx_6h = valid_amt
                        if dt_sec <= 3_600:
                            c_1h += 1
                            s_1h += valid_amt
                            if c_1h == 1 or valid_amt > mx_1h:
                                mx_1h = valid_amt

        mean_1h = (s_1h / c_1h) if c_1h > 0 else 0.0
        mean_6h = (s_6h / c_6h) if c_6h > 0 else 0.0
        mean_24h = (s_24h / c_24h) if c_24h > 0 else 0.0
        mean_7d = (s_7d / c_7d) if c_7d > 0 else 0.0

        amt_to_24h_mean_ratio = 1.0 if c_24h == 0 else amount / (mean_24h + RATIO_EPSILON)
        amt_to_7d_mean_ratio = 1.0 if c_7d == 0 else amount / (mean_7d + RATIO_EPSILON)

        # Sequential lags & Haversine impossible-travel geospatial features
        lat = _parse_finite_float(txn.get("lat"))
        lon = _parse_finite_float(txn.get("long"))
        mlat = _parse_finite_float(txn.get("merch_lat"))
        mlon = _parse_finite_float(txn.get("merch_long"))

        if lat is not None and lon is not None and mlat is not None and mlon is not None:
            home_to_merch_km = haversine_distance_km(lat, lon, mlat, mlon)
        else:
            home_to_merch_km = medians.get("home_to_merch_km", 0.0)

        if last_unix is None:
            is_first_txn = 1.0
            seconds_since_last_txn = MAX_SECONDS_SINCE_LAST_TXN
            prev_amount = 0.0
            amt_diff_from_prev = 0.0
            prev_merch_to_curr_merch_km = 0.0
            implied_travel_speed_kmh = 0.0
        else:
            is_first_txn = 0.0
            seconds_since_last_txn = min(
                max(float(unix_time - last_unix), 0.0),
                MAX_SECONDS_SINCE_LAST_TXN,
            )
            prev_amount = last_amt
            amt_diff_from_prev = amount - last_amt
            if (
                last_mlat is not None
                and last_mlon is not None
                and mlat is not None
                and mlon is not None
            ):
                prev_merch_to_curr_merch_km = haversine_distance_km(
                    last_mlat, last_mlon, mlat, mlon
                )
            else:
                prev_merch_to_curr_merch_km = 0.0

            hours_elapsed = max(seconds_since_last_txn / 3600.0, 1.0 / 60.0)
            implied_travel_speed_kmh = min(
                prev_merch_to_curr_merch_km / hours_elapsed,
                MAX_TRAVEL_SPEED_KMH,
            )

        is_new_merchant_for_user = 0.0 if seen_curr_merchant else 1.0

        # Group 4: Frozen train-only entity risk lookup with global prior p0 fallback
        merchant_fraud_rate = self.merchant_fraud_rates.get(merchant, p0)
        category_fraud_rate = self.category_fraud_rates.get(category, p0)
        m_cnt_raw = _parse_finite_float(merchant_recent_count_24h)
        merchant_txn_count_24h = (
            float(max(0, int(round(m_cnt_raw)))) if m_cnt_raw is not None else 0.0
        )

        computed: dict[str, FeatureValue] = {
            "amount": amount,
            "city_pop": city_pop,
            "txn_hour": txn_hour,
            "txn_dayofweek": txn_dayofweek,
            "is_weekend": is_weekend,
            "is_night_txn": is_night_txn,
            "hour_sin": hour_sin,
            "hour_cos": hour_cos,
            "dow_sin": dow_sin,
            "dow_cos": dow_cos,
            "cardholder_age": cardholder_age,
            "log_amount": log_amount,
            "amount_cents_is_round": amount_cents_is_round,
            "txn_count_1h": float(c_1h),
            "amt_sum_1h": s_1h,
            "amt_mean_1h": mean_1h,
            "amt_max_1h": mx_1h,
            "txn_count_6h": float(c_6h),
            "amt_sum_6h": s_6h,
            "amt_mean_6h": mean_6h,
            "amt_max_6h": mx_6h,
            "txn_count_24h": float(c_24h),
            "amt_sum_24h": s_24h,
            "amt_mean_24h": mean_24h,
            "amt_max_24h": mx_24h,
            "txn_count_7d": float(c_7d),
            "amt_sum_7d": s_7d,
            "amt_mean_7d": mean_7d,
            "amt_max_7d": mx_7d,
            "amt_to_24h_mean_ratio": amt_to_24h_mean_ratio,
            "amt_to_7d_mean_ratio": amt_to_7d_mean_ratio,
            "is_first_txn": is_first_txn,
            "seconds_since_last_txn": seconds_since_last_txn,
            "prev_amount": prev_amount,
            "amt_diff_from_prev": amt_diff_from_prev,
            "is_new_merchant_for_user": is_new_merchant_for_user,
            "home_to_merch_km": home_to_merch_km,
            "prev_merch_to_curr_merch_km": prev_merch_to_curr_merch_km,
            "implied_travel_speed_kmh": implied_travel_speed_kmh,
            "merchant_fraud_rate": merchant_fraud_rate,
            "category_fraud_rate": category_fraud_rate,
            "merchant_txn_count_24h": merchant_txn_count_24h,
            "category": category,
            "gender": gender,
            "state": state,
        }

        # Emit strictly in the exact feature schema order
        return {col: computed[col] for col in self.all_model_features}

    def _transform_single_ulb(
        self,
        txn: dict[str, Any],
        *,
        user_history: list[dict[str, Any]] | None,
    ) -> dict[str, FeatureValue]:
        medians = self.imputation_medians
        raw_amt = _parse_finite_float(txn.get("amount", txn.get("Amount")))
        amount = raw_amt if (raw_amt is not None and raw_amt >= 0.0) else medians.get("amount", 0.0)

        unix_time, dt_utc = _parse_timestamp_utc(txn)
        if dt_utc is not None and unix_time is not None:
            txn_hour_int = dt_utc.hour
            txn_dow_int = dt_utc.weekday()
        else:
            txn_hour_int = int(round(medians.get("txn_hour", 0.0))) % 24
            txn_dow_int = int(round(medians.get("txn_dayofweek", 3.0))) % 7
            unix_time = self.train_max_unix_time

        txn_hour = float(txn_hour_int)
        txn_dayofweek = float(txn_dow_int)
        is_weekend = 1.0 if txn_dow_int >= 5 else 0.0
        is_night_txn = 1.0 if 0 <= txn_hour_int <= 5 else 0.0

        hour_angle = 2.0 * math.pi * txn_hour / 24.0
        dow_angle = 2.0 * math.pi * txn_dayofweek / 7.0

        c_1h = c_6h = c_24h = 0
        s_1h = s_6h = s_24h = 0.0
        for h in user_history or ():
            h_unix, _ = _parse_timestamp_utc(h)
            if h_unix is None or h_unix >= unix_time:
                continue
            h_amt = _parse_finite_float(h.get("amount", h.get("Amount")))
            if h_amt is None or h_amt < 0.0:
                continue
            dt_sec = unix_time - h_unix
            if dt_sec <= 86_400:
                c_24h += 1
                s_24h += h_amt
                if dt_sec <= 21_600:
                    c_6h += 1
                    s_6h += h_amt
                    if dt_sec <= 3_600:
                        c_1h += 1
                        s_1h += h_amt

        mean_1h = (s_1h / c_1h) if c_1h > 0 else 0.0
        mean_6h = (s_6h / c_6h) if c_6h > 0 else 0.0
        mean_24h = (s_24h / c_24h) if c_24h > 0 else 0.0
        ratio_24h = 1.0 if c_24h == 0 else amount / (mean_24h + RATIO_EPSILON)

        computed: dict[str, FeatureValue] = {
            "amount": amount,
            "txn_hour": txn_hour,
            "txn_dayofweek": txn_dayofweek,
            "is_weekend": is_weekend,
            "is_night_txn": is_night_txn,
            "hour_sin": math.sin(hour_angle),
            "hour_cos": math.cos(hour_angle),
            "dow_sin": math.sin(dow_angle),
            "dow_cos": math.cos(dow_angle),
            "log_amount": math.log(1.0 + amount),
            "amount_cents_is_round": 1.0 if abs(amount - round(amount)) < 1e-6 else 0.0,
            "global_txn_count_1h": float(c_1h),
            "global_amt_mean_1h": mean_1h,
            "global_txn_count_6h": float(c_6h),
            "global_amt_mean_6h": mean_6h,
            "global_txn_count_24h": float(c_24h),
            "global_amt_mean_24h": mean_24h,
            "amt_to_global_24h_mean_ratio": ratio_24h,
        }
        for v_idx in range(1, 29):
            v_key = f"V{v_idx}"
            raw_v = _parse_finite_float(txn.get(v_key))
            computed[v_key] = raw_v if raw_v is not None else medians.get(v_key, 0.0)

        return {col: computed[col] for col in self.all_model_features}
