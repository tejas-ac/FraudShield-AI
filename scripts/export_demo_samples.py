"""Export 50 genuine held-out Sparkov test samples (25 fraud + 25 legit) for live replay.

Extracts raw transaction payloads, compact prior `user_history` (`hist.unix_time < txn.unix_time`),
`merchant_recent_count_24h`, and offline reference features from `test_features.parquet`,
verifies 100% offline-online parity via `OnlineFeatureTransformer`, and saves
`artifacts/demo_samples.json` for the Day 8 Live Transaction Simulator.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import duckdb

from src.config import DatasetName, Settings, get_logger, get_settings
from src.features.online_transformer import OnlineFeatureTransformer

logger = get_logger(__name__)


def _sql_quote_path(path: Path) -> str:
    escaped = path.resolve().as_posix().replace("'", "''")
    return f"'{escaped}'"


def export_demo_samples(
    dataset: DatasetName = "sparkov",
    *,
    n_fraud: int = 25,
    n_legit: int = 25,
    output_path: Path | None = None,
    settings: Settings | None = None,
    parity_tol: float = 1e-6,
) -> Path:
    """Extract `n_fraud + n_legit` held-out test samples with prior history and verify parity."""
    if dataset != "sparkov":
        raise ValueError("Demo sample export with rich cardholder history requires dataset='sparkov'.")

    cfg = settings or get_settings()
    cfg.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    resolved_output = output_path or (cfg.ARTIFACTS_DIR / "demo_samples.json")

    processed_dir = cfg.processed_dataset_dir(dataset)
    features_dir = cfg.features_dataset_dir(dataset)

    train_raw = processed_dir / "train.parquet"
    val_raw = processed_dir / "val.parquet"
    test_raw = processed_dir / "test.parquet"
    test_feat = features_dir / "test_features.parquet"

    for p in (train_raw, val_raw, test_raw, test_feat):
        if not p.exists():
            raise FileNotFoundError(f"Required input Parquet not found: {p}")

    transformer = OnlineFeatureTransformer(dataset=dataset, settings=cfg)
    model_features = list(transformer.all_model_features)

    con = duckdb.connect(database=":memory:")
    con.execute("SET TimeZone = 'UTC';")
    try:
        # Pair raw test rows 1-to-1 with engineered test_features rows by row position
        con.execute(
            f"""
            CREATE TEMP VIEW raw_test_numbered AS
            SELECT ROW_NUMBER() OVER () AS row_pos, *
            FROM read_parquet({_sql_quote_path(test_raw)});
            """
        )
        con.execute(
            f"""
            CREATE TEMP VIEW feat_test_numbered AS
            SELECT ROW_NUMBER() OVER () AS row_pos, *
            FROM read_parquet({_sql_quote_path(test_feat)});
            """
        )

        # Pick 25 diverse confirmed frauds + 25 diverse legitimate test transactions
        # evenly spaced across the held-out test timeline
        con.execute(
            f"""
            CREATE TEMP TABLE selected_test_rows AS
            WITH paired AS (
                SELECT
                    r.row_pos,
                    r.event_timestamp,
                    r.unix_time,
                    r.account_id,
                    r.merchant,
                    r.category,
                    r.amount,
                    r.lat,
                    r.long,
                    r.merch_lat,
                    r.merch_long,
                    r.city_pop,
                    r.dob,
                    r.gender,
                    r.state,
                    r.zip,
                    r.target,
                    COUNT(*) OVER (PARTITION BY r.account_id, r.unix_time) AS same_sec_acct_cnt
                FROM raw_test_numbered r
                INNER JOIN feat_test_numbered f
                    ON r.row_pos = f.row_pos
                WHERE r.unix_time = f.unix_time
                  AND r.account_id = f.account_id
                  AND ABS(r.amount - f.amount) < 1e-9
            ),
            frauds_ranked AS (
                SELECT
                    *,
                    ROW_NUMBER() OVER (ORDER BY unix_time ASC, row_pos ASC) AS rk,
                    COUNT(*) OVER () AS total_cls
                FROM paired
                WHERE target = 1 AND same_sec_acct_cnt = 1
            ),
            legits_ranked AS (
                SELECT
                    *,
                    ROW_NUMBER() OVER (ORDER BY unix_time ASC, row_pos ASC) AS rk,
                    COUNT(*) OVER () AS total_cls
                FROM paired
                WHERE target = 0 AND same_sec_acct_cnt = 1
            ),
            sampled_frauds AS (
                SELECT * EXCLUDE (rk, total_cls, same_sec_acct_cnt)
                FROM frauds_ranked
                QUALIFY ROW_NUMBER() OVER (
                    PARTITION BY LEAST({int(n_fraud)}, GREATEST(1, CAST(CEIL(rk * {int(n_fraud)}.0 / total_cls) AS INTEGER)))
                    ORDER BY amount DESC, unix_time ASC
                ) = 1
                LIMIT {int(n_fraud)}
            ),
            sampled_legits AS (
                SELECT * EXCLUDE (rk, total_cls, same_sec_acct_cnt)
                FROM legits_ranked
                QUALIFY ROW_NUMBER() OVER (
                    PARTITION BY LEAST({int(n_legit)}, GREATEST(1, CAST(CEIL(rk * {int(n_legit)}.0 / total_cls) AS INTEGER)))
                    ORDER BY unix_time ASC
                ) = 1
                LIMIT {int(n_legit)}
            )
            SELECT * FROM sampled_frauds
            UNION ALL
            SELECT * FROM sampled_legits
            ORDER BY target DESC, unix_time ASC, row_pos ASC;
            """
        )

        selected_cur = con.execute("SELECT * FROM selected_test_rows ORDER BY target DESC, unix_time ASC;")
        selected_cols = [d[0] for d in selected_cur.description]
        selected_rows = [dict(zip(selected_cols, r, strict=True)) for r in selected_cur.fetchall()]

        actual_frauds = sum(1 for r in selected_rows if int(r["target"]) == 1)
        actual_legits = sum(1 for r in selected_rows if int(r["target"]) == 0)
        if actual_frauds != n_fraud or actual_legits != n_legit:
            raise ValueError(
                f"Expected {n_fraud} fraud + {n_legit} legit samples; "
                f"got {actual_frauds} fraud + {actual_legits} legit."
            )

        # Build unlabeled full timeline view strictly for sampled accounts & merchants
        con.execute(
            f"""
            CREATE TEMP VIEW full_unlabeled_history AS
            SELECT unix_time, account_id, merchant, amount, merch_lat, merch_long
            FROM read_parquet({_sql_quote_path(train_raw)})
            UNION ALL
            SELECT unix_time, account_id, merchant, amount, merch_lat, merch_long
            FROM read_parquet({_sql_quote_path(val_raw)})
            UNION ALL
            SELECT unix_time, account_id, merchant, amount, merch_lat, merch_long
            FROM read_parquet({_sql_quote_path(test_raw)});
            """
        )

        # Fetch compact parity-complete prior user history for every selected row in one SQL query:
        #   1) All prior txns within 7 days ([t - 604800, t - 1])
        #   2) The single most recent prior txn (< t) if older than 7 days
        #   3) At least 1 prior txn at the same merchant (< t) if visited > 7 days ago
        hist_rows = con.execute(
            """
            WITH candidate_hist AS (
                SELECT
                    s.row_pos AS sample_row_pos,
                    s.unix_time AS sample_unix_time,
                    s.merchant AS sample_merchant,
                    h.unix_time,
                    h.amount,
                    h.merchant,
                    h.merch_lat,
                    h.merch_long,
                    ROW_NUMBER() OVER (
                        PARTITION BY s.row_pos
                        ORDER BY h.unix_time DESC
                    ) AS recency_rk,
                    ROW_NUMBER() OVER (
                        PARTITION BY s.row_pos, h.merchant
                        ORDER BY h.unix_time ASC
                    ) AS same_merch_rk
                FROM selected_test_rows s
                INNER JOIN full_unlabeled_history h
                    ON s.account_id = h.account_id
                   AND h.unix_time < s.unix_time
            )
            SELECT
                sample_row_pos,
                unix_time,
                amount,
                merchant,
                merch_lat,
                merch_long
            FROM candidate_hist
            WHERE (sample_unix_time - unix_time) <= 604800
               OR recency_rk = 1
               OR (merchant = sample_merchant AND same_merch_rk = 1)
            ORDER BY sample_row_pos ASC, unix_time ASC;
            """
        ).fetchall()

        history_by_pos: dict[int, list[dict[str, Any]]] = {int(r["row_pos"]): [] for r in selected_rows}
        for sample_pos, u_ts, amt, merch, m_lat, m_lon in hist_rows:
            history_by_pos[int(sample_pos)].append(
                {
                    "unix_time": int(u_ts),
                    "amount": float(amt),
                    "merchant": str(merch),
                    "merch_lat": float(m_lat) if m_lat is not None else None,
                    "merch_long": float(m_lon) if m_lon is not None else None,
                }
            )

        # Fetch offline engineered feature vectors for the selected rows
        feat_proj = ", ".join(["f.row_pos", *[f"f.{c}" for c in model_features]])
        feat_cur = con.execute(
            f"""
            SELECT {feat_proj}
            FROM feat_test_numbered f
            INNER JOIN selected_test_rows s ON f.row_pos = s.row_pos;
            """
        )
        feat_cols = [d[0] for d in feat_cur.description]
        offline_by_pos: dict[int, dict[str, Any]] = {}
        for row_tuple in feat_cur.fetchall():
            d = dict(zip(feat_cols, row_tuple, strict=True))
            pos = int(d.pop("row_pos"))
            offline_by_pos[pos] = {
                k: (float(v) if isinstance(v, (int, float)) else str(v))
                for k, v in d.items()
            }

        samples_out: list[dict[str, Any]] = []
        max_observed_diff = 0.0

        for idx, raw in enumerate(selected_rows, start=1):
            pos = int(raw["row_pos"])
            offline_feats = offline_by_pos[pos]
            user_hist = history_by_pos[pos]
            merch_24h_cnt = int(round(float(offline_feats["merchant_txn_count_24h"])))

            ts_val = raw["event_timestamp"]
            if isinstance(ts_val, datetime):
                ts_iso = ts_val.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
            else:
                ts_iso = datetime.fromtimestamp(int(raw["unix_time"]), tz=UTC).strftime(
                    "%Y-%m-%dT%H:%M:%SZ"
                )

            raw_txn_payload: dict[str, Any] = {
                "event_timestamp": ts_iso,
                "unix_time": int(raw["unix_time"]),
                "account_id": str(raw["account_id"]),
                "merchant": str(raw["merchant"]),
                "category": str(raw["category"]),
                "amount": float(raw["amount"]),
                "lat": float(raw["lat"]),
                "long": float(raw["long"]),
                "merch_lat": float(raw["merch_lat"]),
                "merch_long": float(raw["merch_long"]),
                "city_pop": int(raw["city_pop"]),
                "dob": str(raw["dob"]),
                "gender": str(raw["gender"]),
                "state": str(raw["state"]),
                "zip": str(raw["zip"]),
            }

            # Verify online vs offline parity across all 45 model features
            online_feats = transformer.transform_single(
                raw_txn_payload,
                user_history=user_hist,
                merchant_recent_count_24h=merch_24h_cnt,
            )

            if list(online_feats.keys()) != model_features:
                raise AssertionError("Online feature key order mismatch against feature_schema.json")

            for f_name in model_features:
                v_off = offline_feats[f_name]
                v_on = online_feats[f_name]
                if isinstance(v_off, str) or isinstance(v_on, str):
                    if str(v_off) != str(v_on):
                        raise AssertionError(
                            f"Categorical parity mismatch on sample #{idx} `{f_name}`: "
                            f"offline={v_off!r} vs online={v_on!r}"
                        )
                else:
                    diff = abs(float(v_off) - float(v_on))
                    max_observed_diff = max(max_observed_diff, diff)
                    if not math.isclose(float(v_off), float(v_on), rel_tol=parity_tol, abs_tol=parity_tol):
                        raise AssertionError(
                            f"Numeric parity mismatch on sample #{idx} (row_pos={pos}) `{f_name}`: "
                            f"offline={v_off} vs online={v_on} (diff={diff})"
                        )

            target_int = int(raw["target"])
            samples_out.append(
                {
                    "sample_id": f"demo_{idx:03d}",
                    "test_row_pos": pos,
                    "split": "test",
                    "ground_truth_target": target_int,
                    "label": "FRAUD" if target_int == 1 else "LEGITIMATE",
                    "raw_transaction": raw_txn_payload,
                    "user_history": user_hist,
                    "merchant_recent_count_24h": merch_24h_cnt,
                    "expected_offline_features": offline_feats,
                }
            )

        payload: dict[str, Any] = {
            "dataset": dataset,
            "generated_at_utc": datetime.now(tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "total_samples": len(samples_out),
            "fraud_samples": actual_frauds,
            "legitimate_samples": actual_legits,
            "parity_verified": True,
            "max_abs_feature_diff": max_observed_diff,
            "feature_names": model_features,
            "samples": samples_out,
        }
        resolved_output.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        logger.info(
            "Exported parity-verified held-out demo samples",
            extra={
                "output_path": str(resolved_output),
                "total_samples": len(samples_out),
                "fraud_samples": actual_frauds,
                "legitimate_samples": actual_legits,
                "max_abs_feature_diff": max_observed_diff,
            },
        )
        return resolved_output
    finally:
        con.close()


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for `python scripts/export_demo_samples.py`."""
    parser = argparse.ArgumentParser(
        description="Export 50 held-out Sparkov test samples (25 fraud + 25 legit) to artifacts/demo_samples.json."
    )
    parser.add_argument("--n-fraud", type=int, default=25, help="Number of confirmed fraud samples.")
    parser.add_argument("--n-legit", type=int, default=25, help="Number of legitimate samples.")
    args = parser.parse_args(argv)
    export_demo_samples("sparkov", n_fraud=args.n_fraud, n_legit=args.n_legit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
