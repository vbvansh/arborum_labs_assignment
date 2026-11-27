"""Daily incremental pipeline checks, failure recovery, and as-of version reconstruction.

Supports Interview 1 operational walkthroughs:
1. Detecting missing 15-minute delivery intervals, missing values, or duplicates.
2. Tracking pipeline runs (`pipeline_runs`) for safe, idempotent recovery after failure.
3. Maintaining an append-only Silver revision log (`silver_iex_dam_national_history`)
   so corrections update the current Gold table while earlier forecasts remain
   100% reproducible via `reconstruct_iex_as_of(as_of_utc)`.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from config.settings import BLOCKS_PER_DAY, EXPECTED_INTERVALS, SQLITE_DB_PATH


def check_iex_health(db_path: Path = SQLITE_DB_PATH) -> dict[str, Any]:
    """Audit Silver IEX tables for completeness, missing blocks, nulls, and duplicates."""
    with sqlite3.connect(db_path) as conn:
        nat = pd.read_sql("SELECT * FROM silver_iex_dam_national", conn)
        area = pd.read_sql("SELECT * FROM silver_iex_dam_area_volume", conn)

    day_counts = nat.groupby("delivery_date_ist")["time_block_index"].count()
    incomplete_days = day_counts[day_counts != BLOCKS_PER_DAY].to_dict()

    missing_intervals = nat.loc[nat["is_missing_interval"] == 1, "interval_id"].tolist()
    missing_values = nat.loc[nat["is_missing_value"] == 1, "interval_id"].tolist()
    duplicate_intervals = nat.loc[nat["is_duplicate_interval"] == 1, "interval_id"].tolist()

    # Cross-check: sum of 13 bid-area buy_mw matches Final Scheduled Volume (post-curtailment)
    area_sums = area.groupby("interval_id", as_index=False)["buy_mw"].sum().rename(columns={"buy_mw": "area_buy_sum_mw"})
    joined = nat[["interval_id", "mcv_mw", "final_scheduled_volume_mw"]].merge(area_sums, on="interval_id", how="inner")
    max_sched_diff_mw = float((joined["final_scheduled_volume_mw"] - joined["area_buy_sum_mw"]).abs().max()) if not joined.empty else 0.0
    curtailed_intervals = int(((joined["mcv_mw"] - joined["final_scheduled_volume_mw"]).abs() > 0.1).sum()) if not joined.empty else 0

    return {
        "national_row_count": len(nat),
        "expected_intervals": EXPECTED_INTERVALS,
        "distinct_days": int(nat["delivery_date_ist"].nunique()),
        "incomplete_days": incomplete_days,
        "missing_interval_count": len(missing_intervals),
        "missing_interval_ids": missing_intervals[:10],
        "missing_value_count": len(missing_values),
        "duplicate_interval_count": len(duplicate_intervals),
        "area_row_count": len(area),
        "max_sched_vs_area_diff_mw": round(max_sched_diff_mw, 4),
        "curtailed_or_split_intervals": curtailed_intervals,
        "healthy": (
            len(nat) == EXPECTED_INTERVALS
            and len(incomplete_days) == 0
            and len(missing_intervals) == 0
            and len(missing_values) == 0
            and len(duplicate_intervals) == 0
            and max_sched_diff_mw < 0.01
        ),
    }


def init_revision_history(db_path: Path = SQLITE_DB_PATH) -> int:
    """Seed SCD Type-2 revision log from current Silver IEX national table if empty."""
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS silver_iex_dam_national_history (
                interval_id TEXT NOT NULL,
                delivery_date_ist TEXT NOT NULL,
                mcv_mw REAL,
                mcp_rs_per_mwh REAL,
                record_version INTEGER NOT NULL,
                bronze_asset_id TEXT NOT NULL,
                valid_from_utc TEXT NOT NULL,
                valid_to_utc TEXT,
                PRIMARY KEY (interval_id, record_version)
            )
            """
        )
        existing = conn.execute("SELECT COUNT(*) FROM silver_iex_dam_national_history").fetchone()[0]
        if existing == 0:
            conn.execute(
                """
                INSERT INTO silver_iex_dam_national_history (
                    interval_id, delivery_date_ist, mcv_mw, mcp_rs_per_mwh,
                    record_version, bronze_asset_id, valid_from_utc, valid_to_utc
                )
                SELECT
                    interval_id,
                    delivery_date_ist,
                    mcv_mw,
                    mcp_rs_per_mwh,
                    COALESCE(record_version, 1),
                    bronze_asset_id,
                    bronze_retrieved_at_utc,
                    NULL
                FROM silver_iex_dam_national
                """
            )
        conn.commit()
        count = conn.execute("SELECT COUNT(*) FROM silver_iex_dam_national_history").fetchone()[0]
    return int(count)


def apply_iex_correction(
    db_path: Path,
    interval_id: str,
    new_mcp_rs_per_mwh: float,
    new_mcv_mw: float,
    new_bronze_asset_id: str,
    effective_utc: str,
) -> int:
    """Apply a source revision without erasing prior versions (SCD Type-2)."""
    with sqlite3.connect(db_path) as conn:
        cur_row = conn.execute(
            """
            SELECT delivery_date_ist, record_version
            FROM silver_iex_dam_national_history
            WHERE interval_id = ? AND valid_to_utc IS NULL
            """,
            (interval_id,),
        ).fetchone()
        if not cur_row:
            raise KeyError(f"Active interval not found in history: {interval_id}")

        delivery_date_ist, cur_ver = cur_row
        next_ver = int(cur_ver) + 1

        # Close prior active version
        conn.execute(
            """
            UPDATE silver_iex_dam_national_history
            SET valid_to_utc = ?
            WHERE interval_id = ? AND valid_to_utc IS NULL
            """,
            (effective_utc, interval_id),
        )
        # Insert new active version
        conn.execute(
            """
            INSERT INTO silver_iex_dam_national_history (
                interval_id, delivery_date_ist, mcv_mw, mcp_rs_per_mwh,
                record_version, bronze_asset_id, valid_from_utc, valid_to_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, NULL)
            """,
            (
                interval_id,
                delivery_date_ist,
                new_mcv_mw,
                new_mcp_rs_per_mwh,
                next_ver,
                new_bronze_asset_id,
                effective_utc,
            ),
        )
        # Update current Silver and Gold tables
        conn.execute(
            """
            UPDATE silver_iex_dam_national
            SET mcp_rs_per_mwh = ?, mcv_mw = ?, mcv_mwh = ?,
                record_version = ?, bronze_asset_id = ?
            WHERE interval_id = ?
            """,
            (new_mcp_rs_per_mwh, new_mcv_mw, round(new_mcv_mw * 0.25, 4), next_ver, new_bronze_asset_id, interval_id),
        )
        conn.execute(
            """
            UPDATE gold_mcp_features
            SET target_mcp_rs_per_mwh = ?, iex_bronze_asset_id = ?
            WHERE interval_id = ?
            """,
            (new_mcp_rs_per_mwh, new_bronze_asset_id, interval_id),
        )
        conn.commit()
    return next_ver


def reconstruct_iex_as_of(db_path: Path, as_of_utc: str) -> pd.DataFrame:
    """Reconstruct the exact Silver IEX national view known at `as_of_utc`."""
    with sqlite3.connect(db_path) as conn:
        return pd.read_sql(
            """
            SELECT interval_id, delivery_date_ist, mcv_mw, mcp_rs_per_mwh,
                   record_version, bronze_asset_id, valid_from_utc, valid_to_utc
            FROM silver_iex_dam_national_history
            WHERE valid_from_utc <= ?
              AND (valid_to_utc IS NULL OR valid_to_utc > ?)
            ORDER BY interval_id
            """,
            conn,
            params=(as_of_utc, as_of_utc),
        )


def log_pipeline_run(
    db_path: Path,
    run_id: str,
    stage: str,
    status: str,
    notes: str = "",
) -> None:
    """Record pipeline execution state for idempotent recovery after failure."""
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS pipeline_runs (
                run_id TEXT PRIMARY KEY,
                stage TEXT NOT NULL,
                status TEXT NOT NULL,
                updated_at_utc TEXT NOT NULL,
                notes TEXT
            )
            """
        )
        conn.execute(
            """
            INSERT INTO pipeline_runs (run_id, stage, status, updated_at_utc, notes)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(run_id) DO UPDATE SET
                stage = excluded.stage,
                status = excluded.status,
                updated_at_utc = excluded.updated_at_utc,
                notes = excluded.notes
            """,
            (run_id, stage, status, now_utc, notes),
        )
        conn.commit()


if __name__ == "__main__":
    hist_cnt = init_revision_history()
    health = check_iex_health()
    print("Revision history rows:", hist_cnt)
    print("IEX health report:", health)
