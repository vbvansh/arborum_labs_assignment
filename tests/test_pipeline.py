"""End-to-end tests for the IEX DAM + Weather Data Lake."""

from __future__ import annotations

import shutil
import sqlite3
from pathlib import Path

import pandas as pd

from config.settings import EXPECTED_INTERVALS, GOLD_DIR, SILVER_DIR, SQLITE_DB_PATH
from src.bronze_ingest import load_manifest_rows, register_bronze_file
from src.pipeline_check import (
    apply_iex_correction,
    check_iex_health,
    init_revision_history,
    reconstruct_iex_as_of,
)


def test_iex_national_completeness() -> None:
    health = check_iex_health(SQLITE_DB_PATH)
    assert health["national_row_count"] == EXPECTED_INTERVALS
    assert health["distinct_days"] == 90
    assert health["missing_interval_count"] == 0
    assert health["missing_value_count"] == 0
    assert health["duplicate_interval_count"] == 0
    assert health["max_sched_vs_area_diff_mw"] < 0.01
    assert health["healthy"] is True


def test_gold_schema_and_no_leakage() -> None:
    gold = pd.read_csv(GOLD_DIR / "gold_mcp_features.csv")
    assert len(gold) == EXPECTED_INTERVALS
    assert gold["interval_id"].is_unique
    assert gold["target_mcp_rs_per_mwh"].notna().all()

    # Weather rows must only use runs whose est_avail_utc < auction_bid_close_utc
    wx = gold[gold["weather_feature_available_flag"] == 1]
    assert len(wx) > 0
    avail = pd.to_datetime(wx["weather_forecast_est_avail_utc"], utc=True)
    bid_close = pd.to_datetime(wx["auction_bid_close_utc"], utc=True)
    assert (avail < bid_close).all()

    # Non-weather dates (out of 7-day window) must remain NULL
    non_wx = gold[gold["weather_feature_available_flag"] == 0]
    assert non_wx["mh_fcst_temp_2m_c"].isna().all()
    assert non_wx["weather_forecast_run_utc"].isna().all()


def test_boundaries_and_small_coastal_districts() -> None:
    dists = pd.read_csv(SILVER_DIR / "silver_districts.csv")
    assert set(dists["state_name"].unique()) == {"Maharashtra", "Tamil Nadu", "Sikkim"}
    zero_center = dists[dists["grid_cell_centers_inside"] == 0]
    assert len(zero_center) > 0
    assert (zero_center["assignment_method"] != "unassigned").all()


def test_missing_interval_detection_and_revision_reproducibility(tmp_path: Path) -> None:
    tmp_db = tmp_path / "test_datalake.db"
    shutil.copy2(SQLITE_DB_PATH, tmp_db)

    init_revision_history(tmp_db)

    # 1. Verify revision & point-in-time reconstruction
    target_id = "2026-08-25T00:00:00+05:30"
    with sqlite3.connect(tmp_db) as conn:
        orig_mcp = conn.execute(
            "SELECT mcp_rs_per_mwh FROM silver_iex_dam_national WHERE interval_id = ?",
            (target_id,),
        ).fetchone()[0]
        orig_ts = conn.execute(
            "SELECT valid_from_utc FROM silver_iex_dam_national_history WHERE interval_id = ? AND record_version = 1",
            (target_id,),
        ).fetchone()[0]

    new_ver = apply_iex_correction(
        db_path=tmp_db,
        interval_id=target_id,
        new_mcp_rs_per_mwh=9999.0,
        new_mcv_mw=3100.0,
        new_bronze_asset_id="iex_dam_snapshot:test:v2",
        effective_utc="2099-01-01T00:00:00Z",
    )
    assert new_ver == 2

    # As-of before revision returns original value
    past_df = reconstruct_iex_as_of(tmp_db, orig_ts)
    past_val = float(past_df.loc[past_df["interval_id"] == target_id, "mcp_rs_per_mwh"].iloc[0])
    assert past_val == orig_mcp

    # As-of after revision returns corrected value
    curr_df = reconstruct_iex_as_of(tmp_db, "2099-01-02T00:00:00Z")
    curr_val = float(curr_df.loc[curr_df["interval_id"] == target_id, "mcp_rs_per_mwh"].iloc[0])
    assert curr_val == 9999.0

    # 2. Verify missing interval detector flags dropped interval
    with sqlite3.connect(tmp_db) as conn:
        conn.execute("DELETE FROM silver_iex_dam_national WHERE interval_id = ?", (target_id,))
        conn.commit()
    broken_health = check_iex_health(tmp_db)
    assert broken_health["healthy"] is False
    assert broken_health["national_row_count"] == EXPECTED_INTERVALS - 1
    assert "2026-08-25" in broken_health["incomplete_days"]
