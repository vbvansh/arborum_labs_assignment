"""Silver layer builder for hourly gridded weather (ERA5 Reanalysis + ECMWF Forecasts).

Reads raw Bronze Open-Meteo JSON batches, standardizes timestamps (UTC + IST)
and units (deg C, m/s, degrees), produces area-weighted district and state
hourly summaries, and generates a bilinear coordinate point-lookup example.
"""

from __future__ import annotations

import json
import math
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config.settings import (
    FORECAST_AVAILABILITY_DELAY_HOURS,
    POINT_LOOKUP_EXAMPLE,
    SILVER_DIR,
    SQLITE_DB_PATH,
    WEATHER_END_DATE,
    WEATHER_GRID_STEP_DEG,
    WEATHER_START_DATE,
)
from src.bronze_ingest import load_manifest_rows

IST_TZ = timezone(timedelta(hours=5, minutes=30))

# Include 18:00 UTC of D-1 through 18:00 UTC of D_end so full IST window + interpolation bounds are covered
UTC_WINDOW_START = datetime.fromisoformat(f"{WEATHER_START_DATE}T00:00:00+05:30").astimezone(timezone.utc) - timedelta(hours=1)
UTC_WINDOW_END = datetime.fromisoformat(f"{WEATHER_END_DATE}T23:45:00+05:30").astimezone(timezone.utc) + timedelta(hours=1)


def _latest_assets(dataset: str) -> list[dict[str, str]]:
    rows = [r for r in load_manifest_rows() if r["dataset"] == dataset]
    latest: dict[str, dict[str, str]] = {}
    for r in rows:
        k = r["logical_key"]
        if k not in latest or int(r["version"]) > int(latest[k]["version"]):
            latest[k] = r
    return sorted(latest.values(), key=lambda r: r["logical_key"])


def _parse_open_meteo_batch(json_path: Path) -> list[dict[str, Any]]:
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    return payload if isinstance(payload, list) else [payload]


def _to_ist_str(utc_iso: str) -> str:
    dt = datetime.fromisoformat(utc_iso.replace("Z", "+00:00"))
    return dt.astimezone(IST_TZ).isoformat()


def _in_window(utc_iso: str) -> bool:
    dt = datetime.fromisoformat(utc_iso.replace("Z", "+00:00"))
    return UTC_WINDOW_START <= dt <= UTC_WINDOW_END


def build_reanalysis_grid_df() -> pd.DataFrame:
    """Parse Bronze ERA5 batches into standardized hourly grid DataFrame."""
    assets = _latest_assets("weather_era5_reanalysis")
    if not assets:
        raise RuntimeError("No Bronze weather_era5_reanalysis assets found.")

    base_dir = SILVER_DIR.parent.parent
    rows: list[dict[str, Any]] = []
    for asset in assets:
        items = _parse_open_meteo_batch(base_dir / asset["file_path"])
        for item in items:
            lat = round(float(item["latitude"]), 2)
            lon = round(float(item["longitude"]), 2)
            cell_id = f"{lat:.2f}_{lon:.2f}"
            h = item["hourly"]
            times = h["time"]
            for i, t_str in enumerate(times):
                utc_iso = t_str if t_str.endswith("Z") else f"{t_str}:00Z"
                if not _in_window(utc_iso):
                    continue
                rows.append(
                    {
                        "cell_id": cell_id,
                        "grid_lat": lat,
                        "grid_lon": lon,
                        "valid_time_utc": utc_iso,
                        "valid_time_ist": _to_ist_str(utc_iso),
                        "temperature_2m_c": h["temperature_2m"][i],
                        "dew_point_2m_c": h["dew_point_2m"][i],
                        "wind_speed_10m_ms": h["wind_speed_10m"][i],
                        "wind_direction_10m_deg": h["wind_direction_10m"][i],
                        "wind_speed_100m_ms": h["wind_speed_100m"][i],
                        "wind_direction_100m_deg": h["wind_direction_100m"][i],
                        "bronze_asset_id": asset["asset_id"],
                        "bronze_retrieved_at_utc": asset["retrieved_at_utc"],
                    }
                )
    df = pd.DataFrame(rows).drop_duplicates(subset=["cell_id", "valid_time_utc"], keep="last")
    return df.sort_values(["valid_time_utc", "cell_id"]).reset_index(drop=True)


def build_forecasts_grid_df() -> pd.DataFrame:
    """Parse Bronze ECMWF single-run forecast batches into standardized DataFrame."""
    assets = _latest_assets("weather_ecmwf_single_runs")
    if not assets:
        raise RuntimeError("No Bronze weather_ecmwf_single_runs assets found.")

    base_dir = SILVER_DIR.parent.parent
    rows: list[dict[str, Any]] = []
    for asset in assets:
        # logical_key format: ecmwf_YYYYMMDD_HHMMZ_batch_XX_of_YY
        parts = asset["logical_key"].split("_")
        ymd, hhmmz = parts[1], parts[2]
        run_hhmm = f"{hhmmz[:2]}:{hhmmz[2:4]}"
        run_issued_dt = datetime.strptime(f"{ymd}{hhmmz[:4]}", "%Y%m%d%H%M").replace(tzinfo=timezone.utc)
        run_issued_utc = run_issued_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        run_issued_ist = run_issued_dt.astimezone(IST_TZ).isoformat()

        delay_h = FORECAST_AVAILABILITY_DELAY_HOURS.get(run_hhmm, 4.0)
        est_avail_dt = run_issued_dt + timedelta(hours=delay_h)
        est_avail_utc = est_avail_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        est_avail_ist = est_avail_dt.astimezone(IST_TZ).isoformat()

        items = _parse_open_meteo_batch(base_dir / asset["file_path"])
        for item in items:
            lat = round(float(item["latitude"]), 2)
            lon = round(float(item["longitude"]), 2)
            cell_id = f"{lat:.2f}_{lon:.2f}"
            h = item["hourly"]
            times = h["time"]
            for i, t_str in enumerate(times):
                utc_iso = t_str if t_str.endswith("Z") else f"{t_str}:00Z"
                if not _in_window(utc_iso):
                    continue
                valid_dt = datetime.fromisoformat(utc_iso.replace("Z", "+00:00"))
                lead_hours = round((valid_dt - run_issued_dt).total_seconds() / 3600.0, 2)
                rows.append(
                    {
                        "run_issued_utc": run_issued_utc,
                        "run_issued_ist": run_issued_ist,
                        "run_hour_utc": run_hhmm,
                        "est_available_utc": est_avail_utc,
                        "est_available_ist": est_avail_ist,
                        "availability_source": "documented_model_schedule_approx",
                        "lead_hours": lead_hours,
                        "cell_id": cell_id,
                        "grid_lat": lat,
                        "grid_lon": lon,
                        "valid_time_utc": utc_iso,
                        "valid_time_ist": _to_ist_str(utc_iso),
                        "temperature_2m_c": h["temperature_2m"][i],
                        "dew_point_2m_c": h["dew_point_2m"][i],
                        "wind_speed_10m_ms": h["wind_speed_10m"][i],
                        "wind_direction_10m_deg": h["wind_direction_10m"][i],
                        "wind_speed_100m_ms": h["wind_speed_100m"][i],
                        "wind_direction_100m_deg": h["wind_direction_100m"][i],
                        "bronze_asset_id": asset["asset_id"],
                        "bronze_retrieved_at_utc": asset["retrieved_at_utc"],
                    }
                )
    df = pd.DataFrame(rows).drop_duplicates(
        subset=["run_issued_utc", "cell_id", "valid_time_utc"], keep="last"
    )
    return df.sort_values(["run_issued_utc", "valid_time_utc", "cell_id"]).reset_index(drop=True)


def _aggregate_district_and_state(
    grid_df: pd.DataFrame,
    dataset_label: str,
    group_cols: list[str],
    map_df: pd.DataFrame,
    dist_meta: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute area-weighted district and state hourly weather summaries."""
    weather_cols = [
        "temperature_2m_c",
        "dew_point_2m_c",
        "wind_speed_10m_ms",
        "wind_speed_100m_ms",
    ]
    merged = grid_df.merge(
        map_df[["district_id", "district_name", "state_name", "cell_id", "weight", "assignment_method"]],
        on="cell_id",
        how="inner",
    )
    for col in weather_cols:
        merged[f"_w_{col}"] = merged[col] * merged["weight"]

    dist_group = group_cols + ["district_id", "district_name", "state_name", "assignment_method", "valid_time_utc", "valid_time_ist"]
    agg_spec = {"weight": "sum", **{f"_w_{c}": "sum" for c in weather_cols}}
    dist_agg = merged.groupby(dist_group, as_index=False).agg(agg_spec)
    for col in weather_cols:
        dist_agg[col] = (dist_agg[f"_w_{col}"] / dist_agg["weight"]).round(3)
        dist_agg = dist_agg.drop(columns=[f"_w_{col}"])
    dist_agg = dist_agg.drop(columns=["weight"])
    dist_agg["dataset_kind"] = dataset_label

    # Aggregate districts -> state weighted by district area_sq_km
    state_merged = dist_agg.merge(dist_meta[["district_id", "area_sq_km"]], on="district_id", how="left")
    for col in weather_cols:
        state_merged[f"_sw_{col}"] = state_merged[col] * state_merged["area_sq_km"]

    state_group = ["dataset_kind"] + group_cols + ["state_name", "valid_time_utc", "valid_time_ist"]
    state_agg = state_merged.groupby(state_group, as_index=False).agg(
        area_sq_km=("area_sq_km", "sum"),
        district_count=("district_id", "nunique"),
        **{f"_sw_{c}": (f"_sw_{c}", "sum") for c in weather_cols},
        temp_2m_min_district_c=("temperature_2m_c", "min"),
        temp_2m_max_district_c=("temperature_2m_c", "max"),
    )
    for col in weather_cols:
        state_agg[col] = (state_agg[f"_sw_{col}"] / state_agg["area_sq_km"]).round(3)
        state_agg = state_agg.drop(columns=[f"_sw_{col}"])
    state_agg["temp_2m_min_district_c"] = state_agg["temp_2m_min_district_c"].round(3)
    state_agg["temp_2m_max_district_c"] = state_agg["temp_2m_max_district_c"].round(3)
    return dist_agg, state_agg


def build_point_lookup_example(reanalysis_df: pd.DataFrame, grid_meta: pd.DataFrame) -> pd.DataFrame:
    """Show coastal-aware IDW & nearest-land weather lookup at Mumbai Colaba lat/lon.

    Two of the four 0.25-deg corners around (18.9220, 72.8347) lie over the
    Arabian Sea and are snapped/omitted by Open-Meteo ERA5. We therefore compare:
      1. Nearest valid land grid cell (19.00, 73.00 / 18.75, 73.00)
      2. Inverse-distance weighted (IDW) average over the 4 nearest valid land cells
    """
    plat, plon = POINT_LOOKUP_EXAMPLE["lat"], POINT_LOOKUP_EXAMPLE["lon"]
    land_cells = grid_meta[grid_meta["is_valid_land_cell"] == 1][
        ["cell_id", "grid_lat", "grid_lon", "land_fraction"]
    ].copy()
    land_cells["dist_deg"] = np.sqrt(
        (land_cells["grid_lat"] - plat) ** 2 + (land_cells["grid_lon"] - plon) ** 2
    )
    nearest_4 = land_cells.nsmallest(4, "dist_deg").copy()
    nearest_4["idw_w"] = 1.0 / np.maximum(nearest_4["dist_deg"], 1e-6)
    nearest_4["idw_w"] = nearest_4["idw_w"] / nearest_4["idw_w"].sum()
    nearest_1_id = nearest_4.iloc[0]["cell_id"]

    sub = reanalysis_df.merge(
        nearest_4[["cell_id", "idw_w", "land_fraction"]], on="cell_id", how="inner"
    )
    rows = []
    for (utc_t, ist_t), grp in sub.groupby(["valid_time_utc", "valid_time_ist"]):
        w_norm = grp["idw_w"] / grp["idw_w"].sum()
        idw_t = float((grp["temperature_2m_c"] * w_norm).sum())
        idw_d = float((grp["dew_point_2m_c"] * w_norm).sum())
        idw_w10 = float((grp["wind_speed_10m_ms"] * w_norm).sum())
        idw_w100 = float((grp["wind_speed_100m_ms"] * w_norm).sum())
        n1_row = grp[grp["cell_id"] == nearest_1_id].iloc[0]

        rows.append(
            {
                "location_name": POINT_LOOKUP_EXAMPLE["name"],
                "query_lat": plat,
                "query_lon": plon,
                "valid_time_utc": utc_t,
                "valid_time_ist": ist_t,
                "nearest_land_cell_id": nearest_1_id,
                "nearest_land_temp_2m_c": round(float(n1_row["temperature_2m_c"]), 3),
                "idw4_land_temp_2m_c": round(idw_t, 3),
                "idw4_land_dew_point_2m_c": round(idw_d, 3),
                "idw4_land_wind_10m_ms": round(idw_w10, 3),
                "idw4_land_wind_100m_ms": round(idw_w100, 3),
                "land_cells_used": int(len(grp)),
            }
        )
    return pd.DataFrame(rows).sort_values("valid_time_utc").reset_index(drop=True)


def build_silver_weather(db_path: Path = SQLITE_DB_PATH) -> dict[str, pd.DataFrame]:
    """Build all Silver weather tables and save to SQLite + CSV."""
    SILVER_DIR.mkdir(parents=True, exist_ok=True)
    map_df = pd.read_csv(SILVER_DIR / "silver_district_grid_map.csv")
    dist_meta = pd.read_csv(SILVER_DIR / "silver_districts.csv")
    grid_meta = pd.read_csv(SILVER_DIR / "silver_weather_grid_cells.csv")

    era5_grid = build_reanalysis_grid_df()
    fcst_grid = build_forecasts_grid_df()

    era5_grid["run_issued_utc"] = "NA"
    era5_grid["run_hour_utc"] = "NA"
    era5_grid["est_available_utc"] = "NA"

    d_re, s_re = _aggregate_district_and_state(
        era5_grid, "era5_reanalysis", ["run_issued_utc", "run_hour_utc", "est_available_utc"], map_df, dist_meta
    )
    d_fc, s_fc = _aggregate_district_and_state(
        fcst_grid, "ecmwf_forecast", ["run_issued_utc", "run_hour_utc", "est_available_utc"], map_df, dist_meta
    )

    district_hourly = pd.concat([d_re, d_fc], ignore_index=True)
    state_hourly = pd.concat([s_re, s_fc], ignore_index=True)
    point_example = build_point_lookup_example(era5_grid, grid_meta)

    district_hourly.to_csv(SILVER_DIR / "silver_weather_district_hourly.csv", index=False)
    state_hourly.to_csv(SILVER_DIR / "silver_weather_state_hourly.csv", index=False)
    point_example.to_csv(SILVER_DIR / "silver_weather_point_lookup_example.csv", index=False)

    with sqlite3.connect(db_path) as conn:
        era5_grid.drop(columns=["run_issued_utc", "run_hour_utc", "est_available_utc"]).to_sql(
            "silver_weather_reanalysis_grid", conn, if_exists="replace", index=False
        )
        conn.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_reanalysis_grid_pk "
            "ON silver_weather_reanalysis_grid (cell_id, valid_time_utc)"
        )
        fcst_grid.to_sql("silver_weather_forecasts_grid", conn, if_exists="replace", index=False)
        conn.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_forecasts_grid_pk "
            "ON silver_weather_forecasts_grid (run_issued_utc, cell_id, valid_time_utc)"
        )
        district_hourly.to_sql("silver_weather_district_hourly", conn, if_exists="replace", index=False)
        state_hourly.to_sql("silver_weather_state_hourly", conn, if_exists="replace", index=False)
        point_example.to_sql("silver_weather_point_lookup_example", conn, if_exists="replace", index=False)
        conn.commit()

    return {
        "reanalysis_grid": era5_grid,
        "forecasts_grid": fcst_grid,
        "district_hourly": district_hourly,
        "state_hourly": state_hourly,
        "point_example": point_example,
    }


if __name__ == "__main__":
    out = build_silver_weather()
    for name, df in out.items():
        print(f"{name}: {len(df):,} rows")
    print("\nPoint lookup sample (first 4 rows):")
    print(out["point_example"].head(4).to_string(index=False))
