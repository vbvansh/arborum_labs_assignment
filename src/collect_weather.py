"""Collect hourly gridded ERA5 Reanalysis and ECMWF Archived Forecasts into Bronze.

Fetches:
1. ERA5 Reanalysis (archive-api.open-meteo.com) for 2026-11-09..2026-11-17 UTC
   covering the full 7-day IST window (2026-11-10..2026-11-16 IST).
2. ECMWF IFS 0.25-deg Single Runs (single-runs-api.open-meteo.com) for two runs
   per day (00:00 UTC and 06:00 UTC) from 2026-11-09..2026-11-16, giving
   overlapping forecasts for every delivery hour.
"""

from __future__ import annotations

import csv
import math
import time
from datetime import date, datetime, timedelta, timezone

import requests

from config.settings import (
    FORECAST_AVAILABILITY_DELAY_HOURS,
    FORECAST_MODEL,
    FORECAST_RUN_HOURS_UTC,
    OPEN_METEO_ARCHIVE_URL,
    OPEN_METEO_SINGLE_RUNS_URL,
    POINT_LOOKUP_EXAMPLE,
    REANALYSIS_MODEL,
    SILVER_DIR,
    WEATHER_END_DATE,
    WEATHER_GRID_STEP_DEG,
    WEATHER_START_DATE,
)
from src.bronze_ingest import ingest_raw_bytes, load_manifest_rows

WEATHER_HOURLY_VARS = (
    "temperature_2m,dew_point_2m,"
    "wind_speed_10m,wind_direction_10m,"
    "wind_speed_100m,wind_direction_100m"
)


def get_target_grid_cells() -> list[dict[str, float | str]]:
    """Return all unique valid land grid cells plus the 4 cells around the point lookup."""
    seen: dict[str, dict[str, float | str]] = {}
    with (SILVER_DIR / "silver_district_grid_map.csv").open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            cid = row["cell_id"]
            if cid not in seen:
                seen[cid] = {
                    "cell_id": cid,
                    "grid_lat": float(row["grid_lat"]),
                    "grid_lon": float(row["grid_lon"]),
                }

    # Add 4 bilinear neighbors around POINT_LOOKUP_EXAMPLE (e.g. Mumbai Colaba)
    step = WEATHER_GRID_STEP_DEG
    plat, plon = POINT_LOOKUP_EXAMPLE["lat"], POINT_LOOKUP_EXAMPLE["lon"]
    lat0 = math.floor(plat / step) * step
    lon0 = math.floor(plon / step) * step
    for dlat in (0.0, step):
        for dlon in (0.0, step):
            glat = round(lat0 + dlat, 4)
            glon = round(lon0 + dlon, 4)
            cid = f"{glat:.2f}_{glon:.2f}"
            if cid not in seen:
                seen[cid] = {"cell_id": cid, "grid_lat": glat, "grid_lon": glon}

    return sorted(seen.values(), key=lambda r: (float(r["grid_lat"]), float(r["grid_lon"])))


def _existing_keys(dataset: str) -> set[str]:
    return {r["logical_key"] for r in load_manifest_rows() if r["dataset"] == dataset}


def _get_with_retry(url: str, params: dict[str, str], max_retries: int = 8) -> requests.Response:
    for attempt in range(max_retries):
        resp = requests.get(url, params=params, timeout=45)
        if resp.status_code == 429:
            retry_after = resp.headers.get("Retry-After")
            wait_s = int(retry_after) + 2 if retry_after and retry_after.isdigit() else 25 * (attempt + 1)
            wait_s = min(wait_s, 90)
            print(f"Rate limited (429), sleeping {wait_s}s...", flush=True)
            time.sleep(wait_s)
            continue
        resp.raise_for_status()
        return resp
    raise RuntimeError(f"Failed after {max_retries} retries: {url}")


def fetch_era5_reanalysis(batch_size: int = 120) -> None:
    """Fetch ERA5 hourly reanalysis across all target grid cells into Bronze."""
    cells = get_target_grid_cells()
    utc_start = (date.fromisoformat(WEATHER_START_DATE) - timedelta(days=1)).isoformat()
    utc_end = (date.fromisoformat(WEATHER_END_DATE) + timedelta(days=1)).isoformat()

    existing = _existing_keys("weather_era5_reanalysis")
    total_batches = math.ceil(len(cells) / batch_size)

    for b_idx in range(total_batches):
        chunk = cells[b_idx * batch_size : (b_idx + 1) * batch_size]
        logical_key = f"era5_{utc_start}_to_{utc_end}_batch_{b_idx + 1:02d}_of_{total_batches:02d}"
        if logical_key in existing:
            print(f"Skipping existing {logical_key}")
            continue

        params = {
            "latitude": ",".join(f"{float(c['grid_lat']):.2f}" for c in chunk),
            "longitude": ",".join(f"{float(c['grid_lon']):.2f}" for c in chunk),
            "start_date": utc_start,
            "end_date": utc_end,
            "hourly": WEATHER_HOURLY_VARS,
            "models": REANALYSIS_MODEL,
            "wind_speed_unit": "ms",
            "timezone": "UTC",
        }
        resp = _get_with_retry(OPEN_METEO_ARCHIVE_URL, params)
        ingest_raw_bytes(
            content=resp.content,
            dataset="weather_era5_reanalysis",
            logical_key=logical_key,
            target_subdir="weather_reanalysis",
            target_filename=f"{logical_key}.json",
            source_url=resp.url,
            retrieved_at_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            notes=f"Open-Meteo ERA5 reanalysis batch {b_idx + 1}/{total_batches} ({len(chunk)} cells)",
        )
        print(f"Saved {logical_key}: {len(resp.content):,} bytes")
        time.sleep(0.25)


def fetch_archived_forecasts(batch_size: int = 150) -> None:
    """Fetch archived ECMWF 00:00 UTC and 06:00 UTC single runs into Bronze."""
    cells = get_target_grid_cells()
    run_start = date.fromisoformat(WEATHER_START_DATE) - timedelta(days=1)
    run_end = date.fromisoformat(WEATHER_END_DATE)

    existing = _existing_keys("weather_ecmwf_single_runs")
    total_batches = math.ceil(len(cells) / batch_size)

    cur = run_start
    while cur <= run_end:
        for run_hhmm in FORECAST_RUN_HOURS_UTC:
            run_iso_param = f"{cur.isoformat()}T{run_hhmm}"
            run_issued_dt = datetime.fromisoformat(f"{run_iso_param}:00+00:00")
            delay_h = FORECAST_AVAILABILITY_DELAY_HOURS[run_hhmm]
            est_avail_dt = run_issued_dt + timedelta(hours=delay_h)

            for b_idx in range(total_batches):
                chunk = cells[b_idx * batch_size : (b_idx + 1) * batch_size]
                logical_key = (
                    f"ecmwf_{cur.strftime('%Y%m%d')}_{run_hhmm.replace(':', '')}Z_"
                    f"batch_{b_idx + 1:02d}_of_{total_batches:02d}"
                )
                if logical_key in existing:
                    continue

                params = {
                    "latitude": ",".join(f"{float(c['grid_lat']):.2f}" for c in chunk),
                    "longitude": ",".join(f"{float(c['grid_lon']):.2f}" for c in chunk),
                    "run": run_iso_param,
                    "hourly": WEATHER_HOURLY_VARS,
                    "models": FORECAST_MODEL,
                    "wind_speed_unit": "ms",
                    "forecast_days": "2",
                    "timezone": "UTC",
                }
                resp = _get_with_retry(OPEN_METEO_SINGLE_RUNS_URL, params)
                ingest_raw_bytes(
                    content=resp.content,
                    dataset="weather_ecmwf_single_runs",
                    logical_key=logical_key,
                    target_subdir="weather_forecasts",
                    target_filename=f"{logical_key}.json",
                    source_url=resp.url,
                    retrieved_at_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    published_at_utc=est_avail_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    notes=(
                        f"ECMWF IFS 0.25 run={run_iso_param}Z; "
                        f"est_available={est_avail_dt.strftime('%Y-%m-%dT%H:%M:%SZ')} "
                        f"(documented ~{delay_h:.0f}h post-init); batch {b_idx + 1}/{total_batches}"
                    ),
                )
                time.sleep(2.0)
            print(f"Saved forecast run {run_iso_param}Z ({total_batches} batches)", flush=True)
        cur += timedelta(days=1)


def main() -> None:
    fetch_era5_reanalysis()
    fetch_archived_forecasts()


if __name__ == "__main__":
    main()
