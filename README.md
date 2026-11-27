# IEX Day-Ahead Market (DAM) Price Forecasting Data Lake

A 3-layer (**Bronze → Silver → Gold**) local data lake in Python + SQLite/CSV combining **90 days of Indian Energy Exchange (IEX) Day-Ahead Market (DAM)** 15-minute data with **7 days of hourly gridded weather (ERA5 Reanalysis + ECMWF Archived Single Runs)** across three Indian states (**Maharashtra**, **Tamil Nadu**, and **Sikkim**).

---

## 1. How the IEX Day-Ahead Market (DAM) Works

* **What it is:** IEX DAM is a physical electricity market where power is traded **today (`D-1`)** for delivery **tomorrow (`D`)**, split into **96 fifteen-minute time blocks** (`00:00 - 00:15` through `23:45 - 24:00` IST).
* **Daily timeline (IST / UTC+05:30):**
  * **10:00 – 12:00 IST (`D-1`):** Buyers (DISCOMs, open-access consumers) submit purchase bids and generators submit sell offers in a double-sided closed auction.
  * **~13:30 – 15:00 IST (`D-1`):** IEX's MILP clearing engine matches aggregate demand and supply curves for each 15-minute block, checks transmission corridor constraints, and publishes **MCP (Market Clearing Price, Rs/MWh)** and **MCV (Market Clearing Volume, MW)** alongside **Final Scheduled Volume (MW)**.
  * **00:00 – 24:00 IST (`D`):** Physical power delivery across the 96 blocks.
* **What is available before the auction clears (`D-1 12:00 IST`):**
  * Yesterday's (`D-1`) cleared MCP/MCV/area volumes (published `D-2 ~15:00 IST`), earlier historical market lags (`D-7`, etc.), calendar features, and weather model runs published before `12:00 IST` (such as the `00:00 UTC` / `05:30 IST` forecast run).
  * Same-day (`D`) MCV, purchase/sell bids, final scheduled volume, ERA5 reanalysis (~5-day lag), and afternoon forecast runs (`06:00 UTC` / `11:30 IST`, published ~`15:30 IST`) are **not** available before `D-1 12:00 IST` and are excluded from Gold model input features.

---

## 2. Data Sources & Scope

### Part A — IEX DAM Market Data (90 Consecutive Days: `2026-08-25` to `2026-11-22`)
1. **National 15-minute Market Snapshot (`iexindia.com`):**
   * Exported in 3 Excel chunks (portal cap: max 31 days per export) from `https://www.iexindia.com/market-data/day-ahead-market/market-snapshot`.
   * **8,640 intervals** (`90 × 96`), with `Purchase Bid (MW)`, `Sell Bid (MW)`, `MCV (MW)`, `Final Scheduled Volume (MW)`, and `MCP (Rs/MWh)` (CERC cap observed at `10,000.00 Rs/MWh`).
2. **Bid-Area 15-minute Volume (`iexindia.com/market-data/day-ahead-market/area-volume`):**
   * `iexindia.com`'s `/area-prices` route currently returns `404`, so per-area ACP prices are unavailable. However, `/area-volume` is live and exposes 15-minute Buy/Sell volumes across all **13 IEX bid areas** (`A1, A2, E1, E2, N1, N2, N3, S1, S2, S3, W1, W2, W3`) inside Next.js SSR payloads (`112,320` rows across 90 days).
   * **Reconciliation finding:** `mktBuy` equals unconstrained `MCV (MW)`, while the sum of the 13 individual bid-area buy volumes matches `Final Scheduled Volume (MW)` across all 8,640 intervals (within `0.0000 MW`), with `832` blocks showing congestion/curtailment differences between `MCV` and `Final Scheduled Volume`.

### Part B (Option 2) — Gridded Hourly Weather (`2026-11-10` to `2026-11-16`, 7 Days)
* **Three Indian states:**
  * **Maharashtra** (major coastal city: **Mumbai**; large commercial/industrial load)
  * **Tamil Nadu** (major coastal city: **Chennai**; India's largest wind fleet)
  * **Sikkim** (small & hilly Himalayan state)
* **Reanalysis:** Open-Meteo `archive-api` (`models=era5`) on a `0.25° × 0.25°` geographic grid (`temperature_2m`, `dew_point_2m`, `wind_speed_10m`, `wind_direction_10m`, `wind_speed_100m`, `wind_direction_100m`; wind standardized to `m/s`).
* **Archived Forecasts (Overlapping Runs):** Open-Meteo `single-runs-api` (`models=ecmwf_ifs025`) on the same `0.25°` grid, collecting two runs per day:
  * **`00:00 UTC` (`05:30 IST`)**: estimated availability ~`04:00 UTC` (`09:30 IST`) — **available before** `12:00 IST` auction close.
  * **`06:00 UTC` (`11:30 IST`)**: estimated availability ~`10:00 UTC` (`15:30 IST`) — **available after** `12:00 IST` auction close.
  * *Note on availability timestamps:* Open-Meteo Single Runs archives model initialization time (`run=`) rather than exact CDN release timestamps, so `est_available_utc` is recorded explicitly with `availability_source = "documented_model_schedule_approx"`.
* **Administrative Boundaries (`geoBoundaries`):**
  * `IND ADM1` (36 states; source: DataMeet India community, year `2011`, updated `Mon Nov 11 12:52:47 2024`).
  * `IND ADM2` (736 districts; source: Pathways Data Pvt. Ltd., `lgdirectory.gov.in`, year `2021`, updated `Thu Jan 19 07:31:04 2023`).
  * Filtered to `78` districts (`Maharashtra: 36`, `Tamil Nadu: 38`, `Sikkim: 4`).

---

## 3. Spatial Handling: Coastal Cells, Small/Hilly Districts, & Scaling

* **Coastal cells (`69` of `749` intersecting cells):** Each `0.25°` cell box is intersected with India `ADM1` land polygons in equal-area projection (`EPSG:7755`). Cells with `land_fraction < 0.25` (mostly ocean) are excluded from land-district summaries; valid coastal cells (`0.25 <= land_fraction < 0.99`) are weighted by their exact **overlapping land area** inside each district.
* **Districts with zero grid-cell centers (`3` districts):** **Mumbai** (`84.92 km²`), **Mumbai Suburban** (`408.79 km²`), and **Sikkim / South District** (`674.63 km²`) contain `0` `0.25°` grid-cell centers inside their boundaries. Rather than dropping them, `silver_boundaries.py` assigns them via **polygon-box area-weighted intersection** (`polygon_cell_overlap_no_center`), with a nearest-land-cell centroid fallback if no valid land cell overlaps.
* **Point lookup example (`Mumbai Colaba: 18.9220, 72.8347`):** Demonstrated in `silver_weather_point_lookup_example.csv` comparing nearest valid land cell (`19.00_73.00`) against inverse-distance weighting (`idw4`) over the 4 nearest valid land cells (since two raw `0.25°` corners lie over the Arabian Sea).
* **Scaling to more variables / runs:** Add variable names to `WEATHER_HOURLY_VARS` in `src/collect_weather.py` and run hours to `FORECAST_RUN_HOURS_UTC` in `config/settings.py`. The `silver_district_grid_map` spatial weights table is precomputed once per boundary version and reused across all variables and runs.

---

## 4. Data Lake Architecture (`Bronze → Silver → Gold`)

* **Bronze (`data_lake/bronze/`):** Raw untouched downloads + `manifest.csv` (SHA-256 checksum, `source_url`, `retrieved_at_utc`, `published_at_utc`, `version`). Revised files are saved as `_v2`, `_v3`, etc. without overwriting `_v1`.
* **Silver (`data_lake/silver/datalake.db` + CSVs):**
  * `silver_iex_dam_national` (PK: `interval_id`, 8,640 rows) & `silver_iex_dam_national_history` (PK: `(interval_id, record_version)` SCD Type-2 revision log).
  * `silver_iex_dam_area_volume` (PK: `(interval_id, bid_area)`, 112,320 rows).
  * `silver_states`, `silver_districts`, `silver_weather_grid_cells`, `silver_district_grid_map`.
  * `silver_weather_reanalysis_grid` (PK: `(cell_id, valid_time_utc)`).
  * `silver_weather_forecasts_grid` (PK: `(run_issued_utc, cell_id, valid_time_utc)`).
  * `silver_weather_district_hourly`, `silver_weather_state_hourly`, `silver_weather_point_lookup_example`.
* **Gold (`data_lake/gold/gold_mcp_features.csv` + SQLite `gold_mcp_features`):**
  * **8,640 rows × 43 columns** (1 row per 15-min delivery interval).
  * **Temporal alignment:** State-level hourly UTC forecasts from the eligible `(D-1) 00:00 UTC` run (`est_available_utc < auction_bid_close_utc`) are linearly interpolated between bounding UTC hours onto each 15-minute IST interval.
  * **Remaining 83 days:** Kept in the 8,640-row table with `NULL` weather features paired with `weather_feature_available_flag` (`0`/`1`), avoiding zero-fill distortion and supporting tree models or fold-safe imputation in Part C.

---

## 5. Daily Pipeline Operations & Reproducibility

Implemented in `src/pipeline_check.py` and verified in `tests/test_pipeline.py`:
1. **New file detection:** `bronze_ingest.py` hashes incoming files with SHA-256; unchanged files are skipped (idempotent), while changed files create a new `vN` entry in `bronze_manifest`.
2. **Missing interval detection:** `check_iex_health()` compares Silver rows against the complete 96-block/day calendar grid, flagging incomplete days, null MCP/MCV, duplicates, and area-volume mismatches.
3. **Failure recovery:** `pipeline_runs` logs stage checkpoints; re-running `python run_pipeline.py` skips already-ingested Bronze assets and deterministically rebuilds Silver/Gold without duplicates.
4. **Late corrections + forecast reproducibility:** `apply_iex_correction()` closes the prior active row in `silver_iex_dam_national_history` (`valid_to_utc`) and inserts version `v2` before updating Gold. `reconstruct_iex_as_of(as_of_utc)` reproduces the exact historical dataset seen by any earlier forecast run.

---

## 6. Quick Start

```bash
pip install -r requirements.txt
python run_pipeline.py --skip-boundaries
pytest -v
```
