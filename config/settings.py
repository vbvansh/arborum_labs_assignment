"""Central configuration constants for the IEX DAM + Weather Data Lake."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_LAKE_DIR = BASE_DIR / "data_lake"
BRONZE_DIR = DATA_LAKE_DIR / "bronze"
SILVER_DIR = DATA_LAKE_DIR / "silver"
GOLD_DIR = DATA_LAKE_DIR / "gold"

SQLITE_DB_PATH = SILVER_DIR / "datalake.db"
BRONZE_MANIFEST_CSV = BRONZE_DIR / "manifest.csv"

# Part A: 90 consecutive delivery days (8,640 15-minute intervals)
IEX_START_DATE = "2026-08-25"
IEX_END_DATE = "2026-11-22"
EXPECTED_DAYS = 90
BLOCKS_PER_DAY = 96
EXPECTED_INTERVALS = EXPECTED_DAYS * BLOCKS_PER_DAY  # 8,640

# Part B (Option 2): 7 consecutive days inside the 90-day IEX window
WEATHER_START_DATE = "2026-11-10"
WEATHER_END_DATE = "2026-11-16"

# 3 Indian states: coastal cities (Mumbai, Chennai) + wind hub (TN) + small/hilly (Sikkim)
TARGET_STATES = [
    "Maharashtra",
    "Tamil Nadu",
    "Sikkim",
]

# Single coordinate point lookup demonstration
POINT_LOOKUP_EXAMPLE = {
    "name": "Mumbai (Colaba)",
    "state": "Maharashtra",
    "lat": 18.9220,
    "lon": 72.8347,
}

# Weather model grid & forecast run settings
WEATHER_GRID_STEP_DEG = 0.25  # Matches ERA5 & ECMWF IFS 0.25 deg grid
FORECAST_MODEL = "ecmwf_ifs025"
REANALYSIS_MODEL = "era5"

# Two forecast runs per day (UTC) predicting overlapping target hours:
# - 00:00 UTC (05:30 IST): typically available ~09:30 IST (BEFORE 10:00-12:00 IST DAM bidding)
# - 06:00 UTC (11:30 IST): typically available ~15:30 IST (AFTER 12:00 IST DAM bidding closes)
FORECAST_RUN_HOURS_UTC = ["00:00", "06:00"]

# Approximate Open-Meteo / ECMWF publish delay (hours after run initialization)
FORECAST_AVAILABILITY_DELAY_HOURS = {
    "00:00": 4.0,
    "06:00": 4.0,
}

# IEX Day-Ahead Market auction timing in IST (UTC+05:30)
# Bidding window: 10:00 - 12:00 IST on D-1 (day before delivery date D)
# Provisional/Final clearing results published afternoon on D-1 (~13:30-15:00 IST)
IEX_BID_CLOSE_HOUR_IST = 12
IEX_RESULTS_PUBLISH_HOUR_IST = 15

IST_OFFSET_HOURS = 5
IST_OFFSET_MINUTES = 30
TIMEZONE_NAME = "Asia/Kolkata"

# Source URLs
IEX_SNAPSHOT_URL = "https://www.iexindia.com/market-data/day-ahead-market/market-snapshot"
IEX_AREA_VOLUME_URL = "https://www.iexindia.com/market-data/day-ahead-market/area-volume"
GEOBOUNDARIES_ADM1_META_URL = "https://www.geoboundaries.org/api/current/gbOpen/IND/ADM1/"
GEOBOUNDARIES_ADM2_META_URL = "https://www.geoboundaries.org/api/current/gbOpen/IND/ADM2/"
OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
OPEN_METEO_SINGLE_RUNS_URL = "https://single-runs-api.open-meteo.com/v1/forecast"
