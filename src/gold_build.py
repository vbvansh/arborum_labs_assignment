"""Gold layer builder: single ML-ready table (8,640 rows) for predicting IEX DAM MCP.

Grain: 1 row per 15-minute national delivery interval across 90 consecutive days.

Leakage prevention rules enforced here:
1. Same-day cleared market quantities (MCV, purchase/sell bids, area volumes) are
   NOT included as input features; only lagged values known BEFORE D-1 12:00 IST
   auction close (D-1 cleared results published D-2 ~15:00 IST, and D-7) are used.
2. Weather features use ONLY the (D-1) 00:00 UTC (05:30 IST) ECMWF forecast run,
   whose estimated availability (~09:30 IST) precedes the D-1 12:00 IST bidding
   cutoff. Neither ERA5 reanalysis (~5-day lag) nor the 06:00 UTC run (~15:30 IST
   availability) is used as a day-ahead feature.
3. Hourly UTC forecast values are linearly interpolated onto 15-minute IST intervals
   using the floor and ceiling UTC hours from that same eligible forecast run.
4. Remaining 83 days outside the 7-day weather window preserve NULL weather values
   paired with an explicit `weather_feature_available_flag` (0/1).
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from config.settings import GOLD_DIR, SILVER_DIR, SQLITE_DB_PATH

STATE_PREFIX_MAP = {
    "Maharashtra": "mh",
    "Tamil Nadu": "tn",
    "Sikkim": "sk",
}


def _add_lag_market_features(nat_df: pd.DataFrame, area_df: pd.DataFrame) -> pd.DataFrame:
    """Attach strictly leak-free lagged national & regional market features."""
    df = nat_df.copy()
    df["delivery_dt"] = pd.to_datetime(df["delivery_start_ist"])

    # Daily summary from D-1 (known before D-1 12:00 IST because D-1 cleared on D-2 afternoon)
    daily_mean_mcp = (
        df.groupby("delivery_date_ist", as_index=False)["mcp_rs_per_mwh"]
        .mean()
        .rename(columns={"mcp_rs_per_mwh": "daily_mean_mcp"})
    )
    daily_mean_mcp["next_date"] = (
        pd.to_datetime(daily_mean_mcp["delivery_date_ist"]) + pd.Timedelta(days=1)
    ).dt.strftime("%Y-%m-%d")

    df = df.merge(
        daily_mean_mcp[["next_date", "daily_mean_mcp"]].rename(
            columns={"next_date": "delivery_date_ist", "daily_mean_mcp": "mcp_lag_1d_daily_mean_rs_per_mwh"}
        ),
        on="delivery_date_ist",
        how="left",
    )

    # Same-block D-1 and D-7 lags
    lag_base = df[
        [
            "delivery_date_ist",
            "time_block_index",
            "mcp_rs_per_mwh",
            "mcv_mw",
            "purchase_bid_mw",
            "sell_bid_mw",
        ]
    ].copy()
    lag_1d = lag_base.copy()
    lag_1d["delivery_date_ist"] = (
        pd.to_datetime(lag_1d["delivery_date_ist"]) + pd.Timedelta(days=1)
    ).dt.strftime("%Y-%m-%d")
    lag_1d = lag_1d.rename(
        columns={
            "mcp_rs_per_mwh": "mcp_lag_1d_rs_per_mwh",
            "mcv_mw": "mcv_lag_1d_mw",
            "purchase_bid_mw": "purchase_bid_lag_1d_mw",
            "sell_bid_mw": "sell_bid_lag_1d_mw",
        }
    )

    lag_7d = lag_base[["delivery_date_ist", "time_block_index", "mcp_rs_per_mwh"]].copy()
    lag_7d["delivery_date_ist"] = (
        pd.to_datetime(lag_7d["delivery_date_ist"]) + pd.Timedelta(days=7)
    ).dt.strftime("%Y-%m-%d")
    lag_7d = lag_7d.rename(columns={"mcp_rs_per_mwh": "mcp_lag_7d_rs_per_mwh"})

    df = df.merge(lag_1d, on=["delivery_date_ist", "time_block_index"], how="left")
    df = df.merge(lag_7d, on=["delivery_date_ist", "time_block_index"], how="left")

    df["bid_imbalance_ratio_lag_1d"] = (
        df["purchase_bid_lag_1d_mw"] / df["sell_bid_lag_1d_mw"].replace(0, np.nan)
    ).round(4)

    # Regional net buy (North, South, West) from D-1 same block
    reg_area = area_df.groupby(["interval_id", "region_group"], as_index=False)["net_buy_mw"].sum()
    reg_pivot = reg_area.pivot(index="interval_id", columns="region_group", values="net_buy_mw").reset_index()
    reg_pivot = reg_pivot.merge(
        df[["interval_id", "delivery_date_ist", "time_block_index"]],
        on="interval_id",
        how="inner",
    )
    reg_pivot["delivery_date_ist"] = (
        pd.to_datetime(reg_pivot["delivery_date_ist"]) + pd.Timedelta(days=1)
    ).dt.strftime("%Y-%m-%d")
    reg_lag = reg_pivot.rename(
        columns={
            "North": "north_net_buy_lag_1d_mw",
            "South": "south_net_buy_lag_1d_mw",
            "West": "west_net_buy_lag_1d_mw",
        }
    )[
        [
            "delivery_date_ist",
            "time_block_index",
            "north_net_buy_lag_1d_mw",
            "south_net_buy_lag_1d_mw",
            "west_net_buy_lag_1d_mw",
        ]
    ]
    df = df.merge(reg_lag, on=["delivery_date_ist", "time_block_index"], how="left")
    return df


def _align_point_in_time_weather(gold_df: pd.DataFrame, state_weather_df: pd.DataFrame) -> pd.DataFrame:
    """Align eligible D-1 00:00 UTC ECMWF forecast state summaries to 15-min intervals."""
    fcst = state_weather_df[state_weather_df["dataset_kind"] == "ecmwf_forecast"].copy()
    fcst["run_dt"] = pd.to_datetime(fcst["run_issued_utc"], utc=True)
    fcst["avail_dt"] = pd.to_datetime(fcst["est_available_utc"], utc=True)
    fcst["valid_dt"] = pd.to_datetime(fcst["valid_time_utc"], utc=True)

    # Index forecast lookup by (run_issued_utc, state_name, valid_dt)
    weather_vars = ["temperature_2m_c", "dew_point_2m_c", "wind_speed_10m_ms", "wind_speed_100m_ms"]
    lookup: dict[tuple[str, str, pd.Timestamp], dict[str, float]] = {}
    avail_runs_by_date: dict[str, tuple[str, pd.Timestamp]] = {}

    for _, row in fcst.iterrows():
        run_utc = row["run_issued_utc"]
        avail_dt = row["avail_dt"]
        lookup[(run_utc, row["state_name"], row["valid_dt"])] = {
            v: float(row[v]) for v in weather_vars
        }

    # For each delivery date D, find latest forecast run available strictly before D-1 12:00 IST
    unique_runs = fcst[["run_issued_utc", "run_dt", "avail_dt"]].drop_duplicates().sort_values("avail_dt")
    for d_str, grp in gold_df.groupby("delivery_date_ist"):
        bid_close_utc = pd.to_datetime(grp["auction_bid_close_utc"].iloc[0], utc=True)
        # Eligible: published before bid close AND initialized on D-1 (or within 36h before bid close)
        eligible = unique_runs[
            (unique_runs["avail_dt"] < bid_close_utc)
            & (unique_runs["run_dt"] >= bid_close_utc - pd.Timedelta(hours=24))
        ]
        if not eligible.empty:
            chosen = eligible.iloc[-1]
            avail_runs_by_date[d_str] = (chosen["run_issued_utc"], chosen["avail_dt"])

    aligned_rows = []
    for _, row in gold_df.iterrows():
        d_str = row["delivery_date_ist"]
        run_info = avail_runs_by_date.get(d_str)
        out: dict[str, object] = {
            "interval_id": row["interval_id"],
            "weather_feature_available_flag": 0,
            "weather_forecast_run_utc": None,
            "weather_forecast_est_avail_utc": None,
        }
        if run_info is not None:
            run_utc, avail_dt = run_info
            deliv_utc = pd.to_datetime(row["delivery_start_utc"], utc=True)
            t0 = deliv_utc.floor("h")
            t1 = t0 + pd.Timedelta(hours=1)
            alpha = (deliv_utc - t0).total_seconds() / 3600.0

            all_states_ok = True
            state_vals: dict[str, float] = {}
            for state_name, prefix in STATE_PREFIX_MAP.items():
                v0 = lookup.get((run_utc, state_name, t0))
                v1 = lookup.get((run_utc, state_name, t1))
                if v0 is None or v1 is None:
                    all_states_ok = False
                    break
                for var, short_name in [
                    ("temperature_2m_c", "temp_2m_c"),
                    ("dew_point_2m_c", "dew_point_2m_c"),
                    ("wind_speed_10m_ms", "wind_10m_ms"),
                    ("wind_speed_100m_ms", "wind_100m_ms"),
                ]:
                    interp = (1.0 - alpha) * v0[var] + alpha * v1[var]
                    state_vals[f"{prefix}_fcst_{short_name}"] = round(interp, 3)

            if all_states_ok:
                out["weather_feature_available_flag"] = 1
                out["weather_forecast_run_utc"] = run_utc
                out["weather_forecast_est_avail_utc"] = avail_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
                out.update(state_vals)

        aligned_rows.append(out)

    weather_aligned_df = pd.DataFrame(aligned_rows)
    return gold_df.merge(weather_aligned_df, on="interval_id", how="left")


def build_gold_table(db_path: Path = SQLITE_DB_PATH) -> pd.DataFrame:
    """Assemble and save the final 8,640-row Gold feature table."""
    GOLD_DIR.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        nat_df = pd.read_sql("SELECT * FROM silver_iex_dam_national", conn)
        area_df = pd.read_sql("SELECT * FROM silver_iex_dam_area_volume", conn)
        state_weather_df = pd.read_sql("SELECT * FROM silver_weather_state_hourly", conn)

    df = _add_lag_market_features(nat_df, area_df)

    # Calendar / cyclical time features known in advance for every delivery interval
    dt_ist = pd.to_datetime(df["delivery_start_ist"])
    df["day_of_week"] = dt_ist.dt.dayofweek
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    angle = 2.0 * np.pi * (df["time_block_index"] - 1) / 96.0
    df["block_sin"] = np.sin(angle).round(6)
    df["block_cos"] = np.cos(angle).round(6)
    df["has_lag_1d_flag"] = df["mcp_lag_1d_rs_per_mwh"].notna().astype(int)
    df["has_lag_7d_flag"] = df["mcp_lag_7d_rs_per_mwh"].notna().astype(int)

    df = _align_point_in_time_weather(df, state_weather_df)

    df = df.rename(
        columns={
            "mcp_rs_per_mwh": "target_mcp_rs_per_mwh",
            "mcp_at_price_cap_flag": "target_mcp_at_cap_flag",
            "bronze_asset_id": "iex_bronze_asset_id",
        }
    )

    ordered_cols = [
        "interval_id",
        "delivery_date_ist",
        "delivery_start_ist",
        "delivery_start_utc",
        "hour_ending",
        "time_block_index",
        "time_block_label",
        "day_of_week",
        "is_weekend",
        "block_sin",
        "block_cos",
        "auction_bid_close_ist",
        "auction_bid_close_utc",
        "target_mcp_rs_per_mwh",
        "target_mcp_at_cap_flag",
        "has_lag_1d_flag",
        "has_lag_7d_flag",
        "mcp_lag_1d_rs_per_mwh",
        "mcp_lag_7d_rs_per_mwh",
        "mcp_lag_1d_daily_mean_rs_per_mwh",
        "mcv_lag_1d_mw",
        "purchase_bid_lag_1d_mw",
        "sell_bid_lag_1d_mw",
        "bid_imbalance_ratio_lag_1d",
        "north_net_buy_lag_1d_mw",
        "south_net_buy_lag_1d_mw",
        "west_net_buy_lag_1d_mw",
        "weather_feature_available_flag",
        "weather_forecast_run_utc",
        "weather_forecast_est_avail_utc",
        "mh_fcst_temp_2m_c",
        "mh_fcst_dew_point_2m_c",
        "mh_fcst_wind_10m_ms",
        "mh_fcst_wind_100m_ms",
        "tn_fcst_temp_2m_c",
        "tn_fcst_dew_point_2m_c",
        "tn_fcst_wind_10m_ms",
        "tn_fcst_wind_100m_ms",
        "sk_fcst_temp_2m_c",
        "sk_fcst_dew_point_2m_c",
        "sk_fcst_wind_10m_ms",
        "sk_fcst_wind_100m_ms",
        "iex_bronze_asset_id",
    ]
    gold_df = df[ordered_cols].sort_values("interval_id").reset_index(drop=True)

    gold_csv = GOLD_DIR / "gold_mcp_features.csv"
    gold_df.to_csv(gold_csv, index=False)

    with sqlite3.connect(db_path) as conn:
        gold_df.to_sql("gold_mcp_features", conn, if_exists="replace", index=False)
        conn.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_gold_mcp_pk ON gold_mcp_features (interval_id)"
        )
        conn.commit()

    return gold_df


if __name__ == "__main__":
    gdf = build_gold_table()
    print(f"gold_mcp_features rows: {len(gdf):,}, cols: {len(gdf.columns)}")
    print("Rows with weather features:", int(gdf["weather_feature_available_flag"].sum()))
    print("Rows with D-1 lag features:", int(gdf["has_lag_1d_flag"].sum()))
    print("Weather dates populated:", sorted(gdf.loc[gdf["weather_feature_available_flag"] == 1, "delivery_date_ist"].unique().tolist()))
