"""Silver layer builder for IEX Day-Ahead Market (DAM) data.

Parses raw Bronze Market Snapshot Excel files and Area Volume HTML (Next.js RSC
payloads), standardizes timestamps (IST + UTC) and units (MW, MWh, Rs/MWh),
validates the expected 8,640 15-minute intervals across 90 consecutive days,
flags missing values / missing intervals / duplicates, and preserves lineage
to Bronze assets.
"""

from __future__ import annotations

import json
import re
import sqlite3
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import openpyxl
import pandas as pd

from config.settings import (
    BLOCKS_PER_DAY,
    IEX_BID_CLOSE_HOUR_IST,
    IEX_END_DATE,
    IEX_RESULTS_PUBLISH_HOUR_IST,
    IEX_START_DATE,
    SILVER_DIR,
    SQLITE_DB_PATH,
)
from src.bronze_ingest import load_manifest_rows

IST_TZ = timezone(timedelta(hours=5, minutes=30))

BID_AREAS = [
    "A1", "A2",
    "E1", "E2",
    "N1", "N2", "N3",
    "S1", "S2", "S3",
    "W1", "W2", "W3",
]

AREA_REGION_MAP = {
    "A": "North-East",
    "E": "East",
    "N": "North",
    "S": "South",
    "W": "West",
}

BLOCK_RE = re.compile(r"^(\d{2}):(\d{2})\s*-\s*(\d{2}):(\d{2})$")
DATE_DDMMYYYY_RE = re.compile(r"^\d{2}-\d{2}-\d{4}$")


def _to_float(val: Any) -> float | None:
    if val is None or val == "" or str(val).strip() in {"-", "NA", "N/A", "null"}:
        return None
    return float(str(val).replace(",", "").strip())


def _build_expected_grid(start_str: str, end_str: str) -> pd.DataFrame:
    """Build the complete expected 15-minute delivery grid for all 90 days."""
    rows = []
    cur = date.fromisoformat(start_str)
    end = date.fromisoformat(end_str)
    while cur <= end:
        for block_idx in range(1, BLOCKS_PER_DAY + 1):
            start_min = (block_idx - 1) * 15
            sh, sm = divmod(start_min, 60)
            eh, em = divmod(start_min + 15, 60)
            label = f"{sh:02d}:{sm:02d} - {eh:02d}:{em:02d}"
            start_ist = datetime(cur.year, cur.month, cur.day, sh, sm, tzinfo=IST_TZ)
            end_ist = start_ist + timedelta(minutes=15)
            prev_day = cur - timedelta(days=1)
            bid_close_ist = datetime(prev_day.year, prev_day.month, prev_day.day, IEX_BID_CLOSE_HOUR_IST, 0, tzinfo=IST_TZ)
            pub_ist = datetime(prev_day.year, prev_day.month, prev_day.day, IEX_RESULTS_PUBLISH_HOUR_IST, 0, tzinfo=IST_TZ)
            rows.append(
                {
                    "interval_id": start_ist.isoformat(),
                    "delivery_date_ist": cur.isoformat(),
                    "hour_ending": (block_idx - 1) // 4 + 1,
                    "time_block_index": block_idx,
                    "time_block_label": label,
                    "delivery_start_ist": start_ist.isoformat(),
                    "delivery_end_ist": end_ist.isoformat(),
                    "delivery_start_utc": start_ist.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "delivery_end_utc": end_ist.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "auction_bid_close_ist": bid_close_ist.isoformat(),
                    "auction_bid_close_utc": bid_close_ist.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "results_published_ist": pub_ist.isoformat(),
                    "results_published_utc": pub_ist.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                }
            )
        cur += timedelta(days=1)
    return pd.DataFrame(rows)


def _latest_bronze_assets(dataset: str) -> list[dict[str, str]]:
    """Return latest version per logical_key for a dataset from Bronze manifest."""
    rows = [r for r in load_manifest_rows() if r["dataset"] == dataset]
    latest: dict[str, dict[str, str]] = {}
    for r in rows:
        key = r["logical_key"]
        if key not in latest or int(r["version"]) > int(latest[key]["version"]):
            latest[key] = r
    return sorted(latest.values(), key=lambda x: x["logical_key"])


def parse_snapshot_excels() -> pd.DataFrame:
    """Parse all Bronze Market Snapshot Excel files into normalized national rows."""
    assets = _latest_bronze_assets("iex_dam_snapshot")
    if not assets:
        raise RuntimeError("No Bronze iex_dam_snapshot assets found.")

    raw_rows: list[dict[str, Any]] = []
    base_dir = SILVER_DIR.parent.parent

    for asset in assets:
        xlsx_path = base_dir / asset["file_path"]
        wb = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)
        ws = wb.active
        for row in ws.iter_rows(values_only=True):
            if not row or row[0] is None:
                continue
            date_cell = str(row[0]).strip()
            if not DATE_DDMMYYYY_RE.match(date_cell):
                continue
            block_str = str(row[2]).strip() if row[2] is not None else ""
            m = BLOCK_RE.match(block_str)
            if not m:
                # Daily summary rows ("Total (MWh)", "Max (MW)", etc.) sit at bottom
                continue
            sh, sm = int(m.group(1)), int(m.group(2))
            delivery_d = datetime.strptime(date_cell, "%d-%m-%Y").date()
            start_ist = datetime(delivery_d.year, delivery_d.month, delivery_d.day, sh, sm, tzinfo=IST_TZ)

            mcv_mw = _to_float(row[5])
            mcp = _to_float(row[7])
            raw_rows.append(
                {
                    "interval_id": start_ist.isoformat(),
                    "purchase_bid_mw": _to_float(row[3]),
                    "sell_bid_mw": _to_float(row[4]),
                    "mcv_mw": mcv_mw,
                    "final_scheduled_volume_mw": _to_float(row[6]),
                    "mcv_mwh": round(mcv_mw * 0.25, 4) if mcv_mw is not None else None,
                    "mcp_rs_per_mwh": mcp,
                    "bronze_asset_id": asset["asset_id"],
                    "bronze_retrieved_at_utc": asset["retrieved_at_utc"],
                    "record_version": int(asset["version"]),
                }
            )
        wb.close()

    df_raw = pd.DataFrame(raw_rows)
    grid = _build_expected_grid(IEX_START_DATE, IEX_END_DATE)

    dup_counts = df_raw["interval_id"].value_counts() if not df_raw.empty else pd.Series(dtype=int)
    dup_ids = set(dup_counts[dup_counts > 1].index)

    df_dedup = df_raw.drop_duplicates(subset=["interval_id"], keep="last")
    merged = grid.merge(df_dedup, on="interval_id", how="left")

    merged["is_missing_interval"] = merged["bronze_asset_id"].isna().astype(int)
    merged["is_missing_value"] = (
        merged["mcp_rs_per_mwh"].isna() | merged["mcv_mw"].isna()
    ).astype(int)
    merged["is_duplicate_interval"] = merged["interval_id"].isin(dup_ids).astype(int)
    merged["mcp_at_price_cap_flag"] = (merged["mcp_rs_per_mwh"] >= 10000.0).astype(int)
    return merged


def _extract_rsc_interval_objects(html_text: str) -> list[dict[str, Any]]:
    """Extract 15-minute area-volume JSON objects embedded in Next.js RSC script tags."""
    # Next.js self.__next_f.push([1,"..."]) escapes inner quotes as \"
    unescaped = html_text.replace('\\"', '"')
    # Match individual JSON objects containing "period":"HH:MM" and "a1Buy"
    pattern = re.compile(r'\{"date":"\d{4}-\d{2}-\d{2}","period":"\d{2}:\d{2}",[^}]+\}')
    objs = []
    for match in pattern.finditer(unescaped):
        try:
            objs.append(json.loads(match.group(0)))
        except json.JSONDecodeError:
            continue
    return objs


def parse_area_volume_html() -> pd.DataFrame:
    """Parse all Bronze Area Volume HTML chunks into normalized bid-area rows."""
    assets = _latest_bronze_assets("iex_dam_area_volume")
    if not assets:
        raise RuntimeError("No Bronze iex_dam_area_volume assets found.")

    base_dir = SILVER_DIR.parent.parent
    long_rows: list[dict[str, Any]] = []

    for asset in assets:
        html_path = base_dir / asset["file_path"]
        html_text = html_path.read_text(encoding="utf-8", errors="ignore")
        objs = _extract_rsc_interval_objects(html_text)
        for obj in objs:
            d_str = obj["date"]
            hh, mm = map(int, obj["period"].split(":"))
            d_obj = date.fromisoformat(d_str)
            start_ist = datetime(d_obj.year, d_obj.month, d_obj.day, hh, mm, tzinfo=IST_TZ)
            interval_id = start_ist.isoformat()
            mkt_buy_mw = _to_float(obj.get("mktBuy"))
            for area in BID_AREAS:
                prefix = area.lower()
                buy_mw = _to_float(obj.get(f"{prefix}Buy"))
                sell_mw = _to_float(obj.get(f"{prefix}Sell"))
                long_rows.append(
                    {
                        "interval_id": interval_id,
                        "bid_area": area,
                        "region_group": AREA_REGION_MAP[area[0]],
                        "delivery_date_ist": d_str,
                        "delivery_start_ist": interval_id,
                        "delivery_start_utc": start_ist.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                        "buy_mw": buy_mw,
                        "sell_mw": sell_mw,
                        "buy_mwh": round(buy_mw * 0.25, 4) if buy_mw is not None else None,
                        "sell_mwh": round(sell_mw * 0.25, 4) if sell_mw is not None else None,
                        "net_buy_mw": round(buy_mw - sell_mw, 4) if (buy_mw is not None and sell_mw is not None) else None,
                        "reported_mkt_buy_mw": mkt_buy_mw,
                        "bronze_asset_id": asset["asset_id"],
                        "bronze_retrieved_at_utc": asset["retrieved_at_utc"],
                    }
                )

    df_raw = pd.DataFrame(long_rows)
    grid = _build_expected_grid(IEX_START_DATE, IEX_END_DATE)[
        ["interval_id", "delivery_date_ist", "delivery_start_ist", "delivery_start_utc"]
    ]
    expected_areas = grid.merge(pd.DataFrame({"bid_area": BID_AREAS}), how="cross")
    expected_areas["region_group"] = expected_areas["bid_area"].str[0].map(AREA_REGION_MAP)

    dup_mask = df_raw.duplicated(subset=["interval_id", "bid_area"], keep=False)
    dup_keys = set(zip(df_raw.loc[dup_mask, "interval_id"], df_raw.loc[dup_mask, "bid_area"]))

    df_dedup = df_raw.drop_duplicates(subset=["interval_id", "bid_area"], keep="last")
    merged = expected_areas.merge(
        df_dedup.drop(columns=["region_group", "delivery_date_ist", "delivery_start_ist", "delivery_start_utc"]),
        on=["interval_id", "bid_area"],
        how="left",
    )
    merged["is_missing_interval"] = merged["bronze_asset_id"].isna().astype(int)
    merged["is_missing_value"] = (merged["buy_mw"].isna() | merged["sell_mw"].isna()).astype(int)
    merged["is_duplicate_interval"] = [
        1 if (iid, area) in dup_keys else 0
        for iid, area in zip(merged["interval_id"], merged["bid_area"])
    ]
    return merged


def build_silver_iex(db_path: Path = SQLITE_DB_PATH) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build and persist Silver IEX national & bid-area tables to SQLite and CSV."""
    SILVER_DIR.mkdir(parents=True, exist_ok=True)
    national_df = parse_snapshot_excels()
    area_df = parse_area_volume_html()

    national_csv = SILVER_DIR / "silver_iex_dam_national.csv"
    area_csv = SILVER_DIR / "silver_iex_dam_area_volume.csv"
    national_df.to_csv(national_csv, index=False)
    area_df.to_csv(area_csv, index=False)

    with sqlite3.connect(db_path) as conn:
        national_df.to_sql("silver_iex_dam_national", conn, if_exists="replace", index=False)
        conn.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_silver_iex_nat_pk "
            "ON silver_iex_dam_national (interval_id)"
        )
        area_df.to_sql("silver_iex_dam_area_volume", conn, if_exists="replace", index=False)
        conn.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_silver_iex_area_pk "
            "ON silver_iex_dam_area_volume (interval_id, bid_area)"
        )
        conn.commit()

    return national_df, area_df


if __name__ == "__main__":
    nat, area = build_silver_iex()
    print(f"silver_iex_dam_national rows: {len(nat)}")
    print(
        "  missing intervals:", int(nat["is_missing_interval"].sum()),
        "missing values:", int(nat["is_missing_value"].sum()),
        "duplicates:", int(nat["is_duplicate_interval"].sum()),
    )
    print(f"silver_iex_dam_area_volume rows: {len(area)} ({area['bid_area'].nunique()} bid areas)")
    print(
        "  missing intervals:", int(area["is_missing_interval"].sum()),
        "missing values:", int(area["is_missing_value"].sum()),
        "duplicates:", int(area["is_duplicate_interval"].sum()),
    )
