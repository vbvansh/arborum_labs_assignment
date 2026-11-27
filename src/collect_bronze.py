"""Collect raw public datasets into the Bronze layer.

Run modes:
- Local Excel snapshot registration (no network required)
- Public HTTP downloads for IEX Area Volume (90 days in 7-day chunks),
  geoBoundaries IND ADM1/ADM2 polygons, and weather APIs (handled in silver/collect).
"""

from __future__ import annotations

import argparse
import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Iterable

import requests

from config.settings import (
    GEOBOUNDARIES_ADM1_META_URL,
    GEOBOUNDARIES_ADM2_META_URL,
    IEX_AREA_VOLUME_URL,
    IEX_END_DATE,
    IEX_SNAPSHOT_URL,
    IEX_START_DATE,
)
from src.bronze_ingest import ingest_raw_bytes, register_bronze_file

DEFAULT_DOWNLOADS_DIR = Path(
    r"C:\Users\bhavs\.gemini\antigravity\brain\4eba0b25-f2a4-4841-8af2-58c4f64fb8a3\browser_sandbox\downloads"
)

SNAPSHOT_CHUNKS = [
    ("DAM_Market_Snapshot_1.xlsx", "2026-08-25_to_2026-09-24"),
    ("DAM_Market_Snapshot_2.xlsx", "2026-09-25_to_2026-10-25"),
    ("DAM_Market_Snapshot_3.xlsx", "2026-10-26_to_2026-11-22"),
]

BID_AREAS_PARAM = "A1,A2,E1,E2,N1,N2,N3,S1,S2,S3,W1,W2,W3,MKT,CLEARED_VOLUME"


def iter_date_chunks(start_str: str, end_str: str, chunk_days: int = 7) -> Iterable[tuple[date, date]]:
    """Yield inclusive (chunk_start, chunk_end) date pairs."""
    cur = date.fromisoformat(start_str)
    end = date.fromisoformat(end_str)
    while cur <= end:
        chunk_end = min(cur + timedelta(days=chunk_days - 1), end)
        yield cur, chunk_end
        cur = chunk_end + timedelta(days=1)


def ingest_local_iex_snapshots(downloads_dir: Path = DEFAULT_DOWNLOADS_DIR) -> list[dict[str, str]]:
    """Register the three manually exported 15-min IEX Snapshot Excel files into Bronze."""
    results = []
    for filename, logical_key in SNAPSHOT_CHUNKS:
        src = downloads_dir / filename
        rec = register_bronze_file(
            source_file=src,
            dataset="iex_dam_snapshot",
            logical_key=logical_key,
            target_subdir="iex_snapshot",
            target_filename=f"iex_dam_snapshot_{logical_key}.xlsx",
            source_url=IEX_SNAPSHOT_URL,
            notes=f"Exported 15-min DAM Market Snapshot Excel ({logical_key})",
        )
        results.append(rec)
    return results


def fetch_iex_area_volume_chunks(chunk_days: int = 7) -> list[dict[str, str]]:
    """Fetch 90 days of IEX DAM Area Volume SSR HTML in small date chunks."""
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
    records = []
    for start_d, end_d in iter_date_chunks(IEX_START_DATE, IEX_END_DATE, chunk_days=chunk_days):
        from_iex = start_d.strftime("%d-%m-%Y")
        to_iex = end_d.strftime("%d-%m-%Y")
        logical_key = f"{start_d.isoformat()}_to_{end_d.isoformat()}"
        params = {
            "interval": "ONE_FOURTH_HOUR",
            "dp": "SELECT_RANGE",
            "showGraph": "false",
            "bidArea": BID_AREAS_PARAM,
            "fromDate": from_iex,
            "toDate": to_iex,
            "type": "BOTH",
        }
        resp = requests.get(IEX_AREA_VOLUME_URL, params=params, headers=headers, timeout=30)
        resp.raise_for_status()
        rec = ingest_raw_bytes(
            content=resp.content,
            dataset="iex_dam_area_volume",
            logical_key=logical_key,
            target_subdir="iex_area_volume",
            target_filename=f"area_volume_{logical_key}.html",
            source_url=resp.url,
            retrieved_at_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            notes=f"IEX DAM Area Volume 15-min SSR HTML ({logical_key})",
        )
        records.append(rec)
        print(f"Saved area-volume {logical_key}: {len(resp.content):,} bytes")
    return records


def fetch_geoboundaries() -> list[dict[str, str]]:
    """Download geoBoundaries IND ADM1 (states) and ADM2 (districts) metadata and GeoJSON."""
    records = []
    for level, meta_url in [("ADM1", GEOBOUNDARIES_ADM1_META_URL), ("ADM2", GEOBOUNDARIES_ADM2_META_URL)]:
        meta_resp = requests.get(meta_url, timeout=30)
        meta_resp.raise_for_status()
        meta = meta_resp.json()
        records.append(
            ingest_raw_bytes(
                content=meta_resp.content,
                dataset="geoboundaries",
                logical_key=f"ind_{level.lower()}_metadata",
                target_subdir="boundaries",
                target_filename=f"geoBoundaries_IND_{level}_meta.json",
                source_url=meta_url,
                notes=(
                    f"Source: {meta.get('boundarySource')}; "
                    f"Year: {meta.get('boundaryYearRepresented')}; "
                    f"Updated: {meta.get('sourceDataUpdateDate')}"
                ),
            )
        )
        geojson_url = meta.get("gjDownloadURL") or meta.get("simplifiedGeometryGeoJSON")
        geo_resp = requests.get(geojson_url, timeout=60)
        geo_resp.raise_for_status()
        records.append(
            ingest_raw_bytes(
                content=geo_resp.content,
                dataset="geoboundaries",
                logical_key=f"ind_{level.lower()}_geojson",
                target_subdir="boundaries",
                target_filename=f"geoBoundaries_IND_{level}.geojson",
                source_url=geojson_url,
                published_at_utc=meta.get("sourceDataUpdateDate", ""),
                notes=f"geoBoundaries IND {level} ({meta.get('admUnitCount')} units)",
            )
        )
        print(f"Saved geoBoundaries {level}: {len(geo_resp.content):,} bytes ({meta.get('admUnitCount')} units)")
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect raw files into Bronze.")
    parser.add_argument("--snapshots-only", action="store_true", help="Only register local IEX snapshots.")
    parser.add_argument("--area-volume", action="store_true", help="Fetch IEX area-volume HTML chunks.")
    parser.add_argument("--boundaries", action="store_true", help="Fetch geoBoundaries ADM1 & ADM2.")
    parser.add_argument("--all", action="store_true", help="Run all Bronze collections.")
    args = parser.parse_args()

    if args.snapshots_only or args.all:
        ingest_local_iex_snapshots()
    if args.area_volume or args.all:
        fetch_iex_area_volume_chunks()
    if args.boundaries or args.all:
        fetch_geoboundaries()


if __name__ == "__main__":
    main()
