"""Bronze layer ingestion utilities.

Bronze stores raw source files untouched, records provenance (source URL,
retrieval timestamp, SHA-256 checksum), and preserves all file versions when
a source publishes a revised file.
"""

from __future__ import annotations

import csv
import hashlib
import shutil
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

from config.settings import BRONZE_DIR, BRONZE_MANIFEST_CSV, SQLITE_DB_PATH

MANIFEST_COLUMNS = [
    "asset_id",
    "dataset",
    "logical_key",
    "version",
    "file_path",
    "source_url",
    "retrieved_at_utc",
    "published_at_utc",
    "sha256",
    "byte_size",
    "notes",
]


def compute_sha256(file_path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_bronze_dirs() -> None:
    """Create standard Bronze subdirectories."""
    for sub in (
        "iex_snapshot",
        "iex_area_volume",
        "boundaries",
        "weather_reanalysis",
        "weather_forecasts",
    ):
        (BRONZE_DIR / sub).mkdir(parents=True, exist_ok=True)


def load_manifest_rows() -> list[dict[str, str]]:
    """Load all rows from the Bronze manifest CSV."""
    if not BRONZE_MANIFEST_CSV.exists():
        return []
    with BRONZE_MANIFEST_CSV.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _write_manifest_rows(rows: list[dict[str, str]]) -> None:
    BRONZE_DIR.mkdir(parents=True, exist_ok=True)
    with BRONZE_MANIFEST_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def sync_manifest_to_sqlite(db_path: Path = SQLITE_DB_PATH) -> None:
    """Mirror the Bronze CSV manifest into SQLite for unified lineage queries."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    rows = load_manifest_rows()
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS bronze_manifest (
                asset_id TEXT PRIMARY KEY,
                dataset TEXT NOT NULL,
                logical_key TEXT NOT NULL,
                version INTEGER NOT NULL,
                file_path TEXT NOT NULL,
                source_url TEXT NOT NULL,
                retrieved_at_utc TEXT NOT NULL,
                published_at_utc TEXT,
                sha256 TEXT NOT NULL,
                byte_size INTEGER NOT NULL,
                notes TEXT
            )
            """
        )
        conn.execute("DELETE FROM bronze_manifest")
        conn.executemany(
            """
            INSERT INTO bronze_manifest (
                asset_id, dataset, logical_key, version, file_path,
                source_url, retrieved_at_utc, published_at_utc,
                sha256, byte_size, notes
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    r["asset_id"],
                    r["dataset"],
                    r["logical_key"],
                    int(r["version"]),
                    r["file_path"],
                    r["source_url"],
                    r["retrieved_at_utc"],
                    r["published_at_utc"] or None,
                    r["sha256"],
                    int(r["byte_size"]),
                    r["notes"] or None,
                )
                for r in rows
            ],
        )
        conn.commit()


def _save_and_register(
    sha: str,
    size: int,
    writer_fn: Callable[[Path], None],
    dataset: str,
    logical_key: str,
    target_subdir: str,
    target_filename: str,
    source_url: str,
    retrieved_at_utc: Optional[str],
    published_at_utc: Optional[str],
    notes: str,
) -> dict[str, str]:
    """Shared versioned registration helper for Bronze artifacts."""
    ensure_bronze_dirs()
    retrieved_ts = retrieved_at_utc or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    rows = load_manifest_rows()
    same_key = [
        r for r in rows if r["dataset"] == dataset and r["logical_key"] == logical_key
    ]
    for existing in same_key:
        if existing["sha256"] == sha:
            return existing

    next_version = max((int(r["version"]) for r in same_key), default=0) + 1
    stem = Path(target_filename).stem
    suffix = Path(target_filename).suffix
    versioned_name = f"{stem}_v{next_version}{suffix}"

    dest_path = BRONZE_DIR / target_subdir / versioned_name
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    writer_fn(dest_path)

    rel_path = dest_path.relative_to(BRONZE_DIR.parent.parent).as_posix()
    record = {
        "asset_id": f"{dataset}:{logical_key}:v{next_version}",
        "dataset": dataset,
        "logical_key": logical_key,
        "version": str(next_version),
        "file_path": rel_path,
        "source_url": source_url,
        "retrieved_at_utc": retrieved_ts,
        "published_at_utc": published_at_utc or "",
        "sha256": sha,
        "byte_size": str(size),
        "notes": notes,
    }
    rows.append(record)
    _write_manifest_rows(rows)
    sync_manifest_to_sqlite()
    return record


def register_bronze_file(
    source_file: Path,
    dataset: str,
    logical_key: str,
    target_subdir: str,
    target_filename: str,
    source_url: str,
    retrieved_at_utc: Optional[str] = None,
    published_at_utc: Optional[str] = None,
    notes: str = "",
) -> dict[str, str]:
    """Copy a raw file into Bronze without overwriting prior revisions."""
    if not source_file.exists():
        raise FileNotFoundError(f"Source file not found: {source_file}")
    return _save_and_register(
        sha=compute_sha256(source_file),
        size=source_file.stat().st_size,
        writer_fn=lambda dest: shutil.copy2(source_file, dest),
        dataset=dataset,
        logical_key=logical_key,
        target_subdir=target_subdir,
        target_filename=target_filename,
        source_url=source_url,
        retrieved_at_utc=retrieved_at_utc,
        published_at_utc=published_at_utc,
        notes=notes,
    )


def ingest_raw_bytes(
    content: bytes,
    dataset: str,
    logical_key: str,
    target_subdir: str,
    target_filename: str,
    source_url: str,
    retrieved_at_utc: Optional[str] = None,
    published_at_utc: Optional[str] = None,
    notes: str = "",
) -> dict[str, str]:
    """Save raw downloaded bytes directly into Bronze with versioning."""
    return _save_and_register(
        sha=hashlib.sha256(content).hexdigest(),
        size=len(content),
        writer_fn=lambda dest: dest.write_bytes(content),
        dataset=dataset,
        logical_key=logical_key,
        target_subdir=target_subdir,
        target_filename=target_filename,
        source_url=source_url,
        retrieved_at_utc=retrieved_at_utc,
        published_at_utc=published_at_utc,
        notes=notes,
    )
