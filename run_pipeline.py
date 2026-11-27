"""Single entry point to rebuild Silver & Gold layers and run health checks."""

from __future__ import annotations

import argparse

from config.settings import SQLITE_DB_PATH
from src.gold_build import build_gold_table
from src.pipeline_check import check_iex_health, init_revision_history, log_pipeline_run
from src.silver_boundaries import build_silver_boundaries
from src.silver_iex import build_silver_iex
from src.silver_weather import build_silver_weather


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Silver and Gold layers from Bronze.")
    parser.add_argument("--skip-boundaries", action="store_true", help="Reuse existing Silver boundary tables.")
    args = parser.parse_args()

    run_id = "manual_full_rebuild"
    log_pipeline_run(SQLITE_DB_PATH, run_id, "start", "RUNNING")
    try:
        print("[1/4] Building Silver IEX market tables...")
        build_silver_iex()
        log_pipeline_run(SQLITE_DB_PATH, run_id, "silver_iex", "RUNNING")

        if not args.skip_boundaries:
            print("[2/4] Building Silver state/district boundaries & weather grid...")
            build_silver_boundaries()
            log_pipeline_run(SQLITE_DB_PATH, run_id, "silver_boundaries", "RUNNING")

        print("[3/4] Building Silver weather reanalysis & forecast summaries...")
        build_silver_weather()
        log_pipeline_run(SQLITE_DB_PATH, run_id, "silver_weather", "RUNNING")

        print("[4/4] Building Gold MCP feature table...")
        gold_df = build_gold_table()
        hist_cnt = init_revision_history()
        health = check_iex_health()

        log_pipeline_run(SQLITE_DB_PATH, run_id, "gold_build", "SUCCESS", f"rows={len(gold_df)}")
        print(f"Done. Gold rows={len(gold_df)}, history={hist_cnt}, healthy={health['healthy']}")
    except Exception as exc:
        log_pipeline_run(SQLITE_DB_PATH, run_id, "error", "FAILED", str(exc))
        raise


if __name__ == "__main__":
    main()
