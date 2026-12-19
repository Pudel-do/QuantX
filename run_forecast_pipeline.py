"""Einstiegspunkt der Forecast-Pipeline (F-07.10; Q5a, Q19e; AP 11a).

Aufruf:
    python run_forecast_pipeline.py [--ticker T1 T2 …] [--force-refit]

- ohne Option: alle Assets mit `forecast_flag = true`, Training nur bei Bedarf
- `--ticker`: nur die genannten Assets (mit `forecast_flag = true`)
- `--force-refit`: Neutraining auch ohne neue Daten (neue Versionen, nichts wird überschrieben)
- `--tune` folgt in AP 11b.

Voraussetzung: Der neueste Lauf der Datenpipeline war erfolgreich (M4). Beide Pipelines nicht
parallel starten (Q19e, keine Sperre). Lauf in `pipeline_runs` mit `pipeline = 'forecast'`.
"""

import argparse
import logging
import sys

log = logging.getLogger(__name__)


class DataRunNotSuccessful(RuntimeError):
    """Der neueste Datenlauf fehlt oder war nicht erfolgreich (M4)."""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="QuantX Forecast-Pipeline")
    parser.add_argument("--ticker", nargs="+", metavar="T", help="nur diese Assets")
    parser.add_argument("--force-refit", action="store_true", help="Neutraining ohne neue Daten")
    return parser


def run_forecast_pipeline(settings, tickers=None, force_refit: bool = False) -> int:
    """Führt den Forecast-Lauf protokolliert aus; liefert die `run_id`."""
    from db import init_tables
    from db.repositories.pipeline_runs import PipelineRunRepository
    from pipeline.forecast import refit
    from run_pipeline import run_step

    run_step("INITIALIZE TABLES", init_tables.run)
    runs = PipelineRunRepository()
    run_id = runs.start("forecast")
    log.info(f"Pipeline run {run_id} (forecast) started")
    try:
        latest = runs.latest_run("data")
        if latest is None or latest[1] != "success":
            state = "none" if latest is None else f"run {latest[0]} with status {latest[1]}"
            raise DataRunNotSuccessful(f"Latest data pipeline run not successful ({state}), "
                                       "run run_pipeline.py first")
        run_step("FORECAST/REFIT", lambda: refit.run(settings, tickers=tickers, force_refit=force_refit))
    except BaseException as exc:
        runs.finish(run_id, "failed")
        log.error(f"Pipeline run {run_id} (forecast) failed: {exc}")
        raise
    runs.finish(run_id, "success")
    log.info(f"Pipeline run {run_id} (forecast) finished successfully")
    return run_id


def main(argv=None) -> int:
    # Umgebung, Logging und Konfiguration erst beim Start (Q20h a); ungültige Konfiguration
    # bricht vor dem ersten Schreibzugriff ab (Q20g b).
    from dotenv import load_dotenv
    from core.logging_config import setup_logging
    from config.settings import load_settings

    args = build_parser().parse_args(argv)
    load_dotenv()
    setup_logging()
    settings = load_settings()
    try:
        run_forecast_pipeline(settings, tickers=args.ticker, force_refit=args.force_refit)
    except DataRunNotSuccessful:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
