"""Einstiegspunkt der Forecast-Pipeline (F-07.07, F-07.10, F-09.08; Q5a, Q5b, Q19e; AP 11a, 11b).

Aufruf:
    python run_forecast_pipeline.py [--ticker T1 T2 …] [--force-refit] [--tune T1 T2 … | --tune-all]

Schritte (Q19e): (a) Tuning, nur mit `--tune` bzw. `--tune-all`; (b) Forecast/Refit; (c) Aufbewahrung der
Modelldateien.
- ohne Option: alle Assets mit `forecast_flag = true`, Training nur bei Bedarf, kein Tuning
- `--ticker`: Forecast/Refit nur für die genannten Assets (mit `forecast_flag = true`)
- `--force-refit`: Neutraining auch ohne neue Daten (neue Versionen, nichts wird überschrieben)
- `--tune`: Tuning für die genannten Assets; eine neue getunte Konfiguration wird im selben Lauf
  trainiert, bewertet und kann ausgewählt werden. Mit `--ticker` werden die getunten Assets der
  Auswahl hinzugefügt (N2). Ein ungültiger Suchraum bricht vor dem ersten Schreibzugriff ab.
- `--tune-all`: Tuning für alle Assets mit `forecast_flag = true`, ohne Aufzählung (sonst wie
  `--tune`; schließt `--tune` aus).
- Jeder Tuning-Aufruf erzeugt eine neue getunte Konfiguration je Asset (die vorherige wird
  inaktiv). Für die laufende Aktualisierung genügt danach der Lauf ohne Tuning-Option.
- Die Aufbewahrung gilt immer für alle Assets (N3).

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
    tuning_group = parser.add_mutually_exclusive_group()
    tuning_group.add_argument("--tune", nargs="+", metavar="T", help="Hyperparameter-Tuning für diese Assets")
    tuning_group.add_argument("--tune-all", action="store_true",
                              help="Hyperparameter-Tuning für alle Assets mit forecast_flag")
    return parser


def refit_tickers(tickers, tuned):
    """Assets für Forecast/Refit (N2): ohne `--ticker` alle (None), sonst `--ticker` plus die
    getunten Assets."""
    if not tickers:
        return None
    return list(dict.fromkeys([*tickers, *tuned]))


def run_forecast_pipeline(settings, tickers=None, force_refit: bool = False, tune=None,
                          tune_all: bool = False) -> int:
    """Führt den Forecast-Lauf protokolliert aus; liefert die `run_id`.

    `tune`: Ticker für das Tuning; `tune_all`: Tuning für alle Assets mit `forecast_flag`."""
    if tune and tune_all:
        raise ValueError("tune und tune_all schließen sich aus")
    from db import init_tables
    from db.repositories.pipeline_runs import PipelineRunRepository
    from pipeline.forecast import refit, retention, tuning
    from run_pipeline import run_step

    if tune or tune_all:  # vor dem ersten Schreibzugriff (wie Q20g b)
        tuning.validate_search_space(settings.forecast.tuning_search_space, tuning.tuning_base(settings))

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
        tuned: list[str] = []
        if tune or tune_all:
            run_step("TUNING", lambda: tuned.extend(tuning.run(settings, None if tune_all else tune)))
        selected = refit_tickers(tickers, tuned)
        run_step("FORECAST/REFIT", lambda: refit.run(settings, tickers=selected, force_refit=force_refit))
        run_step("RETENTION", lambda: retention.run(settings))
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
    from pipeline.forecast.tuning import SearchSpaceError

    args = build_parser().parse_args(argv)
    load_dotenv()
    setup_logging()
    settings = load_settings()
    try:
        run_forecast_pipeline(settings, tickers=args.ticker, force_refit=args.force_refit,
                              tune=args.tune, tune_all=args.tune_all)
    except SearchSpaceError as exc:
        log.error(f"Invalid forecast.tuning_search_space, nothing written: {exc}")
        return 1
    except DataRunNotSuccessful:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
