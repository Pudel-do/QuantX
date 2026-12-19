"""Einstiegspunkt der Datenpipeline (F-X.03, F-13.03).

Ablauf: Konfiguration laden und prüfen → Schema anlegen → Lauf in
`pipeline_runs` (`pipeline = 'data'`) → Schritte aus `DATA_STEPS` → `success`.
Jeder Schrittfehler beendet den Lauf mit `failed` (Q9, Q17e). Fehlende Daten
einzelner Assets behandeln die Schritte selbst (protokollieren, weiter).
"""

import logging

log = logging.getLogger(__name__)


def data_steps():
    """Schritte der Datenpipeline in Ausführungsreihenfolge; je Schritt `fn(settings)`.

    Zielreihenfolge (Q18h): Assets/Stammdaten/Stock-Infos → Rohpreise →
    Fundamentaldaten roh → FX → process_prices → MA-Strategie →
    Fundamentaldaten EUR. Spätere APs hängen ihren Schritt hier ein.
    """
    from pipeline import ingest_assets
    from pipeline import ingest_fundamentals
    from pipeline import ingest_fx_rates
    from pipeline import ingest_raw_prices
    from pipeline import optimize_ma_strategy
    from pipeline import process_fundamentals
    from pipeline import process_prices

    return [
        ("INGEST ASSETS", ingest_assets.run),
        ("INGEST RAW PRICES", ingest_raw_prices.run),
        ("INGEST FUNDAMENTALS", ingest_fundamentals.run),
        ("INGEST FX RATES", ingest_fx_rates.run),
        ("PROCESS PRICES", process_prices.run),
        ("OPTIMIZE MA STRATEGY", optimize_ma_strategy.run),
        ("PROCESS FUNDAMENTALS", process_fundamentals.run),
    ]


def run_step(name, fn):
    log.info(f"START {name}")
    try:
        fn()
        log.info(f"SUCCESS {name}")
    except BaseException:
        log.exception(f"FAILED {name}")
        raise


def run_data_pipeline(settings, steps=None) -> int:
    """Führt die Datenpipeline als protokollierten Lauf aus; liefert die `run_id`.

    Das Schema wird vor dem Laufbeginn angelegt, da `pipeline_runs` erst danach
    existiert; ein Fehler dort erzeugt nur einen Logeintrag.
    """
    from db import init_tables
    from db.repositories.pipeline_runs import PipelineRunRepository

    run_step("INITIALIZE TABLES", init_tables.run)

    runs = PipelineRunRepository()
    run_id = runs.start("data")
    log.info(f"Pipeline run {run_id} (data) started")
    try:
        for name, fn in (steps if steps is not None else data_steps()):
            run_step(name, lambda: fn(settings))
    except BaseException:
        runs.finish(run_id, "failed")
        log.error(f"Pipeline run {run_id} (data) failed")
        raise
    runs.finish(run_id, "success")
    log.info(f"Pipeline run {run_id} (data) finished successfully")
    return run_id


def main():
    # Umgebung, Logging und Konfiguration erst beim Start, nicht beim Import (Q20h a).
    # Eine ungültige Konfiguration bricht vor dem ersten Schreibzugriff ab (Q20g b).
    from dotenv import load_dotenv
    from core.logging_config import setup_logging
    from config.settings import load_settings

    load_dotenv()
    setup_logging()
    settings = load_settings()
    run_data_pipeline(settings)


if __name__ == "__main__":
    main()
