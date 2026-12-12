import logging

log = logging.getLogger(__name__)


def run_step(name, fn):
    log.info(f"START {name}")
    try:
        fn()
        log.info(f"SUCCESS {name}")
    except Exception:
        log.exception(f"FAILED {name}")
        raise


def main():
    # Umgebung, Logging und Konfiguration erst beim Start, nicht beim Import (Q20h a).
    # Eine ungültige Konfiguration bricht vor dem ersten Schreibzugriff ab (Q20g b).
    from dotenv import load_dotenv
    from core.logging_config import setup_logging
    from config.settings import load_settings

    load_dotenv()
    setup_logging()
    settings = load_settings()

    from db import init_tables
    from pipeline import ingest_assets
    from pipeline import ingest_raw_prices
    from pipeline import process_prices

    run_step("INITIALIZE TABLES", init_tables.run)
    run_step("INGEST ASSETS", lambda: ingest_assets.run(settings))
    run_step("INGEST RAW PRICES", lambda: ingest_raw_prices.run(settings))
    run_step("PROCESS PRICES", lambda: process_prices.run(settings))


if __name__ == "__main__":
    main()
