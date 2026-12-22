import logging


def setup_logging():
    """Konfiguriert das Logging; wird von den Einstiegspunkten aufgerufen (Q20h a).

    Seit AP 16 (F-X.09) ohne Import-Nebeneffekt: `app.py`, `run_pipeline.py`,
    `run_forecast_pipeline.py` und `run_maintenance.py` rufen die Funktion in `main()` auf.
    """
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
