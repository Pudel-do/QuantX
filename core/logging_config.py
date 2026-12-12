import logging


def setup_logging():
    """Konfiguriert das Logging; wird von den Einstiegspunkten aufgerufen (Q20h a)."""
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


# Import-Nebeneffekt bleibt, solange Altcode darauf angewiesen ist;
# entfällt mit der Altcode-Bereinigung (F-X.09, AP 16).
setup_logging()
