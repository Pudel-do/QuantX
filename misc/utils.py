"""Allgemeine Hilfsfunktionen (nach der Altcode-Bereinigung in AP 16, F-X.09).

Verblieben ist nur `get_last_business_day` (Enddatum des Kursabrufs, F-02.01). Die Altfunktionen
(Kennzahlen, Umbenennungen, Modell-IDs, Evaluationsgrafik, `read_json` u. a.) sind durch die
Zielmodule ersetzt (FUNCTION_MATRIX Kap. 4) und entfernt.
"""

from datetime import datetime

import pandas as pd


def get_last_business_day() -> str:
    """Letzter Werktag vor heute als ISO-Datum (`YYYY-MM-DD`)."""
    last_bday = datetime.now() - pd.offsets.BDay(1)
    return last_bday.normalize().strftime("%Y-%m-%d")
