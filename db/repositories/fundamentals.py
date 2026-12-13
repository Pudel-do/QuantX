"""Datenzugriff auf `fundamentals_raw` (F-14.02, Q10b, Q8). Rohtabelle: Upsert, Werte in Berichtswährung.

Die Tabelle `fundamentals` (EUR) folgt in AP 06.
"""

import pandas as pd

from misc.schema_utils import upsert

FUNDAMENTAL_KEYS = ["asset_id", "report_date", "period", "measure"]


class FundamentalsRepository:

    def upsert_raw(self, df: pd.DataFrame) -> int:
        """Schreibt Kennzahlen je Asset, Berichtsdatum, Periode und Kennzahl; geänderte Werte werden übernommen."""
        return upsert("fundamentals_raw", FUNDAMENTAL_KEYS, df)
