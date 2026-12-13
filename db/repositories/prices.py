"""Datenzugriff auf `raw_prices` (F-03.01, Q3, Q8). Rohtabelle: Upsert, Werte in Originalwährung.

Das Lesen der Rohpreise für die Verarbeitung zieht mit AP 07 hierher (Entscheidung AP 04).
"""

import pandas as pd

from misc.schema_utils import upsert

RAW_PRICE_KEYS = ["asset_id", "date"]


class PriceRepository:

    def upsert_raw(self, df: pd.DataFrame) -> int:
        """Schreibt Rohpreise je Asset und Tag; rückwirkend geänderte Werte (`adj_close`) werden übernommen."""
        return upsert("raw_prices", RAW_PRICE_KEYS, df)
