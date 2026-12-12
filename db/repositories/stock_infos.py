"""Datenzugriff auf `stock_infos` (F-14.05, Q11). Historientabelle: nur Upsert, nie löschen."""

import pandas as pd

from misc.schema_utils import upsert

STOCK_INFO_KEYS = ["asset_id", "as_of_date", "measure"]


class StockInfoRepository:

    def upsert(self, df: pd.DataFrame) -> int:
        """Schreibt Werte je Asset, Stichtag und Kennzahl; am selben Tag gewinnt der letzte Lauf."""
        return upsert("stock_infos", STOCK_INFO_KEYS, df)
