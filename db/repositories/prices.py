"""Datenzugriff auf `raw_prices` (F-03.01, Q3, Q8). Rohtabelle: Upsert, Werte in Originalwährung."""

import pandas as pd
from sqlalchemy import text

from db.engine import get_engine
from misc.schema_utils import upsert

RAW_PRICE_KEYS = ["asset_id", "date"]
RAW_PRICE_COLUMNS = ["asset_id", "date", "open", "high", "low", "close", "adj_close", "volume"]


class PriceRepository:

    def upsert_raw(self, df: pd.DataFrame) -> int:
        """Schreibt Rohpreise je Asset und Tag; rückwirkend geänderte Werte (`adj_close`) werden übernommen."""
        return upsert("raw_prices", RAW_PRICE_KEYS, df)

    def read_raw(self, asset_id: int) -> pd.DataFrame:
        """Rohpreise eines Assets in Originalwährung, aufsteigend nach Datum (AP 07)."""
        sql = (
            f"SELECT {', '.join(RAW_PRICE_COLUMNS)} FROM raw_prices "
            "WHERE asset_id = :asset_id ORDER BY date"
        )
        with get_engine().connect() as conn:
            rows = conn.execute(text(sql), {"asset_id": int(asset_id)}).fetchall()
        return pd.DataFrame(rows, columns=RAW_PRICE_COLUMNS)
