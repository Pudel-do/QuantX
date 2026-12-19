"""Datenzugriff auf `raw_prices` (F-03.01, Q3, Q8; Upsert, Originalwährung) und lesend auf den
Kurs in `price_features` (AP 09)."""

import pandas as pd
from sqlalchemy import text

from db.engine import get_engine
from misc.schema_utils import upsert

RAW_PRICE_KEYS = ["asset_id", "date"]
RAW_PRICE_COLUMNS = ["asset_id", "date", "open", "high", "low", "close", "adj_close", "volume"]
QUOTE_COLUMNS = ("adj_close", "close")  # erlaubte Werte von `quote_id` (E-07)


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

    def read_quotes(self, asset_id: int, quote_id: str) -> pd.Series:
        """Kurs nach `quote_id` (EUR) aus `price_features`, Index = Datum (Text), aufsteigend (AP 09)."""
        if quote_id not in QUOTE_COLUMNS:
            raise ValueError(f"Unbekannte Kursspalte {quote_id!r}, erlaubt: {', '.join(QUOTE_COLUMNS)}")
        sql = (f"SELECT date, {quote_id} FROM price_features "
               "WHERE asset_id = :asset_id AND " + quote_id + " IS NOT NULL ORDER BY date")
        with get_engine().connect() as conn:
            rows = conn.execute(text(sql), {"asset_id": int(asset_id)}).fetchall()
        return pd.Series([r[1] for r in rows], index=[r[0] for r in rows], name=quote_id, dtype=float)
