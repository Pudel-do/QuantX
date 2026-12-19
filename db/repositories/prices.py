"""Datenzugriff auf `raw_prices` (F-03.01, Q3, Q8; Upsert, Originalwährung) und lesend auf den
Kurs in `price_features` (AP 09)."""

import pandas as pd
from sqlalchemy import inspect, text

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

    def model_data_columns(self) -> dict[str, str]:
        """Wertspalten der Modelldaten (L5): Spaltenname → Tabelle (`price_features` bzw.
        `return_features`), ohne `asset_id` und `date`."""
        insp = inspect(get_engine())
        columns: dict[str, str] = {}
        for table in ("price_features", "return_features"):
            for col in insp.get_columns(table):
                if col["name"] not in ("asset_id", "date"):
                    columns.setdefault(col["name"], table)
        return columns

    def read_model_data(self, asset_id: int, columns: list[str], data_start: str) -> pd.DataFrame:
        """Modelldaten eines Assets ab `data_start` (F-07.01, AP 10): gewünschte Spalten aus
        `price_features` und `return_features` je Handelstag, Index = Datum (DatetimeIndex),
        aufsteigend. Fehlende Werte bleiben NaN; das Verwerfen übernimmt die Fachlogik (L6)."""
        available = self.model_data_columns()
        unknown = [c for c in columns if c not in available]
        if unknown:
            raise ValueError(f"Unbekannte Spalten der Modelldaten: {', '.join(unknown)}")
        alias = {"price_features": "p", "return_features": "r"}
        select = ", ".join(f"{alias[available[c]]}.{c}" for c in columns)
        sql = (f"SELECT p.date, {select} FROM price_features p "
               "LEFT JOIN return_features r ON r.asset_id = p.asset_id AND r.date = p.date "
               "WHERE p.asset_id = :asset_id AND p.date >= :data_start ORDER BY p.date")
        with get_engine().connect() as conn:
            rows = conn.execute(text(sql), {"asset_id": int(asset_id), "data_start": str(data_start)}).fetchall()
        df = pd.DataFrame(rows, columns=["date"] + list(columns))
        df.index = pd.DatetimeIndex(pd.to_datetime(df.pop("date")), name="date")
        return df.astype(float)
