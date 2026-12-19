"""Datenzugriff auf `assets` (F-01.01–F-01.05, E-01). Kein Abruf externer Quellen."""

import pandas as pd
from sqlalchemy import bindparam, text

from db.engine import get_engine

MASTER_DATA_COLUMNS = ["long_name", "short_name", "currency", "quote_type"]


class AssetRepository:

    def get_ids(self) -> list[int]:
        with get_engine().connect() as conn:
            rows = conn.execute(text("SELECT asset_id FROM assets ORDER BY asset_id")).fetchall()
        return [r[0] for r in rows]

    def get_tickers(self) -> list[str]:
        with get_engine().connect() as conn:
            rows = conn.execute(text("SELECT ticker FROM assets ORDER BY ticker")).fetchall()
        return [r[0] for r in rows]

    def get_currencies(self) -> dict[int, str | None]:
        """Zuordnung `asset_id` → Währung (`None`, wenn unbekannt) für alle Assets."""
        with get_engine().connect() as conn:
            rows = conn.execute(text("SELECT asset_id, currency FROM assets ORDER BY asset_id")).fetchall()
        return {asset_id: currency for asset_id, currency in rows}

    def get_ticker_ids(self, exclude_benchmark: bool = False) -> dict[str, int]:
        """Zuordnung Ticker → `asset_id` für alle Assets, auf Wunsch ohne Benchmark (Q20o)."""
        sql = "SELECT ticker, asset_id FROM assets"
        if exclude_benchmark:
            sql += " WHERE benchmark_flag = false"
        with get_engine().connect() as conn:
            rows = conn.execute(text(sql + " ORDER BY ticker")).fetchall()
        return {ticker: asset_id for ticker, asset_id in rows}

    def get_forecast_ticker_ids(self) -> dict[str, int]:
        """Zuordnung Ticker → `asset_id` der Assets mit `forecast_flag = true` (Q5g, AP 11a)."""
        with get_engine().connect() as conn:
            rows = conn.execute(text(
                "SELECT ticker, asset_id FROM assets WHERE forecast_flag = true ORDER BY ticker")).fetchall()
        return {ticker: asset_id for ticker, asset_id in rows}

    def upsert_master_data(self, df: pd.DataFrame) -> None:
        """Legt Assets an bzw. aktualisiert ihre Stammdaten (Q16, Q5g).

        `df` enthält `ticker` und die Spalten aus `MASTER_DATA_COLUMNS`. Ein
        fehlender Wert (None/NaN) überschreibt einen gespeicherten Wert nicht.
        """
        if df.empty:
            return
        records = (
            df[["ticker"] + MASTER_DATA_COLUMNS]
            .astype(object)
            .where(df[["ticker"] + MASTER_DATA_COLUMNS].notna(), None)
            .to_dict(orient="records")
        )
        updates = ", ".join(f"{c} = COALESCE(excluded.{c}, assets.{c})" for c in MASTER_DATA_COLUMNS)
        sql = (
            f"INSERT INTO assets (ticker, {', '.join(MASTER_DATA_COLUMNS)}) "
            f"VALUES (:ticker, {', '.join(':' + c for c in MASTER_DATA_COLUMNS)}) "
            f"ON CONFLICT (ticker) DO UPDATE SET {updates}"
        )
        with get_engine().begin() as conn:
            conn.execute(text(sql), records)

    def set_benchmark(self, ticker: str) -> None:
        """Genau das Asset mit diesem Ticker ist Benchmark (Vergleich per `=`, Q12)."""
        with get_engine().begin() as conn:
            conn.execute(
                text(
                    "UPDATE assets SET benchmark_flag = "
                    "CASE WHEN ticker = :ticker THEN true ELSE false END"
                ),
                {"ticker": ticker},
            )

    def set_forecast_flags(self, tickers: list[str]) -> None:
        """`forecast_flag` = true nur für die genannten Ticker, nie für die Benchmark (Q5g)."""
        stmt = text(
            "UPDATE assets SET forecast_flag = "
            "CASE WHEN ticker IN :tickers AND benchmark_flag = false THEN true ELSE false END"
        ).bindparams(bindparam("tickers", expanding=True))
        with get_engine().begin() as conn:
            conn.execute(stmt, {"tickers": list(tickers)})
