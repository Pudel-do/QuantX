"""Datenzugriff auf `assets` (F-01.01–F-01.05, E-01). Kein Abruf externer Quellen."""

import pandas as pd
from sqlalchemy import bindparam, text

from db.engine import get_engine

MASTER_DATA_COLUMNS = ["long_name", "short_name", "currency", "quote_type"]

# Tabellen mit Daten eines Assets in Löschreihenfolge (abhängige zuerst, `assets` zuletzt) für
# `remove_asset` (F-01.06, Q17d, AP 11b). `model_versions` hat keine `asset_id` und wird über
# `model_configs` erreicht. Nicht betroffen: `fx_rates` (je Währung), `pipeline_runs`.
# Jede neue Tabelle mit `asset_id` muss hier eingetragen werden (Test prüft das).
ASSET_TABLES: tuple[str, ...] = (
    "forecasts",
    "model_versions",
    "model_configs",
    "ma_strategy",
    "fundamentals",
    "fundamentals_raw",
    "stock_infos",
    "return_features",
    "price_features",
    "raw_prices",
    "assets",
)
_VERSIONS_OF_ASSET = "config_id IN (SELECT config_id FROM model_configs WHERE asset_id = :a)"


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

    # --- Entfernen eines Assets (F-01.06, Q17d; AP 11b) -------------------------------------

    @staticmethod
    def _where(table: str) -> str:
        return _VERSIONS_OF_ASSET if table == "model_versions" else "asset_id = :a"

    def asset_data_counts(self, asset_id: int) -> dict[str, int]:
        """Zeilen je Tabelle, die `remove_asset` löschen würde (für die Rückfrage)."""
        with get_engine().connect() as conn:
            return {t: int(conn.execute(text(f"SELECT COUNT(*) FROM {t} WHERE {self._where(t)}"),
                                        {"a": int(asset_id)}).scalar_one())
                    for t in ASSET_TABLES}

    def remove_asset(self, asset_id: int) -> dict[str, int]:
        """Löscht das Asset und alle seine Daten in einer Transaktion (Q17d). Liefert die
        gelöschten Zeilen je Tabelle. Modelldateien entfernt der Aufrufer."""
        deleted = {}
        with get_engine().begin() as conn:
            for table in ASSET_TABLES:
                deleted[table] = conn.execute(text(f"DELETE FROM {table} WHERE {self._where(table)}"),
                                              {"a": int(asset_id)}).rowcount
        return deleted
