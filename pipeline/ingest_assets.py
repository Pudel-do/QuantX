"""Pipeline-Schritt INGEST ASSETS (F-01.01–F-01.05, F-14.04, F-14.05).

Je Asset genau ein `.info`-Aufruf je Lauf (Q11). Daraus entstehen:
- Stammdaten `long_name`, `short_name`, `currency`, `quote_type` (Upsert, Q16, Q5g),
- Stock-Infos aus `settings.data.stock_infos` (Historie im Langformat, Q11).

Betroffen sind alle Assets in `assets` und neue Ticker aus `ticker` und
`benchmark_tick`; die Liste fügt nur hinzu (Q17a, Q17c). Fehlende Daten werden
je Asset protokolliert, der Lauf geht weiter (Q17e).
"""

import logging
import math
from datetime import date, datetime, timezone

import pandas as pd

from core.finance_adapter import FinanceAdapter
from db.repositories.assets import AssetRepository
from db.repositories.stock_infos import StockInfoRepository

log = logging.getLogger(__name__)

# .info-Feld → Spalte in `assets`
INFO_FIELDS = {
    "longName": "long_name",
    "shortName": "short_name",
    "currency": "currency",
    "quoteType": "quote_type",
}


def normalize_ticker(ticker: str) -> str:
    return ticker.upper().strip()


def fetch_info(ticker: str) -> dict | None:
    """Ein `.info`-Aufruf; Fehler oder leere Antwort → None (protokolliert, Q17e).

    Eine Antwort gilt als leer, wenn sie weder Namen noch `quoteType` enthält
    (Yahoo liefert für unbekannte Ticker ein fast leeres dict statt eines Fehlers).
    """
    try:
        info = FinanceAdapter(ticker).get_stock_infos()
    except Exception:
        log.exception(f"Info download failed for {ticker}")
        return None
    if not info or not any(info.get(f) for f in ("longName", "shortName", "quoteType")):
        log.warning(f"No info data for {ticker}")
        return None
    return info


def master_data(ticker: str, info: dict) -> dict:
    return {"ticker": ticker, **{col: info.get(field) for field, col in INFO_FIELDS.items()}}


def _is_number(value) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def stock_info_rows(asset_id: int, ticker: str, info: dict, measures, as_of_date: date) -> list[dict]:
    """Eine Zeile je vorhandener, numerischer Kennzahl; sonst keine Zeile (A-02)."""
    rows = []
    for measure in measures:
        value = info.get(measure)
        if _is_number(value):
            rows.append({"asset_id": asset_id, "as_of_date": as_of_date.isoformat(),
                         "measure": measure, "value": float(value)})
        elif value is None:
            log.info(f"Stock info {measure} not available for {ticker}")
        else:
            log.warning(f"Stock info {measure} for {ticker} is not numeric ({value!r}), skipped")
    return rows


def run(settings, as_of_date: date | None = None):
    """`as_of_date`: Stichtag der Stock-Infos, Standard = aktuelles UTC-Datum (≈ Laufbeginn)."""
    as_of_date = as_of_date or datetime.now(timezone.utc).date()
    assets = AssetRepository()

    benchmark = normalize_ticker(settings.universe.benchmark_tick)
    configured = [normalize_ticker(t) for t in settings.universe.ticker] + [benchmark]
    existing = assets.get_tickers()
    tickers = list(dict.fromkeys(existing + configured))  # Reihenfolge stabil, ohne Doppelte

    infos = {}
    for ticker in tickers:
        info = fetch_info(ticker)
        if info is None:
            if ticker in existing:
                log.warning(f"Master data and stock infos of {ticker} not updated")
            else:
                log.warning(f"New ticker {ticker} not created, retried in the next run")
            continue
        infos[ticker] = info

    assets.upsert_master_data(pd.DataFrame([master_data(t, i) for t, i in infos.items()],
                                           columns=["ticker"] + list(INFO_FIELDS.values())))
    assets.set_benchmark(benchmark)
    assets.set_forecast_flags([normalize_ticker(t) for t in settings.universe.forecast_ticker])

    ids = assets.get_ticker_ids()
    rows = []
    for ticker, info in infos.items():
        rows += stock_info_rows(ids[ticker], ticker, info, settings.data.stock_infos, as_of_date)
    n = StockInfoRepository().upsert(pd.DataFrame(rows, columns=["asset_id", "as_of_date", "measure", "value"]))
    log.info(f"Assets updated: {len(infos)} of {len(tickers)}; stock info values: {n}")
