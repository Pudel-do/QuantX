import logging

import pandas as pd

from core.finance_adapter import FinanceAdapter
from db.repositories.assets import AssetRepository
from db.repositories.prices import PriceRepository

log = logging.getLogger(__name__)

YF_COLUMNS = {
    "High": "high",
    "Low": "low",
    "Open": "open",
    "Close": "close",
    "Adj Close": "adj_close",
    "Volume": "volume",
}


def fetch_prices(ticker, start):
    """Einzelabruf eines Assets in Originalwährung (Q3); fehlende Daten oder
    Abruffehler → None (protokolliert, Q17e). Kein Sammelabruf (Entscheidung AP 04)."""
    try:
        prices = FinanceAdapter(ticker).get_trade_data(start)
    except Exception:
        log.exception(f"Price download failed for {ticker}, asset skipped")
        return None
    if prices is None or prices.empty:
        log.warning(f"No price data for {ticker}, asset skipped")
        return None
    return prices


def to_raw_prices(prices, asset_id):
    """Abrufergebnis (Index = Datum, Yahoo-Spalten) → Zeilen für `raw_prices`."""
    df = prices.rename(columns=YF_COLUMNS)[list(YF_COLUMNS.values())].copy()
    df.insert(0, "date", pd.to_datetime(prices.index).strftime("%Y-%m-%d"))
    df.insert(0, "asset_id", asset_id)
    return df.reset_index(drop=True)


def run(settings):
    start = settings.data.base_start.isoformat()
    repository = PriceRepository()
    for ticker, asset_id in AssetRepository().get_ticker_ids().items():
        prices = fetch_prices(ticker, start)
        if prices is None:
            continue
        n = repository.upsert_raw(to_raw_prices(prices, asset_id))
        log.info(f"Upserted {n} raw prices for {ticker}")
