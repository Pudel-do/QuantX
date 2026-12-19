"""Pipeline-Schritt: Vorverarbeitung, Indikatoren, Renditen (F-04.01–F-04.03, F-05.01–F-05.03,
F-06.01, F-06.02; AP 07).

Je Asset: `raw_prices` (Originalwährung) → EUR über `fx_rates` → Zeilen ohne Kurs
verwerfen → Indikatoren und Renditen → `price_features`/`return_features` je Asset
ersetzt (Q8).

Regeln:
- EUR-Umrechnung (Q3, Q3a, Q3c): `open`, `high`, `low`, `close`, `adj_close` × Kurs zum
  Handelstag (letzter Kurs am oder vor dem Tag), `volume` unverändert. Assets in
  Basiswährung bleiben unverändert.
- Ohne Kurs (Währung unbekannt, keine Kurse, kein Kurs vor dem Tag) werden die
  EUR-Werte NaN, nie Faktor 1 (A-10). Ohne Kurs nach `quote_id` entfällt die Zeile
  (Q18b); bleibt keine Zeile übrig, wird das Asset mit Warnung übersprungen (H2).
- Kursspalte nach `quote_id` (`adj_close` | `close`, E-07, Q3b); kein ffill von
  Kursen; NaN in `high`/`low`/`volume` bleiben (Q18b).
- Echte Handelstage je Asset, kein gemeinsames Raster (Q18a).
"""

import logging

import numpy as np
import pandas as pd

from core.fx import rates_as_of
from core.indicators import price_indicators, return_indicators
from db.repositories.assets import AssetRepository
from db.repositories.fx_rates import FxRateRepository
from db.repositories.prices import PriceRepository
from misc.schema_utils import replace_for_asset

log = logging.getLogger(__name__)

PRICE_COLUMNS = ["open", "high", "low", "close", "adj_close"]
PRICE_FEATURE_COLUMNS = (
    ["asset_id", "date"] + PRICE_COLUMNS + ["volume"]
    + ["sma_short", "sma_long", "ema_short", "ema_long", "rsi", "macd", "atr", "obv"]
)
RETURN_FEATURE_COLUMNS = ["asset_id", "date", "daily_returns", "return_vola"]


def fx_factor(dates, currency, base_currency, rates: dict[str, pd.Series]) -> np.ndarray:
    """Umrechnungsfaktor je Handelstag: 1 in Basiswährung, sonst Kurs zum Tag, ohne Kurs NaN."""
    if currency == base_currency:
        return np.ones(len(dates))
    series = rates.get(currency) if currency is not None else None
    if series is None:
        return np.full(len(dates), np.nan)
    return rates_as_of(dates, series)


def to_base_currency(raw: pd.DataFrame, factor: np.ndarray) -> pd.DataFrame:
    """Kursspalten × Faktor; `volume` und übrige Spalten unverändert."""
    df = raw.copy()
    df[PRICE_COLUMNS] = df[PRICE_COLUMNS].astype(float).mul(factor, axis=0)
    return df


def drop_missing_quotes(df: pd.DataFrame, quote_id: str) -> tuple[pd.DataFrame, int]:
    """Verwirft Zeilen ohne Kurs nach `quote_id` (Q18b); liefert Daten und Anzahl verworfener Zeilen."""
    mask = df[quote_id].notna()
    return df[mask].reset_index(drop=True), int((~mask).sum())


def build_price_features(df: pd.DataFrame, quote_id: str, indicators) -> pd.DataFrame:
    features = price_indicators(df[quote_id], df["high"], df["low"], df["volume"], indicators)
    return pd.concat([df, features], axis=1)[PRICE_FEATURE_COLUMNS]


def build_return_features(df: pd.DataFrame, quote_id: str, indicators) -> pd.DataFrame:
    features = return_indicators(df[quote_id], indicators)
    return pd.concat([df[["asset_id", "date"]], features], axis=1)[RETURN_FEATURE_COLUMNS]


def process_asset(raw: pd.DataFrame, currency, settings, rates) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """Rohpreise eines Assets → (price_features, return_features, verworfene Zeilen)."""
    quote_id = settings.data.quote_id
    factor = fx_factor(raw["date"], currency, settings.fx.base_currency, rates)
    prices, dropped = drop_missing_quotes(to_base_currency(raw, factor), quote_id)
    if prices.empty:
        return prices, prices, dropped
    return (
        build_price_features(prices, quote_id, settings.indicators),
        build_return_features(prices, quote_id, settings.indicators),
        dropped,
    )


def run(settings):
    """Berechnet Features und Renditen je Asset neu und ersetzt sie je Asset (Q8)."""
    base = settings.fx.base_currency
    currencies = AssetRepository().get_currencies()
    foreign = sorted({c for c in currencies.values() if c is not None and c != base})
    rates = FxRateRepository().read_rates(foreign)  # einmal je Lauf (H3)
    prices_repo = PriceRepository()

    for asset_id, currency in currencies.items():
        raw = prices_repo.read_raw(asset_id)
        if raw.empty:
            log.warning(f"No raw prices for asset_id {asset_id}, asset skipped")
            continue
        if currency is None:
            log.warning(f"No currency for asset_id {asset_id}: no conversion to {base} possible")
        elif currency != base and currency not in rates:
            log.warning(f"No FX rates for {currency} (asset_id {asset_id}): no conversion to {base} possible")

        price_features, return_features, dropped = process_asset(raw, currency, settings, rates)
        if dropped:
            log.warning(f"asset_id {asset_id}: {dropped} rows without {settings.data.quote_id} in {base} dropped")
        if price_features.empty:
            log.warning(f"No prices in {base} for asset_id {asset_id}, asset skipped")
            continue

        replace_for_asset("price_features", asset_id, price_features)
        replace_for_asset("return_features", asset_id, return_features)
        log.info(f"Replaced {len(price_features)} feature rows for asset_id {asset_id}")


if __name__ == "__main__":
    raise SystemExit("Bitte über run_pipeline.py starten.")
