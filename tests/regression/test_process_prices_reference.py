"""R-Tests AP 07: Indikatoren und Renditen gegen die Referenzdaten aus `main` @ d9fe228.

Eingabe: `features/daily_trading_data.pkl` (Tagesdaten je Ticker, echte Handelstage, EUR), mit dem
Kurs aus `main` (`closing_quotes.csv`) an den gemeinsamen Tagen (`with_main_quotes`, H-04). Sie durchläuft `process_prices.process_asset` mit Währung EUR, also ohne FX (H-01).

- F-05.03, F-06.02 gegen `data/processed/model_data.pkl` (H-02). `main` hat die Indikatoren
  auf denselben echten Handelstagen ab `model_start` = `base_start` = 2020-01-01 berechnet
  (merge_features → data_cleaning (dropna) → feature_engineering). Verglichen wird auf den
  Tagen der Referenz, also nach der Vorlaufphase (A-04). Befund: Abweichung ≤ 1e-12,
  auch für MACD und OBV. Daher eine enge gemeinsame Toleranz statt der im Plan
  vorgesehenen Vergleiche über Tagesdifferenzen.
- F-06.01 gegen `data/raw/stock_returns.csv` (Werktagsraster): nur Tage, an denen `main` eine
  Rendite hat, d. h. ohne Lücke in t und t-1 (A-06).

Parameter wie in `main` (`parameter.legacy.json`): RSI/ATR/Vola 14, MACD 12/24, Kurs ADJUSTED_CLOSE.
Ticker: Test-Ticker (Q20m); mit `QUANTX_REGRESSION_ALL=1` alle 36 (Y2).
"""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from pipeline.process_prices import process_asset
from tests.regression.reference import (REGRESSION_TICKERS, load_reference, select_tickers,
                                        with_main_quotes)

pytestmark = pytest.mark.regression

ATOL = 1e-9
MAIN_INDICATORS = SimpleNamespace(ma_short=40, ma_long=120, rsi_window=14, macd_fast=12,
                                  macd_slow=24, atr_window=14, vol_window=14)
SETTINGS = SimpleNamespace(data=SimpleNamespace(quote_id="adj_close"),
                           fx=SimpleNamespace(base_currency="EUR"),
                           indicators=MAIN_INDICATORS)
YF_TO_RAW = {"OPEN": "open", "HIGH": "high", "LOW": "low", "CLOSE": "close",
             "ADJUSTED_CLOSE": "adj_close", "VOLUME": "volume"}


def to_raw(trading_data: pd.DataFrame) -> pd.DataFrame:
    raw = trading_data.rename(columns=YF_TO_RAW)[list(YF_TO_RAW.values())]
    raw.insert(0, "date", trading_data.index.strftime("%Y-%m-%d"))
    raw.insert(0, "asset_id", 1)
    return raw.reset_index(drop=True)


@pytest.fixture(scope="module")
def processed():
    trading = with_main_quotes(
        select_tickers(load_reference("features/daily_trading_data.pkl"), REGRESSION_TICKERS))
    result = {}
    for ticker, data in trading.items():
        prices, returns, dropped = process_asset(to_raw(data), "EUR", SETTINGS, rates={})
        assert dropped == 0
        result[ticker] = (prices.set_index(pd.to_datetime(prices["date"])),
                          returns.set_index(pd.to_datetime(returns["date"])))
    return result


@pytest.mark.parametrize("ticker", REGRESSION_TICKERS)
def test_indicators_match_main_after_warmup(processed, ticker):
    reference = select_tickers(load_reference("data/processed/model_data.pkl"), REGRESSION_TICKERS)[ticker]
    prices, returns = processed[ticker]
    days = reference.index
    assert days.isin(prices.index).all()

    pairs = {"QUOTE": prices["adj_close"], "RSI": prices["rsi"], "MACD": prices["macd"],
             "ATR": prices["atr"], "OBV": prices["obv"], "RETURN_VOLATILITY": returns["return_vola"]}
    for ref_col, ours in pairs.items():
        np.testing.assert_allclose(ours.loc[days], reference[ref_col], rtol=0, atol=ATOL,
                                   err_msg=f"{ticker} {ref_col}")


@pytest.mark.parametrize("ticker", REGRESSION_TICKERS)
def test_daily_returns_match_main_on_days_without_gap(processed, ticker):
    reference = select_tickers(load_reference("data/raw/stock_returns.csv"), REGRESSION_TICKERS)[ticker]
    reference.index = pd.to_datetime(reference.index)
    reference = reference.dropna()  # NaN in main = Lücke in t oder t-1 (A-06)
    _, returns = processed[ticker]

    assert reference.index.isin(returns.index).all()
    np.testing.assert_allclose(returns.loc[reference.index, "daily_returns"], reference,
                               rtol=0, atol=ATOL)
    # Auf echten Handelstagen gibt es nach der ersten Beobachtung keine NaN-Rendite (Q18a)
    assert returns["daily_returns"].iloc[1:].notna().all()
