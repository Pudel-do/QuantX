"""U-Tests AP 07: Vorverarbeitung, Indikatoren, Renditen (F-04.01–F-04.03, F-05.01–F-05.03,
F-06.01, F-06.02; Q3, Q3c, Q18a–c, A-10, Entscheidungen H1/H2).

Synthetische Daten; die FX-Umrechnung hat keine Regressionsreferenz (H-01).
"""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from core.indicators import ema, obv
from core.metrics import log_returns
from pipeline.process_prices import (
    PRICE_FEATURE_COLUMNS,
    RETURN_FEATURE_COLUMNS,
    drop_missing_quotes,
    fx_factor,
    process_asset,
)

INDICATORS = SimpleNamespace(ma_short=3, ma_long=5, rsi_window=3, macd_fast=2, macd_slow=4,
                             atr_window=3, vol_window=3)


def settings(quote_id="adj_close"):
    return SimpleNamespace(data=SimpleNamespace(quote_id=quote_id),
                           fx=SimpleNamespace(base_currency="EUR"), indicators=INDICATORS)


def raw_prices(dates=("2025-06-23", "2025-06-24", "2025-06-25", "2025-06-26", "2025-06-27",
                      "2025-06-30", "2025-07-01", "2025-07-02")):
    n = len(dates)
    close = np.linspace(100, 107, n)
    return pd.DataFrame({
        "asset_id": 1, "date": list(dates), "open": close - 1, "high": close + 2,
        "low": close - 2, "close": close, "adj_close": close * 0.98, "volume": np.arange(n) * 100 + 1000,
    })


# USD-Kurse; 2025-06-30 (Mo) fehlt → Kurs vom Freitag
USD_RATES = pd.Series([0.90, 0.91, 0.92, 0.93, 0.94, 0.96, 0.97],
                      index=["2025-06-23", "2025-06-24", "2025-06-25", "2025-06-26", "2025-06-27",
                             "2025-07-01", "2025-07-02"])


# --- EUR-Umrechnung (F-04.01, Q3, Q3a, Q3c) --------------------------------------

def test_prices_converted_with_rate_of_day_and_ffill_volume_unchanged():
    raw = raw_prices()

    prices, _, dropped = process_asset(raw, "USD", settings(), {"USD": USD_RATES})

    factor = np.array([0.90, 0.91, 0.92, 0.93, 0.94, 0.94, 0.96, 0.97])
    assert dropped == 0
    for col in ["open", "high", "low", "close", "adj_close"]:
        np.testing.assert_allclose(prices[col], raw[col] * factor, err_msg=col)
    np.testing.assert_array_equal(prices["volume"], raw["volume"])


def test_base_currency_unchanged():
    raw = raw_prices()

    prices, _, _ = process_asset(raw, "EUR", settings(), {})

    pd.testing.assert_frame_equal(prices[["open", "high", "low", "close", "adj_close", "volume"]],
                                  raw[["open", "high", "low", "close", "adj_close", "volume"]],
                                  check_dtype=False)


@pytest.mark.parametrize("currency, rates", [("XXX", {}), (None, {"USD": USD_RATES})])
def test_without_fx_rate_all_rows_dropped_never_factor_one(currency, rates):
    # H2: Währung ohne Kurse bzw. Asset ohne Währung → keine Features in Originalwährung
    prices, returns, dropped = process_asset(raw_prices(), currency, settings(), rates)

    assert prices.empty and returns.empty
    assert dropped == 8


def test_days_before_first_fx_rate_dropped():
    raw = raw_prices(("2025-06-20",) + tuple(USD_RATES.index))

    prices, _, dropped = process_asset(raw, "USD", settings(), {"USD": USD_RATES})

    assert dropped == 1
    assert prices["date"].iloc[0] == "2025-06-23"


def test_fx_factor():
    dates = ["2025-06-27", "2025-06-30"]
    np.testing.assert_allclose(fx_factor(dates, "USD", "EUR", {"USD": USD_RATES}), [0.94, 0.94])
    np.testing.assert_array_equal(fx_factor(dates, "EUR", "EUR", {}), [1.0, 1.0])
    assert np.isnan(fx_factor(dates, "USD", "EUR", {})).all()
    assert np.isnan(fx_factor(dates, None, "EUR", {"USD": USD_RATES})).all()


# --- Fehlende Kurse (F-04.03, Q18b) ------------------------------------------------

def test_rows_without_quote_dropped_and_counted_no_ffill():
    raw = raw_prices()
    raw.loc[2, "adj_close"] = np.nan
    raw.loc[5, "adj_close"] = np.nan

    prices, returns, dropped = process_asset(raw, "EUR", settings(), {})

    assert dropped == 2
    assert len(prices) == len(returns) == 6
    assert "2025-06-25" not in set(prices["date"])  # verworfen, nicht fortgeschrieben
    # Rendite über die Lücke: ln(P_t / P_vorheriger vorhandener Kurs)
    r = returns.set_index("date")["daily_returns"]
    expected = np.log(raw.loc[3, "adj_close"] / raw.loc[1, "adj_close"])
    assert r["2025-06-26"] == pytest.approx(expected)


def test_missing_high_low_volume_keep_row():
    raw = raw_prices()
    raw.loc[4, ["high", "low", "volume"]] = np.nan

    prices, _, dropped = process_asset(raw, "EUR", settings(), {})

    assert dropped == 0 and len(prices) == len(raw)
    assert prices.loc[4, ["high", "low", "volume"]].isna().all()


def test_drop_missing_quotes_uses_quote_id():
    raw = raw_prices()
    raw.loc[0, "close"] = np.nan

    assert drop_missing_quotes(raw, "close")[1] == 1
    assert drop_missing_quotes(raw, "adj_close")[1] == 0


# --- Kursspalte nach quote_id (E-07, Q3b) ------------------------------------------

@pytest.mark.parametrize("quote_id", ["adj_close", "close"])
def test_indicators_and_returns_use_quote_id(quote_id):
    raw = raw_prices()

    prices, returns, _ = process_asset(raw, "EUR", settings(quote_id), {})

    quote = raw[quote_id]
    np.testing.assert_allclose(prices["sma_short"], quote.rolling(3).mean())
    np.testing.assert_allclose(returns["daily_returns"], np.log(quote / quote.shift(1)))


def test_feature_columns_match_target_schema():
    prices, returns, _ = process_asset(raw_prices(), "EUR", settings(), {})

    assert prices.columns.tolist() == PRICE_FEATURE_COLUMNS
    assert "price" not in prices.columns
    assert returns.columns.tolist() == RETURN_FEATURE_COLUMNS == [
        "asset_id", "date", "daily_returns", "return_vola"]


# --- Indikatoren und Renditen (F-05.02, F-06.01, F-06.02) ---------------------------

def test_ema_uses_span():
    # Referenz mit α = 2/(n+1), adjust=True: gewichtetes Mittel mit Gewichten (1-α)^i (Q18c)
    values = pd.Series([10.0, 11.0, 13.0, 12.0, 15.0])
    span = 3
    alpha = 2 / (span + 1)
    expected = [
        sum((1 - alpha) ** i * values[t - i] for i in range(t + 1))
        / sum((1 - alpha) ** i for i in range(t + 1))
        for t in range(len(values))
    ]
    np.testing.assert_allclose(ema(values, span), expected)
    assert not np.allclose(values.ewm(com=span).mean(), expected)  # `com` wäre falsch


def test_log_returns_keep_first_row_nan():
    prices = pd.Series([100.0, 110.0, 99.0])

    r = log_returns(prices)

    assert np.isnan(r.iloc[0])
    np.testing.assert_allclose(r.iloc[1:], [np.log(1.1), np.log(0.9)])


def test_return_vola_is_rolling_std_of_log_returns():
    raw = raw_prices()
    _, returns, _ = process_asset(raw, "EUR", settings(), {})

    expected = np.log(raw["adj_close"] / raw["adj_close"].shift(1)).rolling(3).std()
    np.testing.assert_allclose(returns["return_vola"], expected)


def test_obv_signs_volume_by_price_direction():
    quote = pd.Series([10.0, 11.0, 11.0, 9.0])
    volume = pd.Series([100, 200, 300, 400])

    assert obv(quote, volume).tolist() == [0, 200, 200, -200]
