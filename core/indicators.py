"""Technische Indikatoren ohne DB (F-05.01–F-05.03, F-06.02; AP 07).

Formeln aus `pipeline/process_prices.py` (013) bzw. `main:ForecastModeling.feature_engineering`
(`main` @ d9fe228, ForecastModeling.py:71-153), unverändert bis auf die EMA:
`span` statt `com` (Q18c). Berechnet wird über die gesamte Historie des Assets (A-04).
"""

import numpy as np
import pandas as pd

from core.metrics import log_returns


def sma(quote: pd.Series, window: int) -> pd.Series:
    return quote.rolling(window).mean()


def ema(quote: pd.Series, span: int) -> pd.Series:
    """EMA mit α = 2/(span+1); Defaults wie beim MACD (`adjust=True`, kein `min_periods`)."""
    return quote.ewm(span=span).mean()


def rsi(quote: pd.Series, window: int) -> pd.Series:
    delta = quote.diff(1)
    gain = pd.Series(np.where(delta > 0, delta, 0), index=quote.index)
    loss = pd.Series(np.where(delta < 0, -delta, 0), index=quote.index)
    rs = gain.rolling(window=window).mean() / loss.rolling(window=window).mean()
    return 100 - (100 / (1 + rs))


def macd(quote: pd.Series, fast: int, slow: int) -> pd.Series:
    return quote.ewm(span=fast).mean() - quote.ewm(span=slow).mean()


def atr(high: pd.Series, low: pd.Series, quote: pd.Series, window: int) -> pd.Series:
    previous = quote.shift(1)
    true_range = pd.concat(
        [high - low, np.abs(high - previous), np.abs(low - previous)], axis=1
    ).max(axis=1)
    return true_range.rolling(window=window).mean()


def obv(quote: pd.Series, volume: pd.Series) -> pd.Series:
    previous = quote.shift(1)
    signed = np.where(quote > previous, volume, np.where(quote < previous, -volume, 0))
    return pd.Series(signed, index=quote.index).cumsum()


def rolling_vola(returns: pd.Series, window: int) -> pd.Series:
    return returns.rolling(window=window).std()


def price_indicators(quote: pd.Series, high: pd.Series, low: pd.Series,
                     volume: pd.Series, settings) -> pd.DataFrame:
    """Alle Indikatoren für `price_features`; `settings` = `IndicatorSettings`."""
    return pd.DataFrame({
        "sma_short": sma(quote, settings.ma_short),
        "sma_long": sma(quote, settings.ma_long),
        "ema_short": ema(quote, settings.ma_short),
        "ema_long": ema(quote, settings.ma_long),
        "rsi": rsi(quote, settings.rsi_window),
        "macd": macd(quote, settings.macd_fast, settings.macd_slow),
        "atr": atr(high, low, quote, settings.atr_window),
        "obv": obv(quote, volume),
    }, index=quote.index)


def return_indicators(quote: pd.Series, settings) -> pd.DataFrame:
    """Tägliche Log-Rendite und rollierende Volatilität für `return_features`."""
    returns = log_returns(quote)
    return pd.DataFrame({
        "daily_returns": returns,
        "return_vola": rolling_vola(returns, settings.vol_window),
    }, index=quote.index)
