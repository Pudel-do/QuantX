import logging
import pandas as pd
import numpy as np
import datetime as dt
from core.finance_adapter import FinanceAdapter
from db.repositories.assets import AssetRepository
from misc.schema_utils import *
from misc.utils import *

log = logging.getLogger(__name__)

def read_prices(asset_id):

    query = """
        SELECT asset_id, date, adj_close, high, low, volume
        FROM raw_prices
        WHERE asset_id = :asset_id
        ORDER BY date
        """
    
    df = read_sql(
        query=query,
        params={
            "asset_id": asset_id
        }
    )
    
    return df

def clean_data(df):
    df = df.fillna(method="ffill")

    return df

def build_price_features(df, indicators):

    sma_short = df["price"].rolling(indicators.ma_short).mean()
    sma_long = df["price"].rolling(indicators.ma_long).mean()
    df["sma_short"] = sma_short
    df["sma_long"] = sma_long

    ema_short = df["price"].ewm(indicators.ma_short).mean()
    ema_long = df["price"].ewm(indicators.ma_long).mean()
    df["ema_short"] = ema_short
    df["ema_long"] = ema_long

    rsi_window = indicators.rsi_window
    delta = df["price"].diff(1)
    gain = np.where(delta > 0, delta, 0)
    loss = np.where(delta < 0, -delta, 0)
    gain = pd.Series(gain, index=df.index)
    loss = pd.Series(loss, index=df.index)
    avg_gain = gain.rolling(window=rsi_window).mean()
    avg_loss = loss.rolling(window=rsi_window).mean()
    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))
    df["rsi"] = rsi

    ema_fast = df["price"].ewm(span=indicators.macd_fast)
    ema_slow = df["price"].ewm(span=indicators.macd_slow)
    ema_fast = ema_fast.mean()
    ema_slow = ema_slow.mean()
    macd = ema_fast - ema_slow
    df["macd"] = macd

    high = df["high"]
    low = df["low"]
    high_low = high - low
    high_close = np.abs(high - df["price"].shift(1))
    low_close = np.abs(low - df["price"].shift(1))
    true_range = pd.concat(
        [high_low, high_close, low_close], 
        axis=1
    )
    true_range = true_range.max(axis=1)
    atr = true_range.rolling(window=indicators.atr_window)
    atr = atr.mean()
    df["atr"] = atr
    
    obv = np.where(
        df["price"] > df["price"].shift(1), 
        df["volume"], 
        np.where(
            df["price"] < df["price"].shift(1), 
            -df["volume"],
            0
        )
    )
    obv = pd.Series(obv, index=df.index)
    obv = obv.cumsum()
    df["obv"] = obv

    features = df[
        ["asset_id", "date", "price", 
        "sma_short", "sma_long",
        "ema_short", "ema_long",
        "rsi", "macd", "atr", "obv"
        ]
    ]
    return features

def build_return_features(df, indicators):

    rets = calculate_returns(df["price"])

    vola = rets.rolling(window=indicators.vol_window)
    vola = vola.std()
    
    df["return"] = rets
    df["return_vola"] = vola

    features = df[
        ["asset_id", "date", 
        "return", "return_vola"
        ]
    ]

    return features

def run(settings):
    """Berechnet Features und Renditen je Asset neu und ersetzt sie je Asset (Q8)."""
    indicators = settings.indicators
    for asset_id in AssetRepository().get_ids():
        raw_prices = read_prices(asset_id)
        if raw_prices.empty:
            log.warning(f"No raw prices for asset_id {asset_id}, asset skipped")
            continue
        raw_prices["price"] = raw_prices["adj_close"]
        price_features = build_price_features(raw_prices, indicators)
        return_features = build_return_features(raw_prices, indicators)

        replace_for_asset("price_features", asset_id, price_features)
        replace_for_asset("return_features", asset_id, return_features)
        log.info(f"Replaced {len(price_features)} feature rows for asset_id {asset_id}")


if __name__ == "__main__":
    raise SystemExit("Bitte über run_pipeline.py starten.")