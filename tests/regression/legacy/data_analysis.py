"""Eingefrorene Kopie aus `main` @ d9fe228, `DataAnalysis.py:75-161`
(`vectorized_backtesting`, `ma_optimization`; MIGRATION_PLAN Kap. 6.3; Referenz für AP 09).

Inhalt unverändert bis auf Docstrings; `CONST_COLS[...]` durch die Werte aus
`main:config/constant.json` ersetzt (QUOTE, SMA1, SMA2, POSITION, RETURNS, STRATEGY,
MARKET, PERFORMANCE). Grid fest wie in `main` (20–60/4, 180–280/10).
"""

from itertools import product

import numpy as np
import pandas as pd


def vectorized_backtesting(quotes, SMA1, SMA2):
    quotes = quotes.dropna()
    sma1 = quotes.rolling(SMA1).mean()
    sma2 = quotes.rolling(SMA2).mean()

    data = pd.DataFrame(quotes)
    data.columns = ["QUOTE"]
    data["SMA1"] = sma1
    data["SMA2"] = sma2
    data = data.dropna()
    position_mask = np.where(
        data["SMA1"] > data["SMA2"],
        1, -1
    )
    data["POSITION"] = position_mask
    data["RETURNS"] = np.log(
        data["QUOTE"] / data["QUOTE"].shift(1)
    )
    strategy = data["POSITION"].shift(1) * data["RETURNS"]
    data["STRATEGY"] = strategy
    data = data.dropna()
    return data


def ma_optimization(quotes):
    total_results_list = []
    sma1 = range(20, 61, 4)
    sma2 = range(180, 281, 10)
    for SMA1, SMA2 in product(sma1, sma2):
        ma_data = vectorized_backtesting(
            quotes=quotes,
            SMA1=SMA1,
            SMA2=SMA2
        )
        performance = np.exp(
            ma_data[["RETURNS", "STRATEGY"]].sum()
        )
        market = performance["RETURNS"]
        strategy = performance["STRATEGY"]
        results = {
            "SMA1": int(SMA1),
            "SMA2": int(SMA2),
            "MARKET": market,
            "STRATEGY": strategy,
            "PERFORMANCE": strategy - market
        }
        total_results_list.append(results)
    total_results = pd.DataFrame(total_results_list)
    total_results = total_results.sort_values(
        by="PERFORMANCE",
        ascending=False
    )
    optimal_result = total_results.iloc[0, :]
    return optimal_result
