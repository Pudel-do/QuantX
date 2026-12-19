"""Eingefrorene Kopie der Kennzahlen aus `main` @ d9fe228, `misc/utils.py:55-73, 168-201`
(MIGRATION_PLAN Kap. 6.3; Referenz für die R-Tests in AP 08).

Inhalt unverändert bis auf Docstrings und das Logging im `except`-Zweig.
`calc_annualized_vola` enthält den Fehler `sqrt(std · 252)` (A-01) und dient nur als Gegenbeispiel.
"""

import numpy as np
import pandas as pd


def cumulate_returns(returns):
    cum_returns = pd.DataFrame()
    for name, values in returns.items():
        try:
            cum_rets = values.cumsum().apply(np.exp)
            cum_rets = cum_rets * 1000
            cum_returns[name] = cum_rets
        except:  # noqa: E722 – wie im Original
            cum_returns[name] = values
    return cum_returns


def calc_annualized_mean_return(returns):
    ann_mean_ret = returns.mean() * 252
    return ann_mean_ret


def calc_total_return(returns):
    total_ret = (np.exp(returns.sum()) - 1)
    return total_ret


def calc_annualized_vola(returns):
    ann_vola = np.sqrt(returns.std() * 252)
    return ann_vola
