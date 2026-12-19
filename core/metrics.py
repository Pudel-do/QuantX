"""Finanzkennzahlen ohne DB und ohne Dash (MIGRATION_PLAN Kap. 1.2).

AP 07 legt das Modul mit der täglichen Log-Rendite an (F-06.01, Entscheidung H1);
AP 08 ergänzt Gesamt- und annualisierte Rendite, Volatilität, Sharpe,
Kumulierung, Korrelation und Fehlermaße (F-06.03–F-06.07, F-08.03).
"""

import numpy as np
import pandas as pd


def log_returns(prices: pd.Series) -> pd.Series:
    """Tägliche Log-Rendite `ln(P_t / P_t-1)` auf der übergebenen Zeitachse.

    Formel wie `main:misc/utils.calculate_returns`, die erste Beobachtung bleibt
    aber als NaN erhalten (gleiche Zeilen wie die Kurse). Die Zeitachse sind die
    echten Handelstage des Assets (Q18a), es gibt kein gemeinsames Raster.
    """
    return np.log(prices / prices.shift(1))
