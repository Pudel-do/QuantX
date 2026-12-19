"""MA-Strategie ohne DB und ohne Dash (F-05.04, F-05.05; Q4, Q4b, Q18d, Q18g; AP 09).

- `backtest`: Einzel-Backtest einer Kombination wie `main:DataAnalysis.vectorized_backtesting`
  (ab der eigenen SMA2). Position +1, wenn SMA1 > SMA2, sonst −1; Strategierendite =
  Position(t−1) · Log-Rendite(t). Verbraucher: Dashboard (AP 15, Q20i).
- `optimize`: Grid-Optimierung wie `main:DataAnalysis.ma_optimization` (Kriterium: maximale
  Outperformance), aber alle Kombinationen auf demselben Fenster ab der längsten SMA2 (A-09)
  und mit Mindesthistorie `max(SMA2) + 2` (A-07). Alle Kombinationen werden als Matrix bewertet.
- `optimization_sample`: Stichprobe nach `use_ma_training` wie `main:misc/utils.ts_train_test_split`.

Kennzahlen kommen aus `core/metrics.py` (Q2c).
"""

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd

from core.metrics import log_returns, total_return


@dataclass(frozen=True)
class MaOptimum:
    """Ergebnis der Grid-Optimierung; Renditen als exp(Σr) − 1 (J1)."""
    sma_short_window: int
    sma_long_window: int
    market_return: float
    strategy_return: float
    outperformance: float
    sample_start: object
    sample_end: object


def min_history(sma2_values: Iterable[int]) -> int:
    """Mindestzahl gültiger Kurse für die Optimierung (Q18d): längste SMA2 + 2."""
    return max(sma2_values) + 2


def optimization_sample(quotes: pd.Series, use_train: bool, train_ratio: float) -> pd.Series:
    """Stichprobe der Optimierung: alle Kurse oder die ersten `int(n · train_ratio)` (Q4b, J6)."""
    if not use_train:
        return quotes
    return quotes.iloc[: int(len(quotes) * train_ratio)]


def backtest(quotes: pd.Series, sma1: int, sma2: int) -> pd.DataFrame:
    """Einzel-Backtest einer Kombination (F-05.04), fachlich wie `main`.

    Spalten: `quote`, `sma1`, `sma2`, `position`, `returns`, `strategy`; Zeilen ab dem
    zweiten Tag mit definierter SMA2. Kumulierte Werte über
    `metrics.cumulate_returns(start=1)`.
    """
    quotes = quotes.dropna()
    data = pd.DataFrame({
        "quote": quotes,
        "sma1": quotes.rolling(sma1).mean(),
        "sma2": quotes.rolling(sma2).mean(),
    }).dropna()
    data["position"] = np.where(data["sma1"] > data["sma2"], 1, -1)
    data["returns"] = log_returns(data["quote"])
    data["strategy"] = data["position"].shift(1) * data["returns"]
    return data.dropna()


def optimize(quotes: pd.Series, sma1_values: Iterable[int], sma2_values: Iterable[int]) -> MaOptimum | None:
    """Beste Kombination auf dem gemeinsamen Fenster (F-05.05, Q18g); `None` bei zu kurzer Reihe.

    Fenster: Renditen ab dem Tag `max(SMA2)` (0-basiert), d. h. die erste Position stammt
    vom ersten Tag, an dem die längste SMA2 definiert ist. Bei Gleichstand gewinnt die erste
    Kombination in Grid-Reihenfolge (kleinste SMA1, dann kleinste SMA2; J2).
    """
    quotes = quotes.dropna()
    short_windows = sorted(int(w) for w in sma1_values)
    long_windows = sorted(int(w) for w in sma2_values)
    start = max(long_windows)
    if len(quotes) < min_history(long_windows):
        return None

    short = np.column_stack([quotes.rolling(w).mean().to_numpy() for w in short_windows])
    long = np.column_stack([quotes.rolling(w).mean().to_numpy() for w in long_windows])
    # Position am Vortag jeder bewerteten Rendite: Form (Tage, SMA1, SMA2)
    position = np.where(short[start - 1:-1, :, None] > long[start - 1:-1, None, :], 1.0, -1.0)

    returns = log_returns(quotes).iloc[start:]
    strategy = pd.DataFrame(
        returns.to_numpy()[:, None] * position.reshape(len(returns), -1), index=returns.index)
    market_return = float(total_return(returns))
    strategy_returns = total_return(strategy).to_numpy()
    outperformance = strategy_returns - market_return

    best = int(np.argmax(outperformance))
    i, j = divmod(best, len(long_windows))
    return MaOptimum(
        sma_short_window=short_windows[i],
        sma_long_window=long_windows[j],
        market_return=market_return,
        strategy_return=float(strategy_returns[best]),
        outperformance=float(outperformance[best]),
        sample_start=returns.index[0],
        sample_end=returns.index[-1],
    )
