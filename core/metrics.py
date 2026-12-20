"""Finanzkennzahlen ohne DB und ohne Dash (MIGRATION_PLAN Kap. 1.2; Q2, Q2a–c, Q7c).

Alle Kennzahlen stehen nur hier (Q2c). Die Funktionen nehmen eine Series (ein Asset)
oder einen DataFrame (Spalten = Assets, spaltenweise in einem Aufruf). Eingabe sind
tägliche Log-Renditen auf den echten Handelstagen des Assets (Q18a).

Regeln (AP 08):
- NaN werden je Spalte übergangen, wie das frühere `dropna()` je Asset.
- Ohne gültige Beobachtung ist das Ergebnis NaN, auch bei der Gesamtrendite
  (Entscheidung I1; `main` lieferte dort 0).
- Annualisierung mit der zentralen Konstante `TRADING_DAYS`.
"""

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def log_returns(prices: pd.Series) -> pd.Series:
    """Tägliche Log-Rendite `ln(P_t / P_t-1)` auf der übergebenen Zeitachse (F-06.01).

    Formel wie `main:misc/utils.calculate_returns`, die erste Beobachtung bleibt
    aber als NaN erhalten (gleiche Zeilen wie die Kurse). Die Zeitachse sind die
    echten Handelstage des Assets (Q18a), es gibt kein gemeinsames Raster.
    """
    return np.log(prices / prices.shift(1))


def total_return(returns):
    """Gesamtrendite `exp(Σr) − 1` (F-06.03, Q2b); ohne Beobachtung NaN (I1)."""
    return np.exp(returns.sum(min_count=1)) - 1


def annualized_return(returns):
    """Annualisierte Rendite `mean(r) · 252`, stetig/arithmetisch (F-06.03, Q2b)."""
    return returns.mean() * TRADING_DAYS


def annualized_vola(returns):
    """Annualisierte Volatilität `std(r) · sqrt(252)` mit `ddof=1` (F-06.04, Q2, A-01).

    Korrektur gegenüber `main` (`sqrt(std · 252)`). Weniger als zwei Beobachtungen → NaN.
    """
    return returns.std(ddof=1) * np.sqrt(TRADING_DAYS)


def portfolio_volatility(weights, daily_cov) -> float:
    """Annualisierte Portfoliovolatilität `sqrt(wᵀ · Σ · 252 · w)` (F-10.04, Q2c): Matrixform von
    `annualized_vola` für eine Gewichtung; `daily_cov` = Kovarianz der täglichen Renditen."""
    w = np.asarray(weights, dtype=float)
    variance = float(w @ (np.asarray(daily_cov, dtype=float) * TRADING_DAYS) @ w)
    return float(np.sqrt(max(variance, 0.0)))


def sharpe_ratio(returns, risk_free_rate: float = 0.0):
    """Sharpe Ratio `(ann. Rendite − risk_free_rate) / ann. Vola` (F-06.05, Q2a, I2).

    `risk_free_rate` ist ein Jahreszins (Konfiguration `portfolio.risk_free_rate`, vom
    Aufrufer übergeben). Bei Vola 0 oder NaN ist das Ergebnis NaN (I1).
    """
    vola = annualized_vola(returns)
    excess = annualized_return(returns) - risk_free_rate
    if isinstance(vola, pd.Series):
        return excess / vola.where(vola > 0)
    return excess / vola if vola > 0 else np.nan


def cumulate_returns(returns, start: float = 1000.0):
    """Kumulierte Renditen `start · exp(cumsum(r))` über alle Spalten (F-06.06).

    Startwert 1000 wie `main:misc/utils.cumulate_returns`; die MA-Strategie nutzt 1
    (`main:DataAnalysis.py:52-57`). NaN bleiben an ihrer Stelle, die Summe läuft weiter.
    """
    return start * np.exp(returns.cumsum())


def correlation(returns: pd.DataFrame) -> pd.DataFrame:
    """Pearson-Korrelation der Spalten, paarweise über die gemeinsamen Beobachtungen
    (NaN-Lücken je Paar ausgelassen, kein ffill; F-06.07, Q18a)."""
    return returns.corr(method="pearson")


def forecast_errors(actual, predicted):
    """RMSE, MAE und MAPE in einer vektorisierten Funktion (F-08.03, Q7c, I3).

    - `actual`: 1-D (Ist-Werte); `predicted`: 1-D oder 2-D (Spalten = Prognosen,
      z. B. Modelle), gleiche Länge. Ein 2-D-`actual` muss die Form von `predicted` haben.
    - Paare mit NaN in Ist oder Prognose werden ausgelassen; `n_obs` = Anzahl gültiger Paare.
    - MAPE als Anteil (nicht in %), Nenner wie sklearn `max(|Ist|, eps)`.
    - Ohne gültiges Paar sind alle Werte NaN.

    Rückgabe: Series (`rmse`, `mae`, `mape`, `n_obs`) bei 1-D-Prognose, sonst
    DataFrame mit einer Zeile je Prognosespalte.
    """
    pred = np.asarray(predicted, dtype=float)
    single = pred.ndim == 1
    if single:
        pred = pred[:, None]
    act = np.asarray(actual, dtype=float)
    if act.ndim == 1:
        act = np.broadcast_to(act[:, None], pred.shape)
    if act.shape != pred.shape:
        raise ValueError(f"Form von actual {act.shape} passt nicht zu predicted {pred.shape}")

    valid = ~(np.isnan(act) | np.isnan(pred))
    n_obs = valid.sum(axis=0)
    abs_err = np.where(valid, np.abs(pred - act), 0.0)
    denom = np.maximum(np.abs(np.where(valid, act, 1.0)), np.finfo(float).eps)
    with np.errstate(invalid="ignore", divide="ignore"):
        rmse = np.sqrt((abs_err ** 2).sum(axis=0) / n_obs)
        mae = abs_err.sum(axis=0) / n_obs
        mape = (abs_err / denom).sum(axis=0) / n_obs

    result = pd.DataFrame({"rmse": rmse, "mae": mae, "mape": mape, "n_obs": n_obs})
    if single:
        return result.iloc[0]
    if isinstance(predicted, pd.DataFrame):
        result.index = predicted.columns
    return result
