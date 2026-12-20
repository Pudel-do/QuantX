"""Portfolio-Modul ohne DB und ohne Dash (F-10.01–F-10.08, F-11.01–F-11.05; Q20a–Q20d; AP 14).

Ersetzt `main:core/portfolio_generator.py` und die Portfoliologik im Dashboard-Callback
(`main:core/dashboard_adapter.py:700-1026`). Ergebnisse werden nicht gespeichert (F-10.08).

Regeln:
- Renditebasis (Q20b, U1): Reglerzeitraum, erste Zeile verworfen wie `main`; gemeinsames Fenster ab
  dem spätesten ersten gültigen Renditetag der Bestandteile; im Fenster NaN → 0 (Börsenfeiertag
  eines Assets). Die Benchmark bleibt auf ihren eigenen Handelstagen im selben Fenster (Q18a).
- Optimierer (Q20d): SLSQP long-only, Summe 1, Start Gleichgewichtung; Kovarianz und mittlere
  Renditen einmal je Optimierung; `success = false` oder nicht-endliche Gewichte → kein Ergebnis
  (protokolliert); Gewichte ungerundet, Rundung nur in der Anzeige.
- Kennzahlen nur über `core.metrics` (Q2c); Sharpe mit `risk_free_rate`.
- Zukunftsrenditen (Q20c): Schritt 1 = ln(F₁ / Ist-Kurs am `as_of_date`), danach ln(Fₖ / Fₖ₋₁);
  nur `target_date` nach dem Fensterende; Assets ohne Prognose tragen 0 bei (keine Umverteilung).
- Custom Weights (Q20d, F-11.05): Umverteilung wie `main`; gültig nur bei Summe innerhalb 0,001,
  keine automatische Normierung. Nachtrag (N2, N3): Gewichte auf höchstens 3 Nachkommastellen
  gerundet, Summe 1 bleibt dabei erhalten; beim Wiederhinzufügen eines Bestandteils wird der zuletzt
  gültige Stand dieser Zusammensetzung vollständig wiederhergestellt.
- Nachtrag N7: Die optimierten Gewichte werden vor jeder Verwendung (Rendite, Kennzahlen,
  Long-Positionen, Zukunft) wie die Custom Weights auf 0,1 % gerundet (`rounded_portfolio_weights`).
  Gleiche angezeigte Gewichte ergeben damit für alle Portfoliotypen die gleichen Kennzahlen. Die
  Optimierer selbst liefern weiter ungerundete Gewichte.
"""

import logging
import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from core.metrics import (TRADING_DAYS, annualized_return, annualized_vola, correlation,
                          portfolio_volatility, sharpe_ratio, total_return)

log = logging.getLogger(__name__)

WEIGHT_TOLERANCE = 0.001  # Summe der Custom Weights (F-11.05)
WEIGHT_DECIMALS = 3  # Nachkommastellen der Custom Weights (N2)
_EPS = 1e-12

# Spalten der Ergebnisse; die Anzeigenamen setzt der Dashboard-Adapter (constant.json).
PERFORMANCE_COLUMNS = ("total_return", "annualized_return", "annualized_vola", "sharpe_ratio",
                       "benchmark_correlation")
POSITION_COLUMNS = ("optimal_weight", "actual_weight", "long_position", "amount")


# --- Renditebasis (F-10.01, Q20b) ------------------------------------------------------------

@dataclass
class PortfolioWindow:
    """Gemeinsames Fenster der Bestandteile.

    - `returns`: Renditen der Bestandteile im Fenster, NaN → 0.
    - `benchmark`: Renditen der Benchmark auf ihren Handelstagen im Fenster (ohne NaN) oder None.
    - `shortened`: das Fenster beginnt später als der (um die erste Zeile gekürzte) Reglerzeitraum;
      `limiting` ist dann das Asset mit dem spätesten ersten Renditetag.
    """
    returns: pd.DataFrame
    benchmark: pd.Series | None
    start: pd.Timestamp
    end: pd.Timestamp
    shortened: bool = False
    limiting: str | None = None


def common_window(returns: pd.DataFrame, benchmark: pd.Series | None = None) -> PortfolioWindow | None:
    """Fenster nach Q20b aus den auf den Regler zugeschnittenen Renditen.

    `returns`: Spalten = Bestandteile, Index = Vereinigung ihrer Handelstage im Reglerzeitraum.
    `benchmark`: Renditen der Benchmark im selben Reglerzeitraum (eigene Handelstage).
    None, wenn es keinen gemeinsamen Tag gibt (Bestandteil ohne gültige Rendite oder leerer Zeitraum).
    """
    if returns.columns.empty or len(returns.index) < 2:
        return None
    period = returns.sort_index()
    first_day = period.index[0]
    period = period.iloc[1:]  # U1: erste Zeile verwerfen wie `main` (`_return_cleaning`)

    first_valid = period.apply(lambda s: s.first_valid_index())
    if first_valid.isna().any():
        return None
    limiting = first_valid.idxmax()
    start = max(first_valid[limiting], period.index[0])
    end = period.index[-1]

    frame = period.loc[start:].fillna(0.0)
    shortened = start > period.index[0]
    bench = None
    if benchmark is not None:
        bench = benchmark.sort_index()
        bench = bench[(bench.index > first_day) & (bench.index >= start) & (bench.index <= end)].dropna()
    return PortfolioWindow(returns=frame, benchmark=bench, start=start, end=end,
                           shortened=bool(shortened), limiting=limiting if shortened else None)


# --- Portfoliorendite (F-10.02) --------------------------------------------------------------

def portfolio_returns(returns: pd.DataFrame, weights: pd.Series) -> pd.Series:
    """Tägliche Portfoliorendite Σ w · r als Matrixprodukt; NaN und fehlende Gewichte zählen 0."""
    w = pd.Series(weights, dtype=float).reindex(returns.columns).fillna(0.0)
    return returns.fillna(0.0) @ w


# --- Optimierer (F-10.03, F-10.04, Q20d) -----------------------------------------------------

@dataclass
class OptimizationResult:
    weights: pd.Series | None
    success: bool
    message: str = ""


def _optimize(objective, returns: pd.DataFrame, kind: str) -> OptimizationResult:
    n = len(returns.columns)
    if n == 0:
        return OptimizationResult(None, False, "no constituents")
    start = np.full(n, 1.0 / n)
    opt = minimize(objective, start, method="SLSQP", bounds=tuple((0.0, 1.0) for _ in range(n)),
                   constraints=({"type": "eq", "fun": lambda x: np.sum(x) - 1.0},))
    weights = np.asarray(opt.x, dtype=float)
    if not opt.success or not np.all(np.isfinite(weights)):
        message = str(getattr(opt, "message", "")) or "optimization failed"
        log.warning(f"Portfolio optimization {kind} failed: {message}")
        return OptimizationResult(None, False, message)
    return OptimizationResult(pd.Series(weights, index=returns.columns), True, str(opt.message))


def min_variance_weights(returns: pd.DataFrame) -> OptimizationResult:
    """Min-Varianz: minimiert die ann. Portfoliovolatilität (Kovarianz einmal berechnet)."""
    cov = returns.cov().to_numpy()
    return _optimize(lambda w: portfolio_volatility(w, cov), returns, "min_var")


def max_sharpe_weights(returns: pd.DataFrame, risk_free_rate: float = 0.0) -> OptimizationResult:
    """Max-Sharpe: maximiert `(mean(R·w) · 252 − rf) / vola(R·w)` wie `sharpe_ratio` (A-19)."""
    mean = returns.mean().to_numpy()
    cov = returns.cov().to_numpy()

    def negative_sharpe(w):
        vola = portfolio_volatility(w, cov)
        if vola <= _EPS:
            return np.nan  # Sharpe nicht definiert (I1) → Optimierung schlägt fehl
        return -((float(mean @ w) * TRADING_DAYS - risk_free_rate) / vola)

    return _optimize(negative_sharpe, returns, "max_sharpe")


# --- Kennzahlen (F-10.06) --------------------------------------------------------------------

def performance(portfolio_rets: pd.DataFrame, benchmark: pd.Series | None = None,
                benchmark_key: str = "benchmark", risk_free_rate: float = 0.0) -> pd.DataFrame:
    """Kennzahlen je Portfoliotyp (Spalten von `portfolio_rets`) plus Benchmark-Zeile.

    Korrelation zur Benchmark paarweise über die gemeinsamen Tage (F-06.07); ohne Benchmark NaN.
    """
    frame = portfolio_rets.copy()
    if benchmark is not None:
        frame = pd.concat([frame, benchmark.rename(benchmark_key)], axis=1)
    if frame.columns.empty:
        return pd.DataFrame(columns=list(PERFORMANCE_COLUMNS), dtype=float)
    # Kennzahlen je Spalte auf ihren eigenen Tagen (NaN der Ausrichtung werden übergangen).
    table = pd.DataFrame({
        "total_return": total_return(frame),
        "annualized_return": annualized_return(frame),
        "annualized_vola": annualized_vola(frame),
        "sharpe_ratio": sharpe_ratio(frame, risk_free_rate),
    })
    table["benchmark_correlation"] = (correlation(frame)[benchmark_key] if benchmark is not None
                                      else np.nan)
    return table[list(PERFORMANCE_COLUMNS)]


# --- Long-Positionen (F-11.02, A-08) ---------------------------------------------------------

def long_positions(weights: pd.Series, prices: pd.Series, investment: float) -> pd.DataFrame:
    """Stückzahl `floor(investment · w / Kurs)`, tatsächliches Gewicht und Betrag wie `main`.

    Asset ohne gültigen Kurs: keine Position; tatsächliches Gewicht, Stückzahl und Betrag NaN.
    """
    rows = {}
    for ticker, weight in pd.Series(weights, dtype=float).items():
        price = prices.get(ticker, np.nan)
        if price is None or not np.isfinite(price) or price <= 0:
            rows[ticker] = (weight, np.nan, np.nan, np.nan)
            continue
        units = math.floor(investment * weight / price)
        amount = units * price
        rows[ticker] = (weight, amount / investment, float(units), amount)
    return pd.DataFrame.from_dict(rows, orient="index", columns=list(POSITION_COLUMNS))


# --- Zukunftsrenditen (F-10.07, Q20c) --------------------------------------------------------

def future_returns(forecasts: pd.DataFrame, window_end) -> pd.DataFrame:
    """Log-Renditen der Prognosen je Asset (Spalten Ticker, Index `target_date`).

    `forecasts`: je Asset die neueste `future`-Prognose mit Spalten `ticker`, `horizon_step`,
    `target_date`, `predicted_value`, `as_of_price` (Ist-Kurs am `as_of_date` nach `quote_id`).
    Nur Schritte mit `target_date` nach `window_end`. Asset ohne gültigen Ist-Kurs: Schritt 1 fehlt.
    """
    if forecasts is None or forecasts.empty:
        return pd.DataFrame(index=pd.DatetimeIndex([], name="target_date"))
    parts = {}
    for ticker, rows in forecasts.sort_values("horizon_step").groupby("ticker", sort=False):
        values = rows["predicted_value"].to_numpy(dtype=float)
        previous = np.concatenate([[rows["as_of_price"].iloc[0]], values[:-1]]).astype(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            rets = np.log(values / previous)
        rets[~np.isfinite(rets)] = np.nan
        parts[ticker] = pd.Series(rets, index=pd.DatetimeIndex(pd.to_datetime(rows["target_date"])))
    frame = pd.concat(parts, axis=1).sort_index()
    frame.index.name = "target_date"
    return frame.loc[frame.index > pd.Timestamp(window_end)]


def forecast_weight_share(weights: pd.Series, future: pd.DataFrame) -> float:
    """Anteil des Gewichts auf Assets mit Prognose im Zukunftszeitraum (Ausweis nach Q20c)."""
    covered = [t for t in future.columns if future[t].notna().any()]
    return float(pd.Series(weights, dtype=float).reindex(covered).fillna(0.0).sum())


# --- Custom Weights (F-11.05, Q20d) ----------------------------------------------------------

def update_custom_weights(stored: dict | None, inputs: dict | None, constituents) -> dict:
    """Neuer Stand der Custom Weights wie `main:update_custom_weights_store`.

    - `stored`: bisheriger Stand (Ticker → Gewicht); `inputs`: aktuelle Eingaben je Ticker.
    - Ohne entfernte Bestandteile: Eingaben übernehmen, neue Bestandteile mit 0.
    - Mit entfernten Bestandteilen: deren bisheriges Gewicht zu gleichen Teilen auf die übrigen
      verteilen, negative Werte auf 0, dann normieren (Summe 0 → Gleichgewichtung).
    """
    previous = dict(stored or {})
    constituents = list(dict.fromkeys(constituents or []))
    if not constituents:
        return {}
    working = dict(previous)
    for ticker, value in (inputs or {}).items():
        try:
            working[ticker] = float(value) if value is not None else 0.0
        except (TypeError, ValueError):
            working[ticker] = 0.0

    removed = set(previous) - set(constituents)
    current = {t: float(working.get(t, 0.0)) for t in constituents}
    if not removed:
        return current

    removed_weight = sum(float(previous.get(t, 0.0)) for t in removed)
    remaining_previous = sum(float(previous.get(t, 0.0)) for t in constituents)
    if abs(remaining_previous) < _EPS and abs(removed_weight) < _EPS:
        return {t: 0.0 for t in constituents}
    share = removed_weight / len(constituents)
    adjusted = {t: max(current[t] + share, 0.0) for t in constituents}
    total = sum(adjusted.values())
    if total <= _EPS:
        return {t: 1.0 / len(constituents) for t in constituents}
    return {t: adjusted[t] / total for t in constituents}


@dataclass
class CustomWeightCheck:
    """Prüfung der Custom Weights: `state` ist `valid`, `empty` oder `invalid`."""
    state: str
    total: float
    deviation: float
    weights: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))

    @property
    def valid(self) -> bool:
        return self.state == "valid"


def check_custom_weights(stored: dict | None, constituents) -> CustomWeightCheck:
    """Summe der Custom Weights der Bestandteile gegen 1 mit Toleranz 0,001 (keine Normierung)."""
    constituents = list(dict.fromkeys(constituents or []))
    weights = pd.Series({t: float((stored or {}).get(t, 0.0) or 0.0) for t in constituents}, dtype=float)
    total = float(weights.sum())
    deviation = 1.0 - total
    if abs(deviation) <= WEIGHT_TOLERANCE:
        state = "valid"
    elif total < 1e-9:
        state = "empty"
    else:
        state = "invalid"
    return CustomWeightCheck(state, total, deviation, weights)


def round_weights(weights: dict, decimals: int = WEIGHT_DECIMALS) -> dict:
    """Gewichte auf `decimals` Stellen runden (N2). Ist die Summe vor dem Runden 1 (z. B. nach der
    Umverteilung), geht die Rundungsdifferenz auf das größte Gewicht, damit die Summe genau 1 bleibt
    (6 × 1/6 → 0,167 · 5 + 0,165 statt 6 × 0,167 = 1,002)."""
    rounded = {t: round(float(w), decimals) for t, w in weights.items()}
    if rounded and abs(sum(float(w) for w in weights.values()) - 1.0) < 1e-9:
        delta = round(1.0 - sum(rounded.values()), decimals)
        if delta:
            largest = max(rounded, key=rounded.get)
            rounded[largest] = round(rounded[largest] + delta, decimals)
    return rounded


def composition_key(constituents) -> str:
    """Schlüssel einer Zusammensetzung unabhängig von der Reihenfolge (N3)."""
    return "|".join(sorted(dict.fromkeys(constituents or [])))


def next_custom_weights(stored: dict | None, history: dict | None, inputs: dict | None,
                        constituents) -> tuple[dict, dict]:
    """Neuer Stand der Custom Weights und der gespeicherten Stände je Zusammensetzung (N2, N3).

    - Kommt ein Bestandteil hinzu und gibt es für die neue Zusammensetzung einen gespeicherten
      gültigen Stand, wird dieser vollständig wiederhergestellt (Entscheidung N3 (b)).
    - Sonst wie `main` (`update_custom_weights`): Entfernen verteilt das Gewicht gleichmäßig,
      neue Bestandteile starten mit 0; anschließend Rundung nach `round_weights`.
    - Jeder gültige Stand (Summe innerhalb 0,001) wird für seine Zusammensetzung gespeichert.
    """
    constituents = list(dict.fromkeys(constituents or []))
    history = dict(history or {})
    key = composition_key(constituents)
    added = set(constituents) - set(stored or {})
    if constituents and added and key in history:
        weights = {t: float(history[key].get(t, 0.0)) for t in constituents}
    else:
        weights = round_weights(update_custom_weights(stored, inputs, constituents))
    if constituents and check_custom_weights(weights, constituents).valid:
        history[key] = dict(weights)
    return weights, history


def rounded_portfolio_weights(weights: pd.Series, decimals: int = WEIGHT_DECIMALS) -> pd.Series:
    """Optimierte Gewichte auf die Genauigkeit der Custom Weights runden (N7): negative Reste von
    SLSQP auf 0, auf Summe 1 normiert, dann `round_weights` (Summe bleibt genau 1)."""
    clipped = pd.Series(weights, dtype=float).clip(lower=0.0)
    normalized = clipped / clipped.sum()
    return pd.Series(round_weights(normalized.to_dict(), decimals), dtype=float).reindex(clipped.index)
