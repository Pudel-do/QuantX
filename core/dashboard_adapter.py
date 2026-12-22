"""Dashboard-Adapter (F-13.02, F-01.07, F-12.02, F-12.16; Q9, Q16, Q17f–Q17i; AP 12).

Einzige Datenquelle des Dashboards; liest nur (Views und `assets`) und liefert DataFrames, keine
Figuren (E-04).
- Cache im Prozess (`DataCache`): Einträge je Asset bzw. je Datenart; Schlüssel ist die `run_id`
  des letzten erfolgreichen Laufs beider Pipelines. Eine neue `run_id` leert den Cache einmalig;
  laufende oder fehlgeschlagene Läufe ändern nichts (Q9). Die Auswahl wird erst nach dem Cache
  angewendet (Q17i).
- Anzeigename an genau einer Stelle (`display_name`, Q16): Feld nach `display_name_field`,
  Ersatzregel anderes Namensfeld, dann Ticker; Leerzeichen zusammengefasst. Daten sind über den
  Ticker geschlüsselt, der Name ist nur Beschriftung.
- Auswahl (Q17f, Q17g): gespeicherte Ticker werden mit den vorhandenen Assets abgeglichen; die
  Benchmark ist nicht auswählbar; ohne gespeicherte Auswahl alle Assets außer der Benchmark.

Market-Sektion (F-12.04–F-12.06, AP 13): Kennzahlen, Kumulierung und Korrelation über
`core.metrics` (Q2c), spaltenweise in einem Aufruf (T6); nur Assets ohne Benchmark (T3).

Portfolio-Sektion (F-10.01–F-10.08, F-11.01–F-11.05, F-12.08; AP 14): Rechnung in
`core.portfolio`; der Adapter liest Renditen, letzte Kurse (`v_latest_price`) und Prognosen
(`v_latest_future_forecast`), ruft das Portfolio-Modul auf und liefert Reihen, Tabellenzeilen und
Hinweise (U5). Daten nach Ticker, Beschriftung erst in der Ausgabe.

Technical-Sektion (F-12.10–F-12.14; AP 15, V1–V6): Kurs nach `quote_id` mit `sma_opt_*` aus
`price_features`, Fenster und Outperformance aus `ma_strategy`; Position und kumulierte Renditen
über `core.strategy.backtest` auf der gesamten Historie, nur zugeschnitten (Q20i); Fundamentaldaten
in EUR (`fundamentals`, FY); neueste Stock-Infos über `v_latest_stock_info`.

Backtesting-Sektion (F-12.09, F-08.04, F-08.05; AP 15, V7–V10): alle Bewertungsversionen über
`v_model_evaluations`/`v_holdout_evaluation` (Vorbelegung: Version des aktiven Modells);
Prognoseläufe (`future`, jeweils vom damals aktiven Modell) mit Ist-Kurs über `v_forecast_backtest`,
Ist-Spalte nach der Zielspalte der Konfiguration (V10); Kennzahlen bei Bedarf über
`core.metrics.forecast_errors`, nicht gespeichert (Q7c).
"""

import json
import logging
import re
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from core.metrics import (annualized_return, annualized_vola, correlation, cumulate_returns,
                          forecast_errors, total_return)
from core.portfolio import (check_custom_weights, common_window, forecast_weight_share, future_returns,
                            long_positions, max_sharpe_weights, min_variance_weights, performance,
                            portfolio_returns, rounded_portfolio_weights)
from core.strategy import backtest
from db.repositories.pipeline_runs import PipelineRunRepository
from misc.schema_utils import read_sql

log = logging.getLogger(__name__)

NAME_FIELDS = ("short_name", "long_name")
_UNSET = object()


# --- reine Hilfsfunktionen -------------------------------------------------------------------

def display_name(short_name, long_name, ticker: str, field: str = "short_name") -> str:
    """Anzeigename nach `display_name_field` mit Ersatzregel (Q16)."""
    names = {"short_name": short_name, "long_name": long_name}
    other = NAME_FIELDS[1] if field == NAME_FIELDS[0] else NAME_FIELDS[0]
    for candidate in (names[field], names[other]):
        if isinstance(candidate, str) and candidate.strip():
            return re.sub(r"\s+", " ", candidate).strip()
    return ticker


def unique_labels(names: dict[str, str]) -> dict[str, str]:
    """Ticker → Beschriftung; gleiche Namen mehrerer Assets erhalten den Ticker als Zusatz, damit
    Spalten und Legenden nicht zusammenfallen (Befund zu Q16)."""
    counts = pd.Series(list(names.values())).value_counts()
    return {t: (f"{n} ({t})" if counts[n] > 1 else n) for t, n in names.items()}


def reconcile_selection(stored, available: list[str]) -> list[str]:
    """Gespeicherte Auswahl gegen die auswählbaren Ticker (Q17g): ohne gespeicherte Auswahl alle;
    unbekannte Ticker entfallen; neue Assets werden nicht automatisch ergänzt."""
    if not isinstance(stored, list):
        return list(available)
    allowed = set(available)
    return list(dict.fromkeys(t for t in stored if t in allowed))


def local_datetime(finished_at) -> str | None:
    """`finished_at` (UTC-Text 'YYYY-MM-DD HH:MM:SS') → Ortszeit 'TT.MM.JJJJ hh:mm' (O1, Nachtrag N1)."""
    if not finished_at:
        return None
    utc = datetime.strptime(str(finished_at)[:19], "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
    return utc.astimezone().strftime("%d.%m.%Y %H:%M")


class DataCache:
    """Cache im Prozess, gültig für einen Datenstand (`data_version()`, z. B. die `run_id`)."""

    def __init__(self, data_version):
        self._data_version = data_version
        self._lock = threading.RLock()  # parallele Callbacks (O4)
        self._version = _UNSET
        self._entries: dict = {}

    def get(self, key, loader):
        version = self._data_version()
        with self._lock:
            if version != self._version:
                if self._version is not _UNSET:
                    log.info(f"Dashboard cache: new data version {version}, cache cleared")
                self._entries.clear()
                self._version = version
            if key not in self._entries:
                self._entries[key] = loader()
            return self._entries[key]


def records(table: pd.DataFrame) -> list[dict]:
    """Tabellenzeilen für Dash; fehlende Werte → None (Anzeige „–“, T4)."""
    return table.astype(object).where(table.notna(), None).to_dict("records")


@dataclass
class PortfolioView:
    """Ergebnis der Portfolio-Sektion (F-12.08), Spalten und Zeilen bereits beschriftet.

    - `history`/`future`: kumulierte Renditen je Portfoliotyp (Start 1000); `future` beginnt am
      letzten historischen Tag, damit die gestrichelte Linie anschließt (nur Darstellung).
    - `benchmark`: kumulierte Benchmark-Renditen (Name = Beschriftung) oder None.
    - `weight_columns`: angezeigte Typen der Gewichtstabelle (in der Reihenfolge von `port_keys`).
    - `notes`: Hinweise unter der Grafik (U5).
    """
    history: pd.DataFrame = field(default_factory=pd.DataFrame)
    future: pd.DataFrame = field(default_factory=pd.DataFrame)
    benchmark: pd.Series | None = None
    performance_rows: list = field(default_factory=list)
    weight_rows: list = field(default_factory=list)
    weight_columns: list = field(default_factory=list)
    position_rows: list = field(default_factory=list)
    notes: list = field(default_factory=list)


@dataclass
class TechnicalView:
    """Technical-Sektion für ein Asset (F-12.10–F-12.12).

    - `quotes`: Spalten `quote` (nach `quote_id`, EUR), `sma1`, `sma2` (`sma_opt_*`) im Reglerzeitraum.
    - `windows`: optimierte Fenster (SMA1, SMA2) oder None ohne MA-Ergebnis.
    - `total_return`/`annualized_return`: im Reglerzeitraum aus `daily_returns` (V2); Anzeige in
      der Kennzahlenleiste über der Kursgrafik (Nachtrag W1).
    - `strategy`: `position`, `cum_returns`, `cum_strategy` über die gesamte Historie berechnet,
      auf den Reglerzeitraum zugeschnitten (Q20i), auf denselben Tagen wie `quotes` (Nachtrag W2).
      `cum_returns` ab dem Strategiestart wie `main` (Start 1 am Tag vor der ersten
      Strategierendite), davor der Kurs relativ zu diesem Tag (Nachtrag W3); `position` und
      `cum_strategy` erst ab dem Strategiestart.
    - `strategy_start`: Tag der ersten Strategierendite (Hinweis, wenn er im Reglerzeitraum liegt).
    - `outperformance`, `strategy_return`, `market_return`, `sample`: aus `ma_strategy` für den
      Optimierungszeitraum (Kennzahlenleiste mit Optimierungszeitraum, Q20i, Nachtrag W1).
    - `returns`: Tagesrenditen im Reglerzeitraum (Histogramm, Nachtrag W4; ändert V4).
    """
    quotes: pd.DataFrame = field(default_factory=pd.DataFrame)
    windows: tuple | None = None
    total_return: float | None = None
    annualized_return: float | None = None
    strategy: pd.DataFrame = field(default_factory=pd.DataFrame)
    strategy_start: pd.Timestamp | None = None
    outperformance: float | None = None
    strategy_return: float | None = None
    market_return: float | None = None
    sample: tuple | None = None
    returns: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    notes: list = field(default_factory=list)


def _optional_float(value) -> float | None:
    return None if value is None or pd.isna(value) else float(value)


def strategy_frame(quotes: pd.Series, sma1: int, sma2: int) -> tuple[pd.DataFrame, pd.Timestamp | None]:
    """MA-Strategie auf allen Kurstagen (Nachtrag W2, W3).

    Ab dem Strategiestart Werte aus `core.strategy.backtest` mit Kumulierung ab 1 wie `main`
    (`cum_returns(t)` = Kurs(t) / Kurs(d0), d0 = Tag vor der ersten Strategierendite); davor
    `cum_returns` = Kurs / Kurs(d0) (stetige Fortsetzung, am Tag d0 genau 1), `position` und
    `cum_strategy` NaN. Liefert auch den Strategiestart (erste Strategierendite) oder None.
    """
    quotes = quotes.dropna()
    data = backtest(quotes, sma1, sma2)
    frame = pd.DataFrame(index=quotes.index, columns=["position", "cum_returns", "cum_strategy"], dtype=float)
    if data.empty:
        return frame, None
    start = data.index[0]
    base = quotes.iloc[quotes.index.get_loc(start) - 1]
    frame["cum_returns"] = quotes / base
    frame.loc[data.index, "position"] = data["position"].astype(float)
    frame.loc[data.index, "cum_returns"] = cumulate_returns(data["returns"], start=1)
    frame.loc[data.index, "cum_strategy"] = cumulate_returns(data["strategy"], start=1)
    return frame, start


@dataclass
class HoldoutView:
    """Holdout-Grafik und Modelltabelle (F-08.04, V8): Ist je Zielspalte, Prognose je Version."""
    actual: pd.DataFrame = field(default_factory=pd.DataFrame)
    predicted: pd.DataFrame = field(default_factory=pd.DataFrame)
    rows: list = field(default_factory=list)
    tooltips: list = field(default_factory=list)


@dataclass
class ForecastBacktestView:
    """Out-of-Sample-Backtest (F-12.09, F-08.05, V9): Ist-Kurs ab dem frühesten gewählten
    `as_of_date`, Prognoselinie je Lauf, Kennzahlen je Lauf."""
    actual: pd.DataFrame = field(default_factory=pd.DataFrame)
    forecasts: pd.DataFrame = field(default_factory=pd.DataFrame)
    rows: list = field(default_factory=list)
    notes: list = field(default_factory=list)


TARGET_COLUMNS = {"adj_close": "actual_adj_close", "close": "actual_close"}
PORTFOLIO_MARK = "◆ Portfolio"  # Prognoselauf der Portfolio-Sektion (v_latest_future_forecast)


def _text(value) -> str | None:
    return None if value is None or (isinstance(value, float) and np.isnan(value)) else str(value)


# --- Adapter ---------------------------------------------------------------------------------

class DashboardAdapter:

    def __init__(self, settings, runs: PipelineRunRepository | None = None):
        self.constants = settings.constants
        self.const_cols = settings.constants["dashboard"]
        self.name_field = settings.dashboard.display_name_field
        self.port_keys = settings.constants["port_keys"]
        self.investment = settings.portfolio.investment
        self.risk_free_rate = settings.portfolio.risk_free_rate
        self.quote_id = settings.data.quote_id
        self.fundamental_measures = list(settings.constants["fundamentals"]["measures"])
        self.stock_info_measures = list(settings.data.stock_infos)
        self.prediction_days = settings.forecast.prediction_days
        self.runs = runs or PipelineRunRepository()
        self.cache = DataCache(self.runs.latest_success)

    # Assets und Auswahl
    def assets(self) -> pd.DataFrame:
        """Alle Assets (Index Ticker) mit Beschriftung, `benchmark_flag`, `forecast_flag`."""
        return self.cache.get(("assets",), self._load_assets)

    def _load_assets(self) -> pd.DataFrame:
        df = read_sql("SELECT asset_id, ticker, short_name, long_name, benchmark_flag, forecast_flag "
                      "FROM assets ORDER BY ticker", None)
        names = {r.ticker: display_name(r.short_name, r.long_name, r.ticker, self.name_field)
                 for r in df.itertuples()}
        labels = unique_labels(names)
        df["label"] = df["ticker"].map(labels)
        df["benchmark_flag"] = df["benchmark_flag"].astype(bool)
        df["forecast_flag"] = df["forecast_flag"].astype(bool)
        return df.set_index("ticker")[["asset_id", "label", "benchmark_flag", "forecast_flag"]]

    def selectable_assets(self) -> list[dict]:
        """Optionen der globalen Auswahl: alle Assets außer der Benchmark, nach Beschriftung."""
        assets = self.assets()
        assets = assets[~assets["benchmark_flag"]].sort_values("label", key=lambda s: s.str.lower())
        return [{"label": label, "value": ticker} for ticker, label in assets["label"].items()]

    def reconcile(self, stored) -> list[str]:
        return reconcile_selection(stored, [o["value"] for o in self.selectable_assets()])

    def labels(self, tickers) -> dict[str, str]:
        known = self.assets()["label"]
        return {t: known.get(t, t) for t in tickers}

    # Datenstand und Zeitraum
    def data_status(self) -> dict[str, str | None]:
        """Datum und Uhrzeit des letzten erfolgreichen Laufs je Pipeline in Ortszeit (F-12.16, O1, N1)."""
        return self.cache.get(("data_status",), lambda: {
            p: local_datetime(self.runs.latest_success_finished_at(p)) for p in ("data", "forecast")})

    def date_range(self) -> tuple[str, str] | None:
        """Frühestes und spätestes Datum der Renditen über alle Assets (Wertebereich der Regler)."""
        def load():
            df = read_sql("SELECT MIN(date) AS first, MAX(date) AS last FROM v_returns", None)
            first, last = df.loc[0, "first"], df.loc[0, "last"]
            return None if first is None or pd.isna(first) else (str(first), str(last))
        return self.cache.get(("date_range",), load)

    # Renditen
    def _asset_returns(self, ticker: str) -> pd.Series:
        def load():
            df = read_sql("SELECT date, daily_returns FROM v_returns WHERE ticker = :t ORDER BY date",
                          {"t": ticker})
            return pd.Series(df["daily_returns"].to_numpy(dtype=float),
                             index=pd.DatetimeIndex(pd.to_datetime(df["date"]), name="date"), name=ticker)
        return self.cache.get(("returns", ticker), load)

    def returns(self, tickers, start=None, end=None) -> pd.DataFrame:
        """Tägliche Log-Renditen (Spalten = Ticker in Auswahlreihenfolge), auf [start, end] zugeschnitten."""
        tickers = list(dict.fromkeys(tickers or []))
        if not tickers:
            return pd.DataFrame(index=pd.DatetimeIndex([], name="date"))
        frame = pd.concat([self._asset_returns(t) for t in tickers], axis=1).sort_index()
        frame.index.name = "date"
        return frame.loc[slice(pd.Timestamp(start) if start else None, pd.Timestamp(end) if end else None)]

    # Market-Sektion (F-12.04–F-12.06, AP 13)
    def market_tickers(self, tickers) -> list[str]:
        """Auswahl ohne Benchmark (T3); die Benchmark erscheint wie in `main` nicht in Market."""
        benchmarks = set(self.assets().index[self.assets()["benchmark_flag"]])
        return [t for t in dict.fromkeys(tickers or []) if t not in benchmarks]

    def market_returns(self, tickers, start, end) -> pd.DataFrame:
        return self.returns(self.market_tickers(tickers), start, end)

    def cumulative_returns(self, tickers, start, end) -> pd.DataFrame:
        """Kumulierte Renditen ab 1000 über den Zeitraum (F-12.04, F-06.06); NaN bleiben, das
        Auffüllen für die Grafik übernimmt die Figur (T1)."""
        return cumulate_returns(self.market_returns(tickers, start, end))

    def performance_rows(self, tickers, start, end) -> list[dict]:
        """Zeilen der Performance-Tabelle (F-12.05): Gesamt- und ann. Rendite, ann. Vola (A-01),
        ungerundet als Anteile (Anzeige in Prozent, S6); fehlende Kennzahl → None (Anzeige „–“, T4)."""
        rets = self.market_returns(tickers, start, end)
        if rets.columns.empty:
            return []
        c = self.const_cols
        table = pd.DataFrame({c["ann_mean_ret"]: annualized_return(rets),
                              c["total_ret"]: total_return(rets),
                              c["ann_vola"]: annualized_vola(rets)})
        table.insert(0, c["asset"], table.index.map(self.labels(rets.columns)))
        return records(table)

    def correlation(self, tickers, start, end) -> pd.DataFrame:
        """Korrelationsmatrix der Auswahl (F-12.06, F-06.07), Schlüssel Ticker."""
        return correlation(self.market_returns(tickers, start, end))

    # Portfolio-Sektion (F-10.01–F-12.08, AP 14)
    def benchmark_ticker(self) -> str | None:
        flagged = self.assets().index[self.assets()["benchmark_flag"]]
        return flagged[0] if len(flagged) else None

    def latest_prices(self) -> pd.DataFrame:
        """Letzter Kurs je Asset (Index Ticker; `close` in EUR, `price_date`; F-11.03, Q18e)."""
        def load():
            df = read_sql("SELECT ticker, price_date, close FROM v_latest_price", None)
            return df.set_index("ticker")
        return self.cache.get(("latest_prices",), load)

    def latest_forecasts(self) -> pd.DataFrame:
        """Neueste `future`-Prognose je Asset mit Ist-Kurs am `as_of_date` nach `quote_id` (Q20c)."""
        price_col = "as_of_adj_close" if self.quote_id == "adj_close" else "as_of_close"

        def load():
            df = read_sql("SELECT a.ticker, f.as_of_date, f.horizon_step, f.target_date, f.predicted_value, "
                          f"f.{price_col} AS as_of_price FROM v_latest_future_forecast f "
                          "JOIN assets a ON a.asset_id = f.asset_id ORDER BY a.ticker, f.horizon_step", None)
            df["target_date"] = pd.to_datetime(df["target_date"])
            return df
        return self.cache.get(("latest_forecasts",), load)

    def portfolio_view(self, constituents, start, end, weight_kind: str, shown_types,
                       custom_weights, position_type: str, at_data_edge: bool) -> PortfolioView:
        """Portfolio-Sektion für Bestandteile und Reglerzeitraum (F-10.01–F-10.07, F-11.01–F-11.05).

        `weight_kind`: Anzeigename optimaler oder tatsächlicher Gewichte (F-11.04); `shown_types`:
        Typen der Checkliste; `position_type`: Typ der Long-Positionen; `at_data_edge`: Reglerende
        am Datenrand (Voraussetzung der Zukunftslinie, Q20c).
        """
        c, keys = self.const_cols, self.port_keys
        tickers = list(dict.fromkeys(constituents or []))
        view = PortfolioView()
        if not tickers:
            return view  # A-20: leere Ausgaben für alle Elemente
        labels = self.labels(tickers)

        bench_ticker = self.benchmark_ticker()
        bench_rets = self.returns([bench_ticker], start, end)[bench_ticker] if bench_ticker else None
        window = common_window(self.returns(tickers, start, end), bench_rets)
        if window is None:
            view.notes.append("Kein gemeinsamer Handelstag der Bestandteile im Zeitraum: keine Berechnung.")
            return view
        if window.shortened:
            view.notes.append(f"Gemeinsames Fenster ab {window.start:%Y-%m-%d}, bestimmt durch "
                              f"{labels[window.limiting]} (spätester erster Handelstag).")

        # Gewichte je Typ (Q20d): ausgeblendete Typen mit Hinweis; optimierte Gewichte auf 0,1 %
        # gerundet wie die Custom Weights (N7)
        optimal = {}
        for key, result in ((keys["min_var"], min_variance_weights(window.returns)),
                            (keys["max_sharpe"], max_sharpe_weights(window.returns, self.risk_free_rate))):
            if result.success:
                optimal[key] = rounded_portfolio_weights(result.weights)
            else:
                view.notes.append(f"{key}: Optimierung fehlgeschlagen ({result.message}), Typ ausgeblendet.")
        custom = check_custom_weights(custom_weights, tickers)
        if custom.valid:
            optimal[keys["custom"]] = custom.weights
        elif keys["custom"] in (shown_types or []) or position_type == keys["custom"]:
            view.notes.append(f"{keys['custom']}: Summe {custom.total * 100:.1f} % statt 100 % (Toleranz 0,1 %), "
                              "Typ ausgeblendet.")

        # Long-Positionen und tatsächliche Gewichte (F-11.02, U3)
        prices = self.latest_prices().reindex(tickers)
        positions = {k: long_positions(w, prices["close"], self.investment) for k, w in optimal.items()}
        missing = [labels[t] for t in tickers if pd.isna(prices.loc[t, "close"])]
        if missing:
            view.notes.append(f"Kein Kurs für {', '.join(missing)}: keine Long-Position.")
        actual = {k: p["actual_weight"] for k, p in positions.items()}
        weights = actual if weight_kind == c["act_weight"] else optimal
        shown = [k for k in keys.values() if k in (shown_types or []) and k in weights]

        if position_type in positions:
            table = positions[position_type].rename(columns={
                "optimal_weight": c["opt_weight"], "actual_weight": c["act_weight"],
                "long_position": c["long_pos"], "amount": c["amount"]})
            table[c["price"]] = prices["close"]
            table[c["price_date"]] = prices["price_date"]
            table.insert(0, c["asset"], table.index.map(labels))
            view.position_rows = records(table)

        weight_table = pd.DataFrame({k: weights[k] for k in shown}, index=tickers)
        weight_table.insert(0, c["asset"], weight_table.index.map(labels))
        view.weight_rows, view.weight_columns = records(weight_table), shown
        if not shown:
            return view

        # Historische Renditen, Kennzahlen, Kumulierung (F-10.02, F-10.06)
        hist = pd.DataFrame({k: portfolio_returns(window.returns, weights[k]) for k in shown})
        bench_label = (f"{c['benchmark']} ({self.labels([bench_ticker])[bench_ticker]})"
                       if bench_ticker else c["benchmark"])
        bench = window.benchmark if window.benchmark is not None and not window.benchmark.empty else None
        perf = performance(hist, bench, bench_label, self.risk_free_rate).rename(columns={
            "total_return": c["total_ret"], "annualized_return": c["ann_mean_ret"],
            "annualized_vola": c["ann_vola"], "sharpe_ratio": c["sharpe_ratio"],
            "benchmark_correlation": c["bench_corr"]})
        perf.insert(0, c["asset"], perf.index)
        view.performance_rows = records(perf)
        view.history = cumulate_returns(hist)
        view.benchmark = cumulate_returns(bench).rename(bench_label) if bench is not None else None

        view.future = self._portfolio_future(tickers, labels, window.end, weights, shown,
                                             view.history, at_data_edge, view.notes)
        return view

    def _portfolio_future(self, tickers, labels, window_end, weights, shown, history,
                          at_data_edge, notes) -> pd.DataFrame:
        """Kumulierte Zukunftsrenditen je Typ (F-10.07, Q20c) mit Hinweisen (U5)."""
        if not at_data_edge:
            notes.append("Keine Zukunftslinie: Das Reglerende liegt vor dem Datenrand.")
            return pd.DataFrame()
        forecasts = self.latest_forecasts()
        forecasts = forecasts[forecasts["ticker"].isin(tickers)]
        if forecasts.empty:
            notes.append("Keine Zukunftslinie: keine Prognose für die Bestandteile.")
            return pd.DataFrame()
        future = future_returns(forecasts, window_end)
        if future.empty:
            notes.append(f"Keine Zukunftslinie: keine Prognoseschritte nach {window_end:%Y-%m-%d}.")
            return pd.DataFrame()

        as_of = forecasts.groupby("ticker")["as_of_date"].first()
        older = [f"{labels[t]} ({d})" for t, d in as_of.items()
                 if t in future.columns and pd.Timestamp(d) < window_end]
        if older:
            notes.append(f"Ältere Prognosen (Stand as_of_date): {', '.join(older)}.")
        lines = {}
        shares = []
        for key in shown:
            last = history[key].iloc[-1]
            steps = portfolio_returns(future, weights[key])
            cumulated = last * np.exp(steps.cumsum())
            lines[key] = pd.concat([pd.Series([last], index=[history.index[-1]]), cumulated])
            shares.append(f"{key} {forecast_weight_share(weights[key], future):.0%}")
        notes.append(f"Zukunftslinie, prognostizierter Gewichtsanteil: {', '.join(shares)}.")
        return pd.DataFrame(lines)

    # Technical-Sektion (F-12.10–F-12.14, AP 15)
    def _asset_id(self, ticker: str) -> int:
        return int(self.assets().loc[ticker, "asset_id"])

    @staticmethod
    def _period(start, end) -> slice:
        return slice(pd.Timestamp(start) if start else None, pd.Timestamp(end) if end else None)

    def _prices(self, ticker: str) -> pd.DataFrame:
        """Kurse (`close`, `adj_close`, EUR) und `sma_opt_*` eines Assets, Index Datum (je Asset gecacht)."""
        def load():
            df = read_sql("SELECT date, close, adj_close, sma_opt_short, sma_opt_long FROM price_features "
                          "WHERE asset_id = :a ORDER BY date", {"a": self._asset_id(ticker)})
            index = pd.DatetimeIndex(pd.to_datetime(df.pop("date")), name="date")
            return df.astype(float).set_index(index)
        return self.cache.get(("prices", ticker), load)

    def ma_strategy(self) -> pd.DataFrame:
        """Optimierungsergebnis je Asset (Index Ticker); Assets ohne Ergebnis fehlen (A-07)."""
        def load():
            df = read_sql("SELECT a.ticker, m.sma_short_window, m.sma_long_window, m.outperformance, "
                          "m.strategy_return, m.market_return, m.sample_start, m.sample_end FROM ma_strategy m "
                          "JOIN assets a ON a.asset_id = m.asset_id", None)
            return df.set_index("ticker")
        return self.cache.get(("ma_strategy",), load)

    def technical_view(self, ticker, start, end) -> TechnicalView:
        """Kurs mit optimierten SMAs, MA-Strategie und Renditeverteilung eines Assets (V2–V4,
        Nachtrag W1–W4)."""
        view = TechnicalView()
        if not ticker or ticker not in self.assets().index:
            return view
        label = self.labels([ticker])[ticker]
        period = self._period(start, end)
        prices = self._prices(ticker)
        quotes = prices[self.quote_id].dropna()
        view.quotes = pd.DataFrame({"quote": quotes,
                                    "sma1": prices["sma_opt_short"].reindex(quotes.index),
                                    "sma2": prices["sma_opt_long"].reindex(quotes.index)}).loc[period]
        view.returns = self._asset_returns(ticker).dropna().loc[period]
        if not view.returns.empty:
            view.total_return = float(total_return(view.returns))
            view.annualized_return = float(annualized_return(view.returns))

        strategies = self.ma_strategy()
        if ticker not in strategies.index:
            view.notes.append(f"Keine MA-Optimierung für {label} (z. B. zu kurze Historie): nur Kurs.")
            return view
        row = strategies.loc[ticker]
        sma1, sma2 = int(row["sma_short_window"]), int(row["sma_long_window"])
        view.windows = (sma1, sma2)
        view.sample = (str(row["sample_start"])[:10], str(row["sample_end"])[:10])
        view.outperformance = _optional_float(row["outperformance"])
        view.strategy_return = _optional_float(row["strategy_return"])
        view.market_return = _optional_float(row["market_return"])
        frame, view.strategy_start = strategy_frame(quotes, sma1, sma2)
        view.strategy = frame.loc[period]
        if (view.strategy_start is not None and not view.quotes.empty
                and view.strategy_start > view.quotes.index[0]):
            view.notes.append(
                f"Strategie ab {view.strategy_start:%d.%m.%Y} verfügbar (SMA {sma2} erst ab dann definiert); "
                "davor zeigt „Market Returns“ den Kurs relativ zum Strategiestart.")
        return view

    def _fundamentals(self, ticker: str) -> pd.DataFrame:
        def load():
            return read_sql("SELECT report_date, measure, value FROM fundamentals "
                            "WHERE asset_id = :a AND period = 'FY' ORDER BY report_date",
                            {"a": self._asset_id(ticker)})
        return self.cache.get(("fundamentals", ticker), load)

    def fundamentals_view(self, ticker, measures) -> tuple[pd.DataFrame, list[str]]:
        """Jahreswerte in EUR je Berichtsdatum (Zeilen) und Kennzahl (Spalten) (F-12.13, V5)."""
        if not ticker or ticker not in self.assets().index:
            return pd.DataFrame(), []
        label = self.labels([ticker])[ticker]
        data = self._fundamentals(ticker)
        if data.empty:
            return pd.DataFrame(), [f"Keine Fundamentaldaten für {label}."]
        notes = []
        measures = [m for m in measures or [] if m in set(data["measure"])]
        data = data[data["measure"].isin(measures)]
        missing = data[data["value"].isna()]
        if not missing.empty:
            items = ", ".join(f"{r.measure} ({r.report_date})" for r in missing.itertuples())
            notes.append(f"Ohne Wechselkurs nicht in EUR umrechenbar, ausgelassen: {items}.")
        data = data.dropna(subset=["value"])
        if data.empty:
            return pd.DataFrame(), notes
        table = data.pivot(index="report_date", columns="measure", values="value")
        return table.reindex(columns=[m for m in measures if m in table.columns]), notes

    def _latest_stock_infos(self) -> pd.DataFrame:
        return self.cache.get(("stock_infos",), lambda: read_sql(
            "SELECT ticker, measure, as_of_date, value FROM v_latest_stock_info", None))

    def stock_infos_view(self, tickers, measures) -> pd.DataFrame:
        """Neuester Wert je Asset und Kennzahl für die Auswahl ohne Benchmark (F-12.14, V6), im
        Langformat (`label`, `measure`, `value`, `as_of_date`); fehlende Werte ohne Zeile (A-02)."""
        tickers = self.market_tickers(tickers)
        data = self._latest_stock_infos()
        data = data[data["ticker"].isin(tickers) & data["measure"].isin(measures or [])].copy()
        order = {t: i for i, t in enumerate(tickers)}
        measure_order = {m: i for i, m in enumerate(measures or [])}
        data = data.sort_values(["ticker", "measure"], key=lambda s: s.map(order if s.name == "ticker"
                                                                            else measure_order))
        data["label"] = data["ticker"].map(self.labels(tickers))
        return data[["label", "measure", "value", "as_of_date"]].reset_index(drop=True)

    # Backtesting-Sektion (F-12.09, F-08.04, F-08.05; AP 15)
    def backtest_tickers(self, selection) -> list[str]:
        """Assets der globalen Auswahl mit Bewertungsversionen oder Prognosen (V7, Q7b, Q17f)."""
        available = self.cache.get(("backtest_tickers",), lambda: set(read_sql(
            "SELECT DISTINCT a.ticker FROM forecasts f JOIN assets a ON a.asset_id = f.asset_id "
            "UNION SELECT ticker FROM v_model_evaluations", None)["ticker"]))
        return [t for t in self.market_tickers(selection) if t in available]

    def model_evaluations(self, ticker: str) -> pd.DataFrame:
        """Alle Bewertungsversionen eines Assets, neueste zuerst, mit Beschriftung (V8)."""
        def load():
            df = read_sql(
                "SELECT version_id, config_name, origin, definition, target_column, data_end, prediction_days, "
                "trained_at, rmse, mae, mape, eval_start, eval_end, eval_n_obs, is_selected "
                "FROM v_model_evaluations WHERE asset_id = :a ORDER BY trained_at DESC, version_id DESC",
                {"a": self._asset_id(ticker)})
            df["is_selected"] = df["is_selected"].astype(bool)
            df["label"] = [f"#{r.version_id} {r.config_name} ({r.origin}, {r.data_end})"
                           + (" ★" if r.is_selected else "") for r in df.itertuples()]
            return df
        if not ticker or ticker not in self.assets().index:
            return pd.DataFrame(columns=["version_id", "label", "is_selected", "rmse"])
        return self.cache.get(("model_evaluations", ticker), load)

    def model_options(self, ticker) -> tuple[list[dict], list[int]]:
        """Optionen der Modellauswahl (Beschriftung mit RMSE, aktives Modell ★) und Vorbelegung:
        Version des aktiven Modells, ohne aktives Modell die neueste Version (V8)."""
        evals = self.model_evaluations(ticker)
        options = [{"label": r.label + ("" if pd.isna(r.rmse) else f" · RMSE {r.rmse:.2f}"),
                    "value": int(r.version_id)} for r in evals.itertuples()]
        selected = [int(v) for v in evals.loc[evals["is_selected"], "version_id"]]
        return options, selected or [o["value"] for o in options[:1]]

    def _holdout(self, ticker: str) -> pd.DataFrame:
        def load():
            df = read_sql("SELECT version_id, target_date, predicted_value, actual_value "
                          "FROM v_holdout_evaluation WHERE asset_id = :a ORDER BY version_id, target_date",
                          {"a": self._asset_id(ticker)})
            df["target_date"] = pd.to_datetime(df["target_date"])
            return df
        return self.cache.get(("holdout", ticker), load)

    def holdout_view(self, ticker, version_ids) -> HoldoutView:
        """Ist gegen Holdout-Prognose der gewählten Versionen mit Kennzahlen (F-08.04, V8)."""
        view = HoldoutView()
        evals = self.model_evaluations(ticker)
        known = set(evals["version_id"].astype(int))
        ids = [int(v) for v in dict.fromkeys(version_ids or []) if v is not None and int(v) in known]
        if not ids:
            return view
        c = self.const_cols
        evals = evals.set_index("version_id").loc[ids]
        data = self._holdout(ticker)
        data = data[data["version_id"].isin(ids)]

        predicted, actual = {}, {}
        for version_id, row in evals.iterrows():
            rows = data[data["version_id"] == version_id].set_index("target_date")
            predicted[row["label"]] = rows["predicted_value"]
            name = f"Actual ({row['target_column']})"
            actual[name] = rows["actual_value"] if name not in actual else \
                actual[name].combine_first(rows["actual_value"])
        view.predicted = pd.DataFrame(predicted).sort_index()
        view.actual = pd.DataFrame(actual).sort_index()

        for version_id, row in evals.iterrows():
            view.rows.append({
                c["model"]: row["label"], c["origin"]: row["origin"],
                c["active"]: "★" if row["is_selected"] else "",
                c["trained_at"]: _text(row["trained_at"]), c["data_end"]: _text(row["data_end"]),
                c["horizon"]: row["prediction_days"],
                c["eval_window"]: f"{_text(row['eval_start']) or '–'} – {_text(row['eval_end']) or '–'}",
                c["n_obs"]: row["eval_n_obs"], c["rmse"]: row["rmse"], c["mae"]: row["mae"],
                c["mape"]: row["mape"]})
            try:
                definition = json.dumps(json.loads(row["definition"]), indent=1, ensure_ascii=False)
            except (TypeError, ValueError):
                definition = _text(row["definition"]) or ""
            # Tooltip nur in der Spalte „Model“; ohne Ausblenden (`tooltip_duration=None`, Nachtrag B1)
            view.tooltips.append({c["model"]: {"value": f"```\n{definition}\n```", "type": "markdown"}})
        view.rows = records(pd.DataFrame(view.rows))
        return view

    def _forecast_runs(self, ticker: str) -> pd.DataFrame:
        """`future`-Prognosen eines Assets mit Konfiguration und Ist-Kurs am h-ten Handelstag
        nach `as_of_date` (A-18); Ist-Spalte nach der Zielspalte der Konfiguration (V10)."""
        def load():
            params = {"a": self._asset_id(ticker)}
            forecasts = read_sql(
                "SELECT f.version_id, f.as_of_date, f.horizon_step, f.target_date, f.predicted_value, "
                "c.name AS config_name, c.origin, c.target_column, v.prediction_days FROM forecasts f "
                "JOIN model_versions v ON v.version_id = f.version_id "
                "JOIN model_configs c ON c.config_id = v.config_id "
                "WHERE f.asset_id = :a AND f.kind = 'future' "
                "ORDER BY f.as_of_date, f.version_id, f.horizon_step", params)
            actuals = read_sql(
                "SELECT version_id, as_of_date, horizon_step, actual_date, actual_adj_close, actual_close "
                "FROM v_forecast_backtest WHERE asset_id = :a", params)
            df = forecasts.merge(actuals, on=["version_id", "as_of_date", "horizon_step"], how="left")
            # Ohne jeden Ist-Kurs sind die Ist-Spalten nach dem Join `object` (nur None): explizit
            # nach float wandeln, sonst FutureWarning „incompatible dtype“ beim Zuweisen
            df["actual_value"] = np.nan
            for target, column in TARGET_COLUMNS.items():
                mask = df["target_column"] == target
                df.loc[mask, "actual_value"] = pd.to_numeric(df.loc[mask, column], errors="coerce").astype(float)
            df["plot_date"] = pd.to_datetime(df["actual_date"].fillna(df["target_date"]))
            df["run"] = df["as_of_date"].astype(str) + "|" + df["version_id"].astype(str)
            return df
        return self.cache.get(("forecast_runs", ticker), load)

    def portfolio_forecast_run(self, ticker) -> str | None:
        """Schlüssel (`as_of_date|version_id`) des Laufs, den die Portfolio-Sektion verwendet:
        dieselbe View wie `latest_forecasts` (`v_latest_future_forecast`), daher immer übereinstimmend."""
        if not ticker or ticker not in self.assets().index:
            return None

        def load():
            df = read_sql("SELECT DISTINCT as_of_date, version_id FROM v_latest_future_forecast "
                          "WHERE asset_id = :a", {"a": self._asset_id(ticker)})
            return None if df.empty else f"{df.iloc[0]['as_of_date']}|{df.iloc[0]['version_id']}"
        return self.cache.get(("portfolio_forecast_run", ticker), load)

    def forecast_run_options(self, ticker) -> tuple[list[dict], list[str]]:
        """Prognoseläufe, neueste zuerst; Vorbelegung: neuester Lauf mit Ist-Kursen, sonst der
        neueste Lauf (V9). Der Lauf der Portfolio-Sektion trägt `PORTFOLIO_MARK`."""
        if not ticker or ticker not in self.assets().index:
            return [], []
        df = self._forecast_runs(ticker)
        if df.empty:
            return [], []
        runs = (df.groupby("run", sort=False)
                  .agg(as_of_date=("as_of_date", "first"), version_id=("version_id", "first"),
                       config_name=("config_name", "first"), origin=("origin", "first"),
                       horizon=("prediction_days", "first"), n_actual=("actual_value", "count"))
                  .sort_values(["as_of_date", "version_id"], ascending=False))
        portfolio_run = self.portfolio_forecast_run(ticker)
        options = [{"label": f"{r.as_of_date} · {r.config_name} ({r.origin}) · {r.horizon} Tage"
                             + (f" · {PORTFOLIO_MARK}" if run == portfolio_run else ""),
                    "value": run} for run, r in runs.iterrows()]
        with_actual = runs.index[runs["n_actual"] > 0]
        return options, [with_actual[0] if len(with_actual) else runs.index[0]]

    def forecast_backtest_view(self, ticker, run_keys) -> ForecastBacktestView:
        """Prognose gegen Ist-Kurs der gewählten Läufe mit RMSE/MAE/MAPE je Lauf (F-08.05, V9)."""
        view = ForecastBacktestView()
        if not ticker or ticker not in self.assets().index:
            return view
        df = self._forecast_runs(ticker)
        keys = [k for k in dict.fromkeys(run_keys or []) if k in set(df["run"])]
        if not keys:
            return view
        c = self.const_cols
        portfolio_run = self.portfolio_forecast_run(ticker)
        forecasts, rows, horizons = {}, [], set()
        for key in keys:
            run = df[df["run"] == key]
            first = run.iloc[0]
            mark = f" · {PORTFOLIO_MARK}" if key == portfolio_run else ""
            forecasts[f"Forecast {first['as_of_date']} (#{first['version_id']}){mark}"] = \
                run.set_index("plot_date")["predicted_value"]
            errors = forecast_errors(run["actual_value"], run["predicted_value"])
            horizons.add(int(first["prediction_days"]))
            rows.append({c["forecast_date"]: str(first["as_of_date"]), c["config"]: first["config_name"],
                         c["origin"]: first["origin"], c["horizon"]: int(first["prediction_days"]),
                         c["n_obs"]: int(errors["n_obs"]), c["rmse"]: errors["rmse"],
                         c["mae"]: errors["mae"], c["mape"]: errors["mape"]})
        view.forecasts = pd.DataFrame(forecasts).sort_index()
        view.rows = records(pd.DataFrame(rows))

        selected = df[df["run"].isin(keys)]
        start = pd.Timestamp(selected["as_of_date"].min())
        prices = self._prices(ticker)
        view.actual = pd.DataFrame({f"Actual ({t})": prices.loc[start:, t].dropna()
                                    for t in dict.fromkeys(selected["target_column"]) if t in prices})
        if selected["actual_value"].notna().sum() == 0:
            view.notes.append("Noch keine Ist-Kurse für die gewählten Prognosen.")
        if horizons - {self.prediction_days}:
            view.notes.append(f"Läufe mit einem Horizont ungleich {self.prediction_days} Tagen sind nur "
                              "eingeschränkt mit den übrigen vergleichbar (Q19i).")
        return view
