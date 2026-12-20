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
"""

import logging
import re
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from core.metrics import annualized_return, annualized_vola, correlation, cumulate_returns, total_return
from core.portfolio import (check_custom_weights, common_window, forecast_weight_share, future_returns,
                            long_positions, max_sharpe_weights, min_variance_weights, performance,
                            portfolio_returns, rounded_portfolio_weights)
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
