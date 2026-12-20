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

Die Kennzahlen der Market-Sektion nutzen bis AP 13 die Altformeln aus `misc.utils` (O2).
"""

import logging
import re
import threading
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from db.repositories.pipeline_runs import PipelineRunRepository
from misc.schema_utils import read_sql
from misc.utils import calc_annualized_mean_return, calc_annualized_vola, calc_total_return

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


def local_date(finished_at) -> str | None:
    """`finished_at` (UTC-Text 'YYYY-MM-DD HH:MM:SS') → Datum in Ortszeit 'TT.MM.JJJJ' (O1)."""
    if not finished_at:
        return None
    utc = datetime.strptime(str(finished_at)[:19], "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
    return utc.astimezone().strftime("%d.%m.%Y")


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


# --- Adapter ---------------------------------------------------------------------------------

class DashboardAdapter:

    def __init__(self, settings, runs: PipelineRunRepository | None = None):
        self.constants = settings.constants
        self.const_cols = settings.constants["dashboard"]
        self.name_field = settings.dashboard.display_name_field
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
        """Datum des letzten erfolgreichen Laufs je Pipeline in Ortszeit (F-12.16, O1)."""
        return self.cache.get(("data_status",), lambda: {
            p: local_date(self.runs.latest_success_finished_at(p)) for p in ("data", "forecast")})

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

    # Market-Sektion (Kennzahlen bis AP 13 mit den Altformeln, O2)
    def cumulative_returns(self, tickers, start, end) -> pd.DataFrame:
        rets = self.returns(tickers, start, end)
        return rets.cumsum().apply(np.exp) * 1000

    def performance_rows(self, tickers, start, end) -> list[dict]:
        """Zeilen der Performance-Tabelle, ungerundet als Anteile (Anzeige in Prozent, S6)."""
        rets = self.returns(tickers, start, end)
        labels = self.labels(rets.columns)
        c = self.const_cols
        rows = []
        for ticker in rets.columns:
            values = rets[ticker].dropna()
            rows.append({c["asset"]: labels[ticker],
                         c["ann_mean_ret"]: float(calc_annualized_mean_return(values)),
                         c["total_ret"]: float(calc_total_return(values)),
                         c["ann_vola"]: float(calc_annualized_vola(values))})
        return rows

    def correlation(self, tickers, start, end) -> pd.DataFrame:
        return self.returns(tickers, start, end).corr()
