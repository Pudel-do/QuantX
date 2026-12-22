"""R-Tests AP 13: Market-Sektion gegen die Referenzdaten aus `main` @ d9fe228 (F-12.04–F-12.06;
A-01, A-06; Entscheidung T5).

Referenz-Renditen: unabhängig neu berechnete Log-Renditen auf den echten Handelstagen aus
`features/daily_trading_data.pkl` (`ADJUSTED_CLOSE`), Test-Ticker (Q20m). Sie werden in die
Test-DB geschrieben und über den Dashboard-Adapter gelesen (Cache, View `v_returns`, Zuschnitt).

- Gesamt- und ann. Rendite: gleich den eingefrorenen Altformeln (`tests/regression/legacy`),
  angewendet wie in `main` je Asset nach `dropna()` (`main:core/dashboard_adapter.py:596-600`).
- Vola: korrigierte Formel `std · sqrt(252)` (A-01); die Altformel weicht ab.
- Kumulierung: gleich der Altformel (Startwert 1000); Korrelation gleich `DataFrame.corr()`.
- A-06: Auf dem Werktagsraster aus `main` (`data/raw/stock_returns.csv`) geht die Kursbewegung
  über Börsenfeiertage verloren; Gesamtrendite LYP6.DE 29,8 % statt 36,1 % im selben Zeitraum.
Toleranz 1e-12 (T6: spaltenweise Berechnung gleich der Schleife je Asset).
"""

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import text

from core.dashboard_adapter import DashboardAdapter
from tests.regression.legacy import utils_metrics as legacy
from tests.regression.reference import REGRESSION_TICKERS, load_reference, select_tickers

pytestmark = pytest.mark.regression

ATOL = 1e-12
PERIOD = ("2024-03-01", "2025-06-30")  # Teilzeitraum über den Regler


@pytest.fixture(scope="module")
def reference_returns() -> pd.DataFrame:
    trading = select_tickers(load_reference("features/daily_trading_data.pkl"), REGRESSION_TICKERS)
    series = {}
    for ticker, data in trading.items():
        prices = data["ADJUSTED_CLOSE"]
        series[ticker] = np.log(prices / prices.shift(1)).dropna()
    return pd.DataFrame(series)


@pytest.fixture
def adapter(test_db, settings, reference_returns):
    with test_db.begin() as conn:
        for asset_id, ticker in enumerate(REGRESSION_TICKERS, start=1):
            conn.execute(text("INSERT INTO assets (asset_id, ticker, short_name) VALUES (:a, :t, :t)"),
                         {"a": asset_id, "t": ticker})
            values = reference_returns[ticker].dropna()
            conn.execute(text("INSERT INTO return_features (asset_id, date, daily_returns) VALUES (:a, :d, :r)"),
                         [{"a": asset_id, "d": d.strftime("%Y-%m-%d"), "r": float(r)} for d, r in values.items()])
        conn.execute(text("INSERT INTO pipeline_runs (pipeline, started_at, finished_at, status) "
                          "VALUES ('data', '2026-12-20 09:00:00', '2026-12-20 10:00:00', 'success')"))
    return DashboardAdapter(settings)


def cut(df, start, end):
    return df.loc[slice(pd.Timestamp(start) if start else None, pd.Timestamp(end) if end else None)]


@pytest.mark.parametrize("period", [(None, None), PERIOD])
def test_performance_table_against_main_formulas(adapter, settings, reference_returns, period):
    c = settings.constants["dashboard"]
    rows = {r[c["asset"]]: r for r in adapter.performance_rows(list(REGRESSION_TICKERS), *period)}
    expected = cut(reference_returns, *period)
    assert set(rows) == set(REGRESSION_TICKERS)
    for ticker in REGRESSION_TICKERS:
        values = expected[ticker].dropna()
        assert len(values) > 100
        assert rows[ticker][c["total_ret"]] == pytest.approx(legacy.calc_total_return(values), abs=ATOL)
        assert rows[ticker][c["ann_mean_ret"]] == pytest.approx(legacy.calc_annualized_mean_return(values), abs=ATOL)
        assert rows[ticker][c["ann_vola"]] == pytest.approx(values.std() * np.sqrt(252), abs=ATOL)
        assert abs(rows[ticker][c["ann_vola"]] - legacy.calc_annualized_vola(values)) > 1e-3  # A-01


def test_cumulative_returns_and_correlation_against_main(adapter, reference_returns):
    expected = cut(reference_returns, *PERIOD)[list(REGRESSION_TICKERS)]
    cum = adapter.cumulative_returns(list(REGRESSION_TICKERS), *PERIOD)
    pd.testing.assert_frame_equal(cum, legacy.cumulate_returns(expected), atol=ATOL, rtol=0,
                                  check_names=False, check_freq=False)
    corr = adapter.correlation(list(REGRESSION_TICKERS), *PERIOD)
    pd.testing.assert_frame_equal(corr, expected.corr(), atol=ATOL, rtol=0, check_names=False)


def test_trading_days_keep_moves_over_holidays(reference_returns):
    """A-06: gleicher Zeitraum, Werktagsraster aus `main` gegen echte Handelstage."""
    grid = select_tickers(load_reference("data/raw/stock_returns.csv"), REGRESSION_TICKERS)["LYP6.DE"].dropna()
    grid.index = pd.to_datetime(grid.index)
    trading = reference_returns["LYP6.DE"].dropna()
    trading = trading[trading.index <= grid.index.max()]
    assert legacy.calc_total_return(grid) == pytest.approx(0.298, abs=1e-3)
    assert legacy.calc_total_return(trading) == pytest.approx(0.361, abs=1e-3)
