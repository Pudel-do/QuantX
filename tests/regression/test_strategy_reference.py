"""R-Tests AP 09: MA-Strategie gegen `main` @ d9fe228 (F-05.04, F-05.05; A-09, Q20i, J2).

Eingabe: `data/raw/closing_quotes.csv` (Kurse aus `main`, Werktagsraster mit Lücken; die
Lücken entfernt `dropna` wie in `main`). Nur die Test-Ticker (Q20m). Referenz: eingefrorene
Kopie `tests/regression/legacy/data_analysis.py`.

- F-05.04: `backtest` je Grid-Kombination = `vectorized_backtesting` aus `main`.
- F-05.04/Q20i: Position und kumulierte Renditen mit den Fenstern aus
  `optimal_moving_averages.csv` = `moving_averages.csv`.
- F-05.05: gegen einen Nachbau mit gemeinsamem Fenster (A-09): Altfunktion je Kombination auf
  der Kursreihe ab Position `max(SMA2) − SMA2`. Nicht gegen `optimal_moving_averages.csv`.
  Verglichen werden Outperformance, Markt- und Strategierendite; die Fenster nur, wenn das
  Maximum eindeutig ist (J2).
"""

from itertools import product

import numpy as np
import pandas as pd
import pytest

from core.metrics import cumulate_returns
from core.strategy import backtest, optimize
from tests.regression.legacy import data_analysis as legacy
from tests.regression.reference import REGRESSION_TICKERS, load_reference, select_tickers

pytestmark = pytest.mark.regression

ATOL = 1e-12
SMA1 = range(20, 61, 4)
SMA2 = range(180, 281, 10)


@pytest.fixture(scope="module")
def closing_quotes():
    return select_tickers(load_reference("data/raw/closing_quotes.csv"), REGRESSION_TICKERS)


@pytest.mark.parametrize("ticker", REGRESSION_TICKERS)
def test_backtest_matches_main_for_every_combination(closing_quotes, ticker):
    q = closing_quotes[ticker]
    for s1, s2 in product(SMA1, SMA2):
        new = backtest(q, s1, s2)
        old = legacy.vectorized_backtesting(q, s1, s2)
        assert list(new.index) == list(old.index)
        np.testing.assert_array_equal(new["position"].to_numpy(), old["POSITION"].to_numpy())
        np.testing.assert_allclose(new["returns"], old["RETURNS"], atol=ATOL, rtol=0)
        np.testing.assert_allclose(new["strategy"], old["STRATEGY"], atol=ATOL, rtol=0)


@pytest.mark.parametrize("ticker", REGRESSION_TICKERS)
def test_position_and_cumulated_returns_match_moving_averages_csv(closing_quotes, ticker):
    optimal = load_reference("data/processed/optimal_moving_averages.csv")[ticker]
    ref = load_reference("data/processed/moving_averages.csv")
    ref = ref[ref["TICKER"] == ticker].dropna(subset=["POSITION"])
    bt = backtest(closing_quotes[ticker], int(optimal["SMA1"]), int(optimal["SMA2"]))
    assert list(bt.index) == list(ref.index)
    np.testing.assert_array_equal(bt["position"].to_numpy(), ref["POSITION"].to_numpy())
    np.testing.assert_allclose(cumulate_returns(bt["returns"], start=1), ref["CUM_RETURNS"], atol=1e-9, rtol=0)
    np.testing.assert_allclose(cumulate_returns(bt["strategy"], start=1), ref["CUM_STRATEGY"], atol=1e-9, rtol=0)


@pytest.mark.parametrize("ticker", REGRESSION_TICKERS)
def test_optimum_matches_common_window_rebuild(closing_quotes, ticker):
    q = closing_quotes[ticker].dropna()
    max_long = max(SMA2)
    rebuild = {}
    for s1, s2 in product(SMA1, SMA2):
        bt = legacy.vectorized_backtesting(q.iloc[max_long - s2:], s1, s2)
        market, strategy = np.exp(bt["RETURNS"].sum()), np.exp(bt["STRATEGY"].sum())
        rebuild[(s1, s2)] = (market - 1, strategy - 1, strategy - market)
    best_value = max(v[2] for v in rebuild.values())
    winners = [k for k, v in rebuild.items() if abs(v[2] - best_value) <= ATOL]

    result = optimize(q, SMA1, SMA2)
    assert result.outperformance == pytest.approx(best_value, abs=ATOL)
    assert (result.sma_short_window, result.sma_long_window) in winners
    if len(winners) == 1:
        assert (result.sma_short_window, result.sma_long_window) == winners[0]
    else:  # J2: erste Kombination in Grid-Reihenfolge
        assert (result.sma_short_window, result.sma_long_window) == min(winners)
    expected = rebuild[(result.sma_short_window, result.sma_long_window)]
    assert result.market_return == pytest.approx(expected[0], abs=ATOL)
    assert result.strategy_return == pytest.approx(expected[1], abs=ATOL)
