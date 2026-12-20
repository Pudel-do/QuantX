"""R-Tests AP 14: Portfolio-Modul gegen `main` @ d9fe228 (F-10.01, F-10.03, F-10.04, F-11.02;
A-08, A-19, A-23, A-25).

- Gewichte: Min-Varianz und Max-Sharpe (risk_free_rate 0) gegen die eingefrorene Kopie
  `tests/regression/legacy/portfolio_generator.py` auf den Werktagsrenditen aus `main`
  (`data/raw/stock_returns.csv`). Auswahl mit gleicher Historie (A-23): 4GLD.DE und GAGG.MI über die
  ganze Historie, dazu LYP6.DE in einem Zeitraum nach seinem ersten Kurs. Toleranz 0,001 (die
  Altgewichte sind auf 3 Stellen gerundet, A-25).
- Renditebasis: `common_window` gleich `_return_cleaning` aus `main` bei gleicher Historie;
  Portfoliorendite als Matrixprodukt gleich der Schleife `get_returns` (1e-12).
- Long-Positionen gegen `data/processed/portfolio_long_position.pkl`: Kurs = AMOUNT / LONG_POSITION
  aus einer Position > 0 (alle Typen teilen die Kurse); Investment = AMOUNT / ACTUAL_WEIGHT
  (1800 im Referenzlauf, nicht das `investment` aus `parameter.legacy.json`).
"""

import pandas as pd
import pytest

from core.portfolio import (common_window, long_positions, max_sharpe_weights, min_variance_weights,
                            portfolio_returns)
from tests.regression.legacy.portfolio_generator import PortfolioGenerator, return_cleaning
from tests.regression.reference import load_reference

pytestmark = pytest.mark.regression

ATOL_WEIGHTS = 0.001
SELECTIONS = {
    "full_history": (["4GLD.DE", "GAGG.MI"], None, None),
    "with_short_history": (["4GLD.DE", "GAGG.MI", "LYP6.DE"], "2024-03-01", "2025-12-31"),
}


@pytest.fixture(scope="module")
def grid_returns() -> pd.DataFrame:
    frame = load_reference("data/raw/stock_returns.csv")
    frame.index = pd.to_datetime(frame.index)
    return frame


def period(grid_returns, tickers, start, end):
    return grid_returns[tickers].loc[slice(pd.Timestamp(start) if start else None,
                                           pd.Timestamp(end) if end else None)]


@pytest.mark.parametrize("name", SELECTIONS)
def test_window_equals_main_cleaning(grid_returns, name):
    data = period(grid_returns, *SELECTIONS[name])
    window = common_window(data)
    assert not window.shortened
    pd.testing.assert_frame_equal(window.returns, return_cleaning(data))


@pytest.mark.parametrize("name", SELECTIONS)
def test_optimized_weights_match_main(grid_returns, name):
    data = period(grid_returns, *SELECTIONS[name])
    cleaned = common_window(data).returns
    legacy = PortfolioGenerator(return_cleaning(data))
    new_min = min_variance_weights(cleaned)
    new_sharpe = max_sharpe_weights(cleaned, risk_free_rate=0.0)
    assert new_min.success and new_sharpe.success
    pd.testing.assert_series_equal(new_min.weights, pd.Series(legacy.get_min_var_weights()),
                                   atol=ATOL_WEIGHTS, rtol=0, check_names=False)
    pd.testing.assert_series_equal(new_sharpe.weights, pd.Series(legacy.get_max_sharpe_weights()),
                                   atol=ATOL_WEIGHTS, rtol=0, check_names=False)


@pytest.mark.parametrize("name", SELECTIONS)
def test_portfolio_returns_match_main_loop(grid_returns, name):
    """Optimierung Matrixprodukt statt Schleife je Ticker: gleiche Renditen (1e-12)."""
    data = period(grid_returns, *SELECTIONS[name])
    cleaned = common_window(data).returns
    weights = min_variance_weights(cleaned).weights
    expected = PortfolioGenerator(return_cleaning(data)).get_returns(weights.to_dict())
    pd.testing.assert_series_equal(portfolio_returns(cleaned, weights), expected, atol=1e-12, check_names=False)


@pytest.fixture(scope="module")
def reference_positions() -> dict:
    return load_reference("data/processed/portfolio_long_position.pkl")


def reference_prices(reference_positions) -> pd.Series:
    rows = pd.concat(reference_positions.values())
    held = rows[rows["LONG_POSITION"] > 0]
    return (held["AMOUNT"] / held["LONG_POSITION"]).groupby(level=0).first()


def reference_investment(reference_positions) -> float:
    rows = pd.concat(reference_positions.values())
    held = rows[rows["ACTUAL_WEIGHT"] > 0]
    investments = (held["AMOUNT"] / held["ACTUAL_WEIGHT"]).round(6).unique()
    assert len(investments) == 1
    return float(investments[0])


@pytest.mark.parametrize("ptype", ["MaximumSharpeRatio", "MinimumVariance", "CustomWeights"])
def test_long_positions_match_reference(reference_positions, ptype):
    prices = reference_prices(reference_positions)
    investment = reference_investment(reference_positions)
    assert investment == pytest.approx(1800)
    expected = reference_positions[ptype]
    table = long_positions(expected["OPTIMAL_WEIGHT"], prices, investment)
    assert (table["long_position"] == expected["LONG_POSITION"]).all()
    pd.testing.assert_series_equal(table["actual_weight"], expected["ACTUAL_WEIGHT"],
                                   atol=1e-9, check_names=False)
    pd.testing.assert_series_equal(table["amount"], expected["AMOUNT"], atol=1e-6, check_names=False)
