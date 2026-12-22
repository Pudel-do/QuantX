"""R-Tests AP 14: Portfolio-Modul gegen `main` @ d9fe228 (F-10.01, F-10.03, F-10.04, F-10.06, F-11.02;
A-01, A-06, A-08, A-19, A-23, A-25).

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
- Kennzahlen (F-10.06, ergänzt in der Regressionsprüfung, Y1) gegen
  `main:core/portfolio_generator.get_portfolio_performance` (`:142-148`) mit den eingefrorenen
  Altformeln (`tests/regression/legacy/utils_metrics.py`), Benchmark IWDA.L aus
  `data/raw/benchmark_returns.csv`. Portfoliozeilen: Gesamt- und ann. Rendite und Korrelation gleich
  `main`, Vola und Sharpe nach der korrigierten Formel (A-01). Benchmark: `main` füllt ihre
  Rasterlücken mit 0 (`_return_cleaning`), neu zählt sie nur auf ihren Handelstagen (A-06, Q18a);
  verglichen wird deshalb mit den Altformeln auf den Benchmark-Tagen ohne Lücke.
"""

import numpy as np
import pandas as pd
import pytest

from core.portfolio import (common_window, long_positions, max_sharpe_weights, min_variance_weights,
                            performance, portfolio_returns)
from tests.regression.legacy import utils_metrics as legacy_metrics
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


# --- Kennzahlen (F-10.06) -------------------------------------------------------------------

@pytest.fixture(scope="module")
def grid_benchmark() -> pd.Series:
    frame = load_reference("data/raw/benchmark_returns.csv")
    frame.index = pd.to_datetime(frame.index)
    return frame["IWDA.L"]


def legacy_performance(rets: pd.Series, bench_rets: pd.Series) -> dict:
    """`main:core/portfolio_generator.get_portfolio_performance` (`:142-148`), Altformeln eingefroren."""
    total_ret = legacy_metrics.calc_total_return(rets)
    ann_mean_ret = legacy_metrics.calc_annualized_mean_return(rets)
    ann_mean_vol = legacy_metrics.calc_annualized_vola(rets)
    sharpe_ratio = ann_mean_ret / ann_mean_vol
    bench_corr = rets.corr(bench_rets)
    return {"total_return": total_ret, "annualized_return": ann_mean_ret,
            "annualized_vola": ann_mean_vol, "sharpe_ratio": sharpe_ratio,
            "benchmark_correlation": bench_corr}


def portfolio_frames(grid_returns, grid_benchmark, name):
    tickers, start, end = SELECTIONS[name]
    data = period(grid_returns, tickers, start, end)
    bench = grid_benchmark.loc[data.index]
    window = common_window(data, bench)
    weights = {"MinimumVariance": min_variance_weights(window.returns).weights,
               "MaximumSharpeRatio": max_sharpe_weights(window.returns, risk_free_rate=0.0).weights}
    new_rets = pd.DataFrame({k: portfolio_returns(window.returns, w) for k, w in weights.items()})
    legacy_rets = {k: PortfolioGenerator(return_cleaning(data)).get_returns(w.to_dict())
                   for k, w in weights.items()}
    legacy_bench = return_cleaning(bench).fillna(0.0)  # wie `main:_return_cleaning`
    return window, new_rets, legacy_rets, legacy_bench


@pytest.mark.parametrize("name", SELECTIONS)
def test_portfolio_performance_matches_main(grid_returns, grid_benchmark, name):
    window, new_rets, legacy_rets, legacy_bench = portfolio_frames(grid_returns, grid_benchmark, name)
    table = performance(new_rets, window.benchmark, benchmark_key="IWDA.L")
    trading_days_bench = window.benchmark  # ohne Rasterlücken (A-06)
    for ptype, rets in legacy_rets.items():
        expected = legacy_performance(rets, trading_days_bench)
        row = table.loc[ptype]
        for column in ("total_return", "annualized_return", "benchmark_correlation"):
            assert row[column] == pytest.approx(expected[column], abs=1e-12), (ptype, column)
        # A-01: korrigierte Vola std · sqrt(252), Sharpe damit (risk_free_rate 0)
        assert row["annualized_vola"] == pytest.approx(rets.std() * np.sqrt(252), abs=1e-12)
        assert row["sharpe_ratio"] == pytest.approx(expected["annualized_return"] / row["annualized_vola"],
                                                    abs=1e-12)
        assert abs(row["annualized_vola"] - expected["annualized_vola"]) > 1e-3  # Altformel weicht ab
        # Korrelation in `main` mit 0 an den Benchmark-Lücken: nur dort verschieden
        assert rets.corr(legacy_bench) != pytest.approx(expected["benchmark_correlation"], abs=1e-6)


@pytest.mark.parametrize("name", SELECTIONS)
def test_benchmark_row_on_own_trading_days(grid_returns, grid_benchmark, name):
    window, new_rets, _, legacy_bench = portfolio_frames(grid_returns, grid_benchmark, name)
    row = performance(new_rets, window.benchmark, benchmark_key="IWDA.L").loc["IWDA.L"]
    expected = legacy_performance(window.benchmark, window.benchmark)
    assert row["total_return"] == pytest.approx(expected["total_return"], abs=1e-12)
    assert row["annualized_return"] == pytest.approx(expected["annualized_return"], abs=1e-12)
    assert row["benchmark_correlation"] == pytest.approx(1.0, abs=1e-12)
    # `main` mit Nullen an den Lücken: gleiche Gesamtrendite, kleinere ann. Rendite (mehr Tage, A-06)
    main_row = legacy_performance(legacy_bench, legacy_bench)
    assert main_row["total_return"] == pytest.approx(row["total_return"], abs=1e-12)
    assert len(legacy_bench) > len(window.benchmark)
    assert abs(main_row["annualized_return"]) < abs(row["annualized_return"])
