"""U-Tests AP 14: Portfolio-Modul (F-10.01–F-10.07, F-11.02, F-11.05; Q20b–Q20d; A-19, A-23–A-25).

Synthetische Renditen mit festem Seed (`np.random.default_rng(14)`).
"""

import math

import numpy as np
import pandas as pd
import pytest

import core.portfolio as portfolio
from core.metrics import annualized_vola, portfolio_volatility, sharpe_ratio
from core.portfolio import (check_custom_weights, common_window, forecast_weight_share, future_returns,
                            long_positions, max_sharpe_weights, min_variance_weights, performance,
                            portfolio_returns, update_custom_weights)
from tests.regression.legacy.portfolio_generator import update_custom_weights_store

DATES = pd.bdate_range("2024-01-01", periods=300)


@pytest.fixture
def rets():
    rng = np.random.default_rng(14)
    return pd.DataFrame({"A": rng.normal(0.0006, 0.010, len(DATES)),
                         "B": rng.normal(0.0003, 0.006, len(DATES)),
                         "C": rng.normal(0.0008, 0.015, len(DATES))}, index=DATES)


# --- Fenster (Q20b, U1) ----------------------------------------------------------------------

def test_window_drops_first_row_and_keeps_full_period(rets):
    window = common_window(rets)
    assert window.start == DATES[1] and window.end == DATES[-1]
    assert not window.shortened and window.limiting is None
    pd.testing.assert_frame_equal(window.returns, rets.iloc[1:])


def test_window_starts_at_latest_first_valid_return(rets):
    data = rets.copy()
    data.loc[:DATES[99], "C"] = np.nan      # C notiert später (A-23)
    data.loc[DATES[150], "A"] = np.nan      # Börsenfeiertag von A
    window = common_window(data)
    assert window.start == DATES[100] and window.shortened and window.limiting == "C"
    assert window.returns.index[0] == DATES[100]
    assert window.returns.loc[DATES[150], "A"] == 0.0           # im Fenster NaN → 0
    assert not window.returns.isna().any().any()


def test_window_benchmark_on_own_days_within_window(rets):
    data = rets.copy()
    data.loc[:DATES[9], "B"] = np.nan
    bench_days = DATES[::2]
    bench = pd.Series(0.001, index=bench_days)
    bench.iloc[0] = np.nan
    window = common_window(data, bench)
    assert window.benchmark.index.min() >= window.start
    assert window.benchmark.index.max() <= window.end
    assert set(window.benchmark.index) <= set(bench_days)
    assert not window.benchmark.isna().any()


def test_window_without_common_day(rets):
    data = rets.copy()
    data["C"] = np.nan
    assert common_window(data) is None
    assert common_window(rets.iloc[:1]) is None
    assert common_window(rets[[]]) is None


# --- Portfoliorendite (F-10.02) --------------------------------------------------------------

def test_portfolio_returns_nan_as_zero_and_missing_weights(rets):
    data = rets.copy()
    data.iloc[5, 0] = np.nan
    weights = pd.Series({"A": 0.5, "B": 0.5})                    # C ohne Gewicht
    result = portfolio_returns(data, weights)
    expected = (data[["A", "B"]].fillna(0) * 0.5).sum(axis=1)
    pd.testing.assert_series_equal(result, expected, check_names=False)


# --- Optimierer (F-10.03, F-10.04, Q20d) -----------------------------------------------------

def test_min_variance_weights_valid_and_minimal(rets):
    result = min_variance_weights(rets)
    assert result.success
    w = result.weights
    assert w.sum() == pytest.approx(1.0, abs=1e-6) and (w >= -1e-9).all()
    vola = annualized_vola(portfolio_returns(rets, w))
    assert vola == pytest.approx(portfolio_volatility(w, rets.cov()), rel=1e-12)
    for other in ([1 / 3] * 3, [0.2, 0.6, 0.2], [0, 1, 0]):
        assert vola <= annualized_vola(portfolio_returns(rets, pd.Series(other, index=rets.columns))) + 1e-9


@pytest.mark.parametrize("rf", [0.0, 0.02])
def test_max_sharpe_objective_equals_metrics(rets, rf):
    result = max_sharpe_weights(rets, rf)
    assert result.success
    w = result.weights
    best = sharpe_ratio(portfolio_returns(rets, w), rf)
    for other in ([1 / 3] * 3, [0.5, 0.0, 0.5], [0.2, 0.3, 0.5]):
        assert best >= sharpe_ratio(portfolio_returns(rets, pd.Series(other, index=rets.columns)), rf) - 1e-9


def test_optimizer_weights_unrounded(rets):
    w = min_variance_weights(rets).weights
    assert not np.allclose(w, w.round(3), atol=1e-12)


def test_optimizer_failure_hides_result(rets, monkeypatch, caplog):
    class Failed:
        x = np.array([0.4, 0.4, 0.2])
        success = False
        message = "Iteration limit reached"
    monkeypatch.setattr(portfolio, "minimize", lambda *a, **k: Failed())
    result = max_sharpe_weights(rets)
    assert not result.success and result.weights is None
    assert "Iteration limit" in result.message
    assert "max_sharpe failed" in caplog.text


def test_optimizer_non_finite_weights_hide_result(rets, monkeypatch):
    class NonFinite:
        x = np.array([np.nan, 0.5, 0.5])
        success = True
        message = "ok"
    monkeypatch.setattr(portfolio, "minimize", lambda *a, **k: NonFinite())
    assert min_variance_weights(rets).weights is None


def test_single_constituent_gets_full_weight(rets):
    assert min_variance_weights(rets[["A"]]).weights["A"] == pytest.approx(1.0)
    assert max_sharpe_weights(rets[["A"]]).weights["A"] == pytest.approx(1.0)


# --- Kennzahlen (F-10.06) --------------------------------------------------------------------

def test_performance_with_benchmark(rets):
    port = pd.DataFrame({"P": portfolio_returns(rets, pd.Series({"A": 0.5, "B": 0.5}))})
    bench = rets["C"].iloc[::2]
    table = performance(port, bench, "Bench", risk_free_rate=0.01)
    assert list(table.index) == ["P", "Bench"]
    assert table.loc["P", "annualized_vola"] == pytest.approx(annualized_vola(port["P"]))
    assert table.loc["Bench", "sharpe_ratio"] == pytest.approx(sharpe_ratio(bench, 0.01))
    assert table.loc["Bench", "benchmark_correlation"] == pytest.approx(1.0)
    common = port["P"].loc[bench.index]
    assert table.loc["P", "benchmark_correlation"] == pytest.approx(common.corr(bench))


def test_performance_without_benchmark(rets):
    table = performance(pd.DataFrame({"P": rets["A"]}))
    assert table["benchmark_correlation"].isna().all()


# --- Long-Positionen (F-11.02, A-08) ---------------------------------------------------------

def test_long_positions_like_main():
    weights = pd.Series({"A": 0.5, "B": 0.3, "C": 0.2})
    prices = pd.Series({"A": 120.0, "B": 33.3, "C": 500.0})
    table = long_positions(weights, prices, 1800)
    assert table.loc["A", "long_position"] == 7 and table.loc["A", "amount"] == pytest.approx(840.0)
    assert table.loc["B", "long_position"] == math.floor(540 / 33.3)
    assert table.loc["C", "long_position"] == 0 and table.loc["C", "actual_weight"] == 0
    assert table.loc["A", "actual_weight"] == pytest.approx(840 / 1800)


def test_long_positions_without_price():
    table = long_positions(pd.Series({"A": 0.6, "B": 0.4}), pd.Series({"A": 50.0}), 1000)
    assert table.loc["B", "optimal_weight"] == 0.4
    assert table.loc["B", ["actual_weight", "long_position", "amount"]].isna().all()
    assert table.loc["A", "long_position"] == 12


# --- Zukunftsrenditen (F-10.07, Q20c) --------------------------------------------------------

def forecast_rows(ticker, as_of_price, values, first_target):
    targets = pd.bdate_range(first_target, periods=len(values))
    return pd.DataFrame({"ticker": ticker, "horizon_step": range(1, len(values) + 1),
                         "target_date": targets, "predicted_value": values, "as_of_price": as_of_price})


def test_future_returns_step_one_from_actual_price():
    rows = forecast_rows("A", 100.0, [102.0, 101.0, 104.0], "2025-01-02")
    future = future_returns(rows, "2024-12-31")
    expected = np.log(np.array([102.0, 101.0, 104.0]) / np.array([100.0, 102.0, 101.0]))
    np.testing.assert_allclose(future["A"].to_numpy(), expected)


def test_future_returns_only_after_window_end():
    rows = forecast_rows("A", 100.0, [102.0, 101.0, 104.0], "2025-01-02")   # 02., 03., 06.01.
    future = future_returns(rows, "2025-01-03")
    assert list(future.index) == [pd.Timestamp("2025-01-06")]
    assert future["A"].iloc[0] == pytest.approx(np.log(104 / 101))


def test_future_returns_mixed_assets_and_weight_share():
    rows = pd.concat([forecast_rows("A", 100.0, [101.0, 102.0], "2025-01-02"),
                      forecast_rows("B", 50.0, [49.0, 50.0], "2025-01-03")])
    future = future_returns(rows, "2024-12-31")
    assert future.loc["2025-01-02", "B"] != future.loc["2025-01-02", "B"]    # NaN: B ohne Schritt
    weights = pd.Series({"A": 0.5, "B": 0.3, "C": 0.2})                      # C ohne Prognose
    port = portfolio_returns(future, weights)
    assert port.loc["2025-01-02"] == pytest.approx(0.5 * np.log(1.01))
    assert forecast_weight_share(weights, future) == pytest.approx(0.8)


def test_future_returns_without_forecasts_or_actual_price():
    assert future_returns(pd.DataFrame(), "2025-01-01").empty
    rows = forecast_rows("A", np.nan, [102.0, 103.0], "2025-01-02")
    future = future_returns(rows, "2024-12-31")
    assert np.isnan(future["A"].iloc[0]) and future["A"].iloc[1] == pytest.approx(np.log(103 / 102))


# --- Custom Weights (F-11.05, Q20d) ----------------------------------------------------------

CUSTOM_CASES = [
    # (gespeichert, Eingaben, Bestandteile)
    ({}, {"A": 0.5, "B": 0.5}, ["A", "B"]),
    ({"A": 0.5, "B": 0.5}, {"A": 0.5, "B": 0.5}, ["A", "B", "C"]),                 # neu mit 0
    ({"A": 0.4, "B": 0.3, "C": 0.3}, {"A": 0.4, "B": 0.3}, ["A", "B"]),            # C entfernt
    ({"A": 0.7, "B": 0.0, "C": 0.3}, {"A": 0.7, "C": 0.3}, ["A", "C"]),
    ({"A": 0.0, "B": 0.0}, {"A": 0.0}, ["A"]),                                     # alles 0
    ({"A": -0.5, "B": 0.2}, {"A": -0.5}, ["A"]),                                   # Summe ≤ 0
    ({"A": 0.5, "B": 0.5}, {"A": "x", "B": None}, ["A", "B"]),                     # ungültige Eingaben
    ({"A": 0.5}, {}, []),
]


@pytest.mark.parametrize("stored, inputs, constituents", CUSTOM_CASES)
def test_custom_weight_update_like_main(stored, inputs, constituents):
    ids = [{"type": "weight_input", "ticker": t} for t in inputs]
    expected = update_custom_weights_store(constituents, list(inputs.values()), ids, stored)
    assert update_custom_weights(stored, inputs, constituents) == pytest.approx(expected)


def test_custom_weight_check():
    assert check_custom_weights({"A": 0.6, "B": 0.4005}, ["A", "B"]).valid
    empty = check_custom_weights({}, ["A", "B"])
    assert empty.state == "empty" and not empty.valid
    invalid = check_custom_weights({"A": 0.6, "B": 0.6, "C": 0.5}, ["A", "B"])     # C nicht gewählt
    assert invalid.state == "invalid"
    assert invalid.total == pytest.approx(1.2) and invalid.deviation == pytest.approx(-0.2)
    assert list(invalid.weights.index) == ["A", "B"]
