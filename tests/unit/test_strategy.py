"""U-Tests AP 09: MA-Strategie (F-05.04, F-05.05; Q4, Q4b, Q18d, Q18g, A-07, A-09,
Entscheidungen J1, J2, J6). Synthetische Kurse."""

import numpy as np
import pandas as pd
import pytest

from core.metrics import total_return
from core.strategy import backtest, min_history, optimization_sample, optimize

SMA1 = (2, 3)
SMA2 = (5, 8)


def quotes(n=60, seed=1):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2024-01-01", periods=n).strftime("%Y-%m-%d")
    return pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.02, n))), index=idx)


def common_window_reference(q, sma1, sma2, max_long):
    """Einzelbewertung je Kombination auf dem gemeinsamen Fenster (Nachbau, A-09)."""
    bt = backtest(q.iloc[max_long - sma2:], sma1, sma2)
    return total_return(bt["returns"]), total_return(bt["strategy"]), bt.index[0], bt.index[-1]


def test_backtest_hand_example():
    q = pd.Series([10.0, 11.0, 12.0, 11.0, 10.0, 9.0], index=list("abcdef"))
    bt = backtest(q, 2, 3)
    # SMA2(3) ab c definiert; erste bewertete Rendite an d
    assert list(bt.index) == ["d", "e", "f"]
    # c: sma1 = 11.5 > sma2 = 11 → +1; d: 11.5 > 11.33 → +1; e: 10.5 < 11 → −1
    assert bt["position"].tolist() == [1, -1, -1]
    expected_strategy = [np.log(11 / 12), np.log(10 / 11), -np.log(9 / 10)]
    np.testing.assert_allclose(bt["strategy"], expected_strategy, atol=1e-15)
    np.testing.assert_allclose(bt["returns"], np.log(q / q.shift(1)).iloc[3:], atol=1e-15)


def test_min_history():
    assert min_history(range(180, 281, 10)) == 282


def test_too_short_series_gives_no_result():
    assert optimize(quotes(n=min_history(SMA2) - 1), SMA1, SMA2) is None
    assert optimize(quotes(n=min_history(SMA2)), SMA1, SMA2) is not None


def test_nan_quotes_do_not_count_towards_history():
    q = quotes(n=min_history(SMA2))
    q.iloc[3] = np.nan
    assert optimize(q, SMA1, SMA2) is None


def test_all_combinations_on_common_window():
    q = quotes()
    result = optimize(q, SMA1, SMA2)
    assert result.sample_start == q.index[max(SMA2)]
    assert result.sample_end == q.index[-1]
    assert result.market_return == pytest.approx(total_return(np.log(q / q.shift(1)).iloc[max(SMA2):]))


def test_matrix_equals_single_evaluation_per_combination():
    """Nachweis Regel 8: Optimum und Werte = Einzelbewertung je Kombination (1e-12)."""
    q = quotes(n=120, seed=5)
    sma1, sma2 = (2, 3, 4, 5), (8, 10, 12)
    results = {}
    for s1 in sma1:
        for s2 in sma2:
            market, strategy, start, end = common_window_reference(q, s1, s2, max(sma2))
            assert start == q.index[max(sma2)] and end == q.index[-1]
            results[(s1, s2)] = (market, strategy, strategy - market)
    best = max(results, key=lambda k: results[k][2])
    result = optimize(q, sma1, sma2)
    assert (result.sma_short_window, result.sma_long_window) == best
    assert result.market_return == pytest.approx(results[best][0], abs=1e-12)
    assert result.strategy_return == pytest.approx(results[best][1], abs=1e-12)
    assert result.outperformance == pytest.approx(results[best][2], abs=1e-12)


def test_returns_stored_as_simple_returns_outperformance_unchanged():
    """J1: Renditen als exp(Σr) − 1; Outperformance = Differenz der Bruttofaktoren wie `main`."""
    q = quotes(seed=3)
    result = optimize(q, SMA1, SMA2)
    bt =backtest(q.iloc[max(SMA2) - result.sma_long_window:], result.sma_short_window, result.sma_long_window)
    gross_market, gross_strategy = np.exp(bt["returns"].sum()), np.exp(bt["strategy"].sum())
    assert result.market_return == pytest.approx(gross_market - 1, abs=1e-12)
    assert result.outperformance == pytest.approx(gross_strategy - gross_market, abs=1e-12)


def test_tie_picks_first_combination_in_grid_order():
    """J2: steigende Kurse → Position überall +1 → Gleichstand; Gewinner = kleinste Fenster."""
    q = pd.Series(np.linspace(100, 200, 40))
    result = optimize(q, (4, 2, 3), (8, 6))
    assert (result.sma_short_window, result.sma_long_window) == (2, 6)
    assert result.outperformance == pytest.approx(0.0, abs=1e-12)


def test_optimization_sample_with_training():
    q = quotes(n=50)
    assert optimization_sample(q, False, 0.8) is q
    train = optimization_sample(q, True, 0.8)
    assert len(train) == 40
    assert train.index[-1] == q.index[39]


def test_min_history_applies_to_training_sample():
    q = quotes(n=12)  # 12 ≥ min_history(SMA2) = 10, aber 0.8 · 12 = 9 < 10
    assert optimize(optimization_sample(q, False, 0.8), SMA1, SMA2) is not None
    assert optimize(optimization_sample(q, True, 0.8), SMA1, SMA2) is None


def test_training_window_ends_with_training_sample():
    q = quotes(n=60)
    result = optimize(optimization_sample(q, True, 0.5), SMA1, SMA2)
    assert result.sample_end == q.index[29]
