"""U-Tests AP 08: Kennzahlenmodul (F-06.03–F-06.07, F-08.03; Q2, Q2a–c, Q7c, A-01,
Entscheidungen I1–I3). Handbeispiele und synthetische Daten."""

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    root_mean_squared_error,
)

from core.metrics import (
    TRADING_DAYS,
    annualized_return,
    annualized_vola,
    correlation,
    cumulate_returns,
    forecast_errors,
    sharpe_ratio,
    total_return,
)

RETS = pd.Series([0.01, -0.02, 0.03, np.nan, 0.005])
VALID = RETS.dropna().to_numpy()


def random_returns(seed=7, n=300, cols=("A", "B", "C")):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(rng.normal(0.0004, 0.012, size=(n, len(cols))), columns=list(cols))
    df.iloc[rng.choice(n, 30, replace=False), 0] = np.nan  # Lücken nur in A
    df.iloc[:5, 1] = np.nan
    return df


# --- Handbeispiele je Formel -------------------------------------------------------

def test_trading_days_constant():
    assert TRADING_DAYS == 252


def test_total_return_hand_example():
    assert total_return(RETS) == pytest.approx(np.exp(0.025) - 1, abs=1e-15)


def test_annualized_return_hand_example():
    assert annualized_return(RETS) == pytest.approx(0.025 / 4 * 252, abs=1e-15)


def test_annualized_vola_is_std_times_sqrt_252():
    expected = np.std(VALID, ddof=1) * np.sqrt(252)
    assert annualized_vola(RETS) == pytest.approx(expected, abs=1e-15)
    # Gegenbeispiel: die Altformel sqrt(std · 252) ergibt einen anderen Wert (A-01)
    assert annualized_vola(RETS) != pytest.approx(np.sqrt(np.std(VALID, ddof=1) * 252))


def test_sharpe_ratio_with_and_without_risk_free_rate():
    ann_ret, ann_vol = annualized_return(RETS), annualized_vola(RETS)
    assert sharpe_ratio(RETS) == pytest.approx(ann_ret / ann_vol, abs=1e-15)
    assert sharpe_ratio(RETS, risk_free_rate=0.02) == pytest.approx((ann_ret - 0.02) / ann_vol, abs=1e-15)


def test_sharpe_ratio_nan_without_volatility():
    assert np.isnan(sharpe_ratio(pd.Series([0.0, 0.0, 0.0])))
    assert np.isnan(sharpe_ratio(pd.Series([0.01])))  # eine Beobachtung → Vola NaN
    df = pd.DataFrame({"flat": [0.0, 0.0, 0.0], "move": [0.01, -0.01, 0.02]})
    result = sharpe_ratio(df)
    assert np.isnan(result["flat"])
    assert np.isfinite(result["move"])


def test_cumulate_returns_start_values_and_gap():
    rets = pd.Series([0.01, np.nan, 0.02])
    cum = cumulate_returns(rets)
    assert cum.iloc[0] == pytest.approx(1000 * np.exp(0.01), abs=1e-12)
    assert np.isnan(cum.iloc[1])  # Lücke bleibt sichtbar
    assert cum.iloc[2] == pytest.approx(1000 * np.exp(0.03), abs=1e-12)  # Summe läuft weiter
    assert cumulate_returns(rets, start=1).iloc[2] == pytest.approx(np.exp(0.03), abs=1e-15)


# --- I1: keine gültige Beobachtung → NaN ---------------------------------------------

@pytest.mark.parametrize("func", [total_return, annualized_return, annualized_vola, sharpe_ratio])
def test_empty_or_all_nan_input_gives_nan(func):
    assert np.isnan(func(pd.Series([], dtype=float)))
    assert np.isnan(func(pd.Series([np.nan, np.nan])))


def test_all_nan_column_gives_nan_in_dataframe():
    df = pd.DataFrame({"A": [0.01, 0.02], "B": [np.nan, np.nan]})
    assert np.isnan(total_return(df)["B"])
    assert total_return(df)["A"] == pytest.approx(np.exp(0.03) - 1)


# --- Nachweis Regel 8: DataFrame-Aufruf = Einzelberechnung je Spalte -----------------

@pytest.mark.parametrize("func", [total_return, annualized_return, annualized_vola, sharpe_ratio])
def test_dataframe_equals_per_column_dropna(func):
    df = random_returns()
    together = func(df)
    for col in df.columns:
        assert together[col] == pytest.approx(func(df[col].dropna()), abs=1e-12)


def test_cumulate_dataframe_equals_per_column():
    df = random_returns()
    together = cumulate_returns(df)
    for col in df.columns:
        pd.testing.assert_series_equal(together[col], cumulate_returns(df[col]), atol=1e-12, rtol=0)


# --- Korrelation paarweise ------------------------------------------------------------

def test_correlation_pairwise_over_gaps():
    df = random_returns()
    corr = correlation(df)
    assert np.diag(corr) == pytest.approx(1.0)
    for a in df.columns:
        for b in df.columns.drop(a):
            pair = df[[a, b]].dropna()
            expected = np.corrcoef(pair[a], pair[b])[0, 1]
            assert corr.loc[a, b] == pytest.approx(expected, abs=1e-12)


def test_correlation_does_not_fill_gaps():
    df = pd.DataFrame({"A": [0.01, np.nan, 0.03, -0.01], "B": [0.02, 0.5, 0.01, -0.02]})
    filled = df.ffill().corr().loc["A", "B"]
    assert correlation(df).loc["A", "B"] != pytest.approx(filled)


# --- Fehlermaße ------------------------------------------------------------------------

def test_forecast_errors_hand_example():
    result = forecast_errors([100.0, 200.0], [110.0, 190.0])
    assert result["rmse"] == pytest.approx(10.0)
    assert result["mae"] == pytest.approx(10.0)
    assert result["mape"] == pytest.approx((0.1 + 0.05) / 2)  # Anteil, nicht in %
    assert result["n_obs"] == 2


def test_forecast_errors_match_sklearn():
    rng = np.random.default_rng(3)
    actual = rng.uniform(50, 150, 200)
    predicted = actual + rng.normal(0, 5, 200)
    result = forecast_errors(actual, predicted)
    assert result["rmse"] == pytest.approx(root_mean_squared_error(actual, predicted), abs=1e-12)
    assert result["mae"] == pytest.approx(mean_absolute_error(actual, predicted), abs=1e-12)
    assert result["mape"] == pytest.approx(mean_absolute_percentage_error(actual, predicted), abs=1e-12)


def test_forecast_errors_skip_nan_pairs():
    actual = np.array([100.0, np.nan, 120.0, 130.0])
    predicted = np.array([101.0, 105.0, np.nan, 128.0])
    result = forecast_errors(actual, predicted)
    expected = forecast_errors([100.0, 130.0], [101.0, 128.0])
    pd.testing.assert_series_equal(result, expected)
    assert result["n_obs"] == 2


def test_forecast_errors_column_wise():
    actual = pd.Series([100.0, 110.0, 120.0])
    predicted = pd.DataFrame({"m1": [101.0, 109.0, 121.0], "m2": [90.0, np.nan, 130.0]})
    result = forecast_errors(actual, predicted)
    assert list(result.index) == ["m1", "m2"]
    pd.testing.assert_series_equal(result.loc["m1"], forecast_errors(actual, predicted["m1"]),
                                   check_names=False)
    assert result.loc["m2", "n_obs"] == 2
    assert result.loc["m2", "mae"] == pytest.approx(10.0)


def test_forecast_errors_without_valid_pair_gives_nan():
    result = forecast_errors([np.nan, 1.0], [2.0, np.nan])
    assert result["n_obs"] == 0
    assert np.isnan(result[["rmse", "mae", "mape"]]).all()


def test_forecast_errors_shape_mismatch_raises():
    with pytest.raises(ValueError):
        forecast_errors(np.ones((3, 2)), np.ones((3, 3)))
