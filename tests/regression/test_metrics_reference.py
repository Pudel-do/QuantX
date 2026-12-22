"""R-Tests AP 08: Kennzahlen gegen die Altformeln aus `main` @ d9fe228.

Eingabe: `data/raw/stock_returns.csv` (tägliche Log-Renditen aus `main`, Werktagsraster),
nur die Test-Ticker (Q20m). Referenz: eingefrorene Kopien in
`tests/regression/legacy/utils_metrics.py` (Kap. 6.3), angewendet wie im Dashboard von
`main` je Asset nach `dropna()` (`main:core/dashboard_adapter.py:596-600`).

- F-06.03 Gesamt- und ann. Rendite: gleich der Altformel.
- F-06.06 Kumulierung: gleich der Altformel (Startwert 1000).
- F-06.04 Vola: gegen die korrigierte Formel std · sqrt(252) (A-01); die Altformel
  weicht ab und ist nur Gegenbeispiel.
- F-06.07 Korrelation: gleich dem Aufruf in `main` (`returns_filtered.corr()`).
"""

import numpy as np
import pandas as pd
import pytest

from core.metrics import (
    annualized_return,
    annualized_vola,
    correlation,
    cumulate_returns,
    total_return,
)
from tests.regression.legacy import utils_metrics as legacy
from tests.regression.reference import REGRESSION_TICKERS, load_reference, select_tickers

pytestmark = pytest.mark.regression

ATOL = 1e-12


@pytest.fixture(scope="module")
def returns():
    return select_tickers(load_reference("data/raw/stock_returns.csv"), REGRESSION_TICKERS)


@pytest.mark.parametrize("ticker", REGRESSION_TICKERS)
def test_total_and_annualized_return_match_main(returns, ticker):
    values = returns[ticker].dropna()
    assert len(values) > 100
    assert total_return(returns[ticker]) == pytest.approx(legacy.calc_total_return(values), abs=ATOL)
    assert annualized_return(returns[ticker]) == pytest.approx(
        legacy.calc_annualized_mean_return(values), abs=ATOL)


def test_dataframe_call_matches_main_per_asset(returns):
    together_total = total_return(returns)
    together_ann = annualized_return(returns)
    for ticker in REGRESSION_TICKERS:
        values = returns[ticker].dropna()
        assert together_total[ticker] == pytest.approx(legacy.calc_total_return(values), abs=ATOL)
        assert together_ann[ticker] == pytest.approx(legacy.calc_annualized_mean_return(values), abs=ATOL)


@pytest.mark.parametrize("ticker", REGRESSION_TICKERS)
def test_vola_uses_corrected_formula(returns, ticker):
    values = returns[ticker].dropna()
    corrected = values.std() * np.sqrt(252)
    assert annualized_vola(returns[ticker]) == pytest.approx(corrected, abs=ATOL)
    assert abs(annualized_vola(returns[ticker]) - legacy.calc_annualized_vola(values)) > 1e-3


def test_cumulate_returns_match_main(returns):
    pd.testing.assert_frame_equal(cumulate_returns(returns), legacy.cumulate_returns(returns),
                                  atol=ATOL, rtol=0)


def test_correlation_matches_main(returns):
    pd.testing.assert_frame_equal(correlation(returns), returns.corr(), atol=ATOL, rtol=0)
