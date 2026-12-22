"""R-Test AP 10: Modelldaten gegen `main` @ d9fe228 (F-07.01; H-02, A-04, L6).

Eingabe: `features/daily_trading_data.pkl` mit dem Kurs aus `main` (`with_main_quotes`, H-04;
Test-Ticker, Q20m, oder alle mit `QUANTX_REGRESSION_ALL=1`) → `process_prices.process_asset`
(EUR, Parameter wie `main`) → `price_features`/`return_features` der Test-DB →
`PriceRepository.read_model_data` → `base_model.model_frame`.
Referenz: `data/processed/model_data.pkl` (Spalten `QUOTE`, `RSI`, `MACD`, `ATR`, `OBV`,
`RETURN_VOLATILITY`, Start `model_start` = 2020-01-01, nach `dropna` über alle Indikatoren).

Verglichen wird auf den Tagen der Referenz, also nach der Vorlaufphase (A-04). Neu werden nur
Zeilen mit NaN in den gewählten Spalten verworfen (L6); die Referenztage sind deshalb eine
Teilmenge der neuen Tage.
"""

import pandas as pd
import pytest
from sqlalchemy import text

from core.base_model import model_frame
from core.model_configs import make_definition
from db.repositories.prices import PriceRepository
from misc.schema_utils import replace_for_asset
from pipeline.process_prices import process_asset
from tests.regression.reference import (REGRESSION_TICKERS, load_reference, select_tickers,
                                        with_main_quotes)
from tests.regression.test_process_prices_reference import SETTINGS, to_raw

pytestmark = pytest.mark.regression

FEATURES = ["rsi", "atr", "obv", "macd"]
MAIN_COLUMNS = {"rsi": "RSI", "atr": "ATR", "obv": "OBV", "macd": "MACD", "adj_close": "QUOTE"}


@pytest.fixture
def model_data_db(test_db):
    trading = with_main_quotes(
        select_tickers(load_reference("features/daily_trading_data.pkl"), REGRESSION_TICKERS))
    for asset_id, ticker in enumerate(REGRESSION_TICKERS, start=1):
        with test_db.begin() as conn:
            conn.execute(text("INSERT INTO assets (asset_id, ticker) VALUES (:a, :t)"),
                         {"a": asset_id, "t": ticker})
        raw = to_raw(trading[ticker]).assign(asset_id=asset_id)
        prices, returns, _ = process_asset(raw, "EUR", SETTINGS, rates={})
        replace_for_asset("price_features", asset_id, prices)
        replace_for_asset("return_features", asset_id, returns)
    return test_db


def test_model_data_matches_main_after_warmup(model_data_db, template_params):
    reference = select_tickers(load_reference("data/processed/model_data.pkl"), REGRESSION_TICKERS)
    config = make_definition("default", {**template_params["forecast"]["defaults"],
                                         "features": FEATURES, "target_column": "adj_close"})
    repo = PriceRepository()
    for asset_id, ticker in enumerate(REGRESSION_TICKERS, start=1):
        raw = repo.read_model_data(asset_id, config.columns, "2020-01-01")
        frame, dropped = model_frame(raw, config)
        assert list(frame.columns) == FEATURES + ["adj_close"]
        assert 0 < dropped < 40  # nur Vorlauf der Indikatoren

        ref = reference[ticker]
        assert ref.index.isin(frame.index).all(), ticker
        ours = frame.loc[ref.index]
        for col, ref_col in MAIN_COLUMNS.items():
            pd.testing.assert_series_equal(ours[col], ref[ref_col], check_names=False,
                                           check_freq=False, atol=1e-9, rtol=0, obj=f"{ticker}.{col}")
