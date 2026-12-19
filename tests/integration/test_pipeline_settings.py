"""I-Tests: Die bestehenden Pipeline-Schritte lesen ihre Werte aus dem
Settings-Objekt (AP 01). Kein Aufruf von Yahoo (Kap. 6.4): `FinanceAdapter`
wird durch eine Fälschung ersetzt. Ticker: Test-Ticker (MIGRATION_PLAN 6.4)."""

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import text

from tests.regression.reference import TEST_TICKERS


class FakeFinanceAdapter:
    def __init__(self, tick):
        self.tick = tick

    def get_stock_infos(self):
        return {"longName": f"{self.tick} long", "shortName": f"{self.tick} short", "currency": "EUR", "quoteType": "ETF"}


@pytest.fixture
def settings_two_tickers(template_params, constants):
    from config.settings import build_settings

    template_params["universe"]["ticker"] = list(TEST_TICKERS[:2])
    template_params["universe"]["benchmark_tick"] = TEST_TICKERS[2]
    template_params["universe"]["forecast_ticker"] = [TEST_TICKERS[0]]
    return build_settings(template_params, constants)


def test_ingest_assets_uses_settings(test_db, settings_two_tickers, monkeypatch):
    import pipeline.ingest_assets
    from pipeline import ingest_assets

    monkeypatch.setattr(pipeline.ingest_assets, "FinanceAdapter", FakeFinanceAdapter)
    ingest_assets.run(settings_two_tickers)

    with test_db.connect() as conn:
        rows = conn.execute(text("SELECT ticker, benchmark_flag FROM assets ORDER BY ticker")).fetchall()
    assert {r[0] for r in rows} == set(TEST_TICKERS)
    assert [r[0] for r in rows if r[1]] == [TEST_TICKERS[2]]
    assert settings_two_tickers.universe.ticker == TEST_TICKERS[:2]  # Konfiguration unverändert


def test_process_prices_uses_indicator_settings(test_db, settings):
    from pipeline import process_prices

    n = 200
    dates = pd.bdate_range("2024-01-01", periods=n).strftime("%Y-%m-%d")
    rng = np.random.default_rng(0)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    with test_db.begin() as conn:
        conn.execute(text("INSERT INTO assets (ticker, currency) VALUES (:t, 'EUR')"), {"t": TEST_TICKERS[0]})
        conn.execute(
            text("INSERT INTO raw_prices (asset_id, date, high, low, adj_close, volume) "
                 "VALUES (1, :d, :h, :l, :c, 1000)"),
            [{"d": d, "h": c * 1.01, "l": c * 0.99, "c": c} for d, c in zip(dates, close)],
        )

    process_prices.run(settings)

    df = pd.read_sql("SELECT * FROM price_features ORDER BY date", test_db)
    assert len(df) == n
    ma_long = settings.indicators.ma_long
    expected_sma = pd.Series(close).rolling(ma_long).mean()
    assert df["sma_long"].isna().sum() == ma_long - 1
    np.testing.assert_allclose(df["sma_long"].iloc[ma_long - 1:], expected_sma.iloc[ma_long - 1:])
    rets = pd.read_sql("SELECT * FROM return_features", test_db)
    assert len(rets) == n
