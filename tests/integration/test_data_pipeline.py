"""I-Tests: Datenpipeline als protokollierter, idempotenter Lauf (F-X.03, F-X.04, F-13.03).

Kein Aufruf von Yahoo (MIGRATION_PLAN 6.4): `FinanceAdapter` ist gefälscht.
Ticker: Test-Ticker (Q20m).
"""

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import text

from config.settings import build_settings
from tests.regression.reference import TEST_TICKERS

TABLES = ["assets", "raw_prices", "price_features", "return_features"]


def fake_prices(ticker, n=180):
    """Deterministische Kurse je Ticker im Format von `FinanceAdapter.get_trade_data`."""
    rng = np.random.default_rng(sum(map(ord, ticker)))
    idx = pd.bdate_range("2024-01-01", periods=n, name="Date")
    close = 50 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    return pd.DataFrame({
        "Adj Close": close, "Close": close * 1.01, "High": close * 1.02,
        "Low": close * 0.98, "Open": close, "Volume": rng.integers(1_000, 5_000, n),
    }, index=idx)


class FakeFinanceAdapter:
    failing: set = set()
    empty: set = set()

    def __init__(self, tick):
        self.tick = tick

    def get_stock_infos(self):
        return {"longName": f"{self.tick} long", "shortName": f"{self.tick} short", "currency": "EUR", "quoteType": "ETF"}

    def get_trade_data(self, start):
        if self.tick in self.failing:
            raise ConnectionError("Abruf fehlgeschlagen")
        if self.tick in self.empty:
            return pd.DataFrame()
        return fake_prices(self.tick)


@pytest.fixture
def fake_sources(monkeypatch):
    import pipeline.ingest_assets
    import pipeline.ingest_raw_prices

    FakeFinanceAdapter.failing, FakeFinanceAdapter.empty = set(), set()
    monkeypatch.setattr(pipeline.ingest_assets, "FinanceAdapter", FakeFinanceAdapter)
    monkeypatch.setattr(pipeline.ingest_raw_prices, "FinanceAdapter", FakeFinanceAdapter)
    return FakeFinanceAdapter


@pytest.fixture
def test_settings(template_params, constants):
    template_params["universe"]["ticker"] = list(TEST_TICKERS[:2])
    template_params["universe"]["benchmark_tick"] = TEST_TICKERS[2]
    template_params["universe"]["forecast_ticker"] = [TEST_TICKERS[0]]
    return build_settings(template_params, constants)


def snapshot(engine):
    return {t: pd.read_sql(f"SELECT * FROM {t} ORDER BY 1, 2", engine) for t in TABLES}


def runs(engine):
    return pd.read_sql("SELECT * FROM pipeline_runs ORDER BY run_id", engine)


def test_two_runs_are_idempotent(test_db, fake_sources, test_settings):
    from run_pipeline import run_data_pipeline

    r1 = run_data_pipeline(test_settings)
    first = snapshot(test_db)
    r2 = run_data_pipeline(test_settings)
    second = snapshot(test_db)

    assert len(first["raw_prices"]) == 3 * 180
    assert len(first["price_features"]) == 3 * 180
    for table in TABLES:
        pd.testing.assert_frame_equal(first[table], second[table], obj=table)

    log = runs(test_db)
    assert log["run_id"].tolist() == [r1, r2]
    assert log["status"].tolist() == ["success", "success"]
    assert log["pipeline"].unique().tolist() == ["data"]
    assert log["finished_at"].notna().all()


def test_retroactive_adjustment_is_updated(test_db, fake_sources, test_settings, monkeypatch):
    from run_pipeline import run_data_pipeline

    run_data_pipeline(test_settings)
    adjusted = lambda self, start: fake_prices(self.tick).assign(**{"Adj Close": lambda d: d["Adj Close"] * 0.9})
    monkeypatch.setattr(FakeFinanceAdapter, "get_trade_data", adjusted)
    run_data_pipeline(test_settings)

    expected = fake_prices(TEST_TICKERS[0])["Adj Close"].to_numpy() * 0.9
    raw = pd.read_sql("SELECT adj_close FROM raw_prices WHERE asset_id = 1 ORDER BY date", test_db)
    feat = pd.read_sql("SELECT price FROM price_features WHERE asset_id = 1 ORDER BY date", test_db)
    np.testing.assert_allclose(raw["adj_close"], expected)
    np.testing.assert_allclose(feat["price"], expected)


def test_step_failure_marks_run_failed(test_db, test_settings):
    from run_pipeline import run_data_pipeline

    def broken(settings):
        raise RuntimeError("Schritt kaputt")

    with pytest.raises(RuntimeError, match="Schritt kaputt"):
        run_data_pipeline(test_settings, steps=[("BROKEN", broken)])
    row = runs(test_db).iloc[-1]
    assert row["status"] == "failed" and row["finished_at"] is not None


def test_raw_prices_stored_in_original_currency(test_db, fake_sources, test_settings, monkeypatch):
    """AP 04 (F-02.01, F-03.01, Q3): ein USD-Asset wird ohne Umrechnung gespeichert."""
    from run_pipeline import run_data_pipeline

    usd_info = lambda self: {"longName": "x", "shortName": "x", "currency": "USD", "quoteType": "ETF"}
    monkeypatch.setattr(FakeFinanceAdapter, "get_stock_infos", usd_info)
    run_data_pipeline(test_settings)

    expected = fake_prices(TEST_TICKERS[0])
    stored = pd.read_sql(
        "SELECT a.currency, r.date, r.open, r.high, r.low, r.close, r.adj_close, r.volume "
        "FROM raw_prices r JOIN assets a USING (asset_id) WHERE a.ticker = :t ORDER BY r.date",
        test_db, params={"t": TEST_TICKERS[0]},
    )
    assert stored["currency"].unique().tolist() == ["USD"]
    assert stored["date"].tolist() == expected.index.strftime("%Y-%m-%d").tolist()
    for col, yf_col in [("open", "Open"), ("high", "High"), ("low", "Low"),
                        ("close", "Close"), ("adj_close", "Adj Close"), ("volume", "Volume")]:
        np.testing.assert_allclose(stored[col], expected[yf_col], err_msg=col)


def test_missing_asset_data_does_not_abort(test_db, fake_sources, test_settings, caplog):
    from run_pipeline import run_data_pipeline

    fake_sources.failing = {TEST_TICKERS[0]}
    fake_sources.empty = {TEST_TICKERS[1]}
    run_data_pipeline(test_settings)

    assert runs(test_db)["status"].tolist() == ["success"]
    loaded = pd.read_sql(
        "SELECT DISTINCT a.ticker FROM price_features p JOIN assets a USING (asset_id)", test_db
    )["ticker"].tolist()
    assert loaded == [TEST_TICKERS[2]]
    assert f"Price download failed for {TEST_TICKERS[0]}" in caplog.text
    assert f"No price data for {TEST_TICKERS[1]}" in caplog.text
    assert "No raw prices for asset_id" in caplog.text
