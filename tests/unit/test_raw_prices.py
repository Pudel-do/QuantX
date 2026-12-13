"""U-Tests AP 04: Kursabruf in Originalwährung (F-02.01) und Rohpreis-Repository (F-03.01).

Kein Aufruf von Yahoo (MIGRATION_PLAN 6.4): `yf.download` und `yf.Ticker` sind gefälscht.
Ticker: Test-Ticker (Q20m).
"""

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import text

import core.finance_adapter as finance_adapter
from core.finance_adapter import FinanceAdapter
from db.repositories.prices import PriceRepository
from pipeline.ingest_raw_prices import fetch_prices, to_raw_prices
from tests.regression.reference import TEST_TICKERS

TICKER = TEST_TICKERS[0]


def usd_quotes():
    """Antwort von `yf.download` für einen Ticker (einstufige Spalten), Werte in USD."""
    idx = pd.DatetimeIndex(["2024-03-01", "2024-03-04", "2024-03-05"], name="Date")
    close = np.array([100.0, 101.5, 99.25])
    return pd.DataFrame({
        "Adj Close": close * 0.99, "Close": close, "High": close + 1, "Low": close - 1,
        "Open": close - 0.5, "Volume": [1_000, 2_000, 0],
    }, index=idx)


@pytest.fixture
def fake_yahoo(monkeypatch):
    """Fälscht `yf.download`; jeder Aufruf von `yf.Ticker` (`.info`) lässt den Test fehlschlagen."""
    calls = []

    def download(**kwargs):
        calls.append(kwargs)
        return fake_yahoo.response.copy()

    def no_ticker(*args, **kwargs):
        raise AssertionError("yf.Ticker darf beim Kursabruf nicht aufgerufen werden")

    monkeypatch.setattr(finance_adapter.yf, "download", download)
    monkeypatch.setattr(finance_adapter.yf, "Ticker", no_ticker)
    fake_yahoo.response = usd_quotes()
    fake_yahoo.calls = calls
    return fake_yahoo


def test_trade_data_stays_in_original_currency(fake_yahoo):
    quotes = FinanceAdapter(TICKER).get_trade_data("2024-01-01")

    pd.testing.assert_frame_equal(quotes, usd_quotes())  # keine Umrechnung, kein .info


def test_trade_data_single_ticker_request(fake_yahoo):
    FinanceAdapter(TICKER).get_trade_data("2024-01-01")

    assert len(fake_yahoo.calls) == 1
    call = fake_yahoo.calls[0]
    assert call["tickers"] == TICKER
    assert call["start"] == "2024-01-01"
    assert call["auto_adjust"] is False
    assert call["multi_level_index"] is False
    # Ende wie bisher: Werktag nach dem letzten Werktag (exklusiv)
    last_bday = pd.Timestamp(finance_adapter.get_last_business_day())
    assert call["end"] == last_bday + pd.offsets.BDay(1)


@pytest.mark.parametrize("response", [pd.DataFrame(), None])
def test_empty_download_returns_empty_frame(fake_yahoo, monkeypatch, response):
    monkeypatch.setattr(finance_adapter.yf, "download", lambda **kwargs: response)
    quotes = FinanceAdapter(TICKER).get_trade_data("2024-01-01")

    assert isinstance(quotes, pd.DataFrame) and quotes.empty


def test_fetch_prices_logs_missing_data(fake_yahoo, caplog):
    fake_yahoo.response = pd.DataFrame()

    assert fetch_prices(TICKER, "2024-01-01") is None
    assert f"No price data for {TICKER}" in caplog.text


def test_fetch_prices_logs_download_error(monkeypatch, caplog):
    def broken(**kwargs):
        raise ConnectionError("Yahoo nicht erreichbar")

    monkeypatch.setattr(finance_adapter.yf, "download", broken)

    assert fetch_prices(TICKER, "2024-01-01") is None
    assert f"Price download failed for {TICKER}" in caplog.text
    assert "Yahoo nicht erreichbar" in caplog.text


def test_to_raw_prices_maps_columns_unchanged():
    rows = to_raw_prices(usd_quotes(), asset_id=7)

    assert rows.columns.tolist() == ["asset_id", "date", "high", "low", "open", "close", "adj_close", "volume"]
    assert rows["date"].tolist() == ["2024-03-01", "2024-03-04", "2024-03-05"]
    assert (rows["asset_id"] == 7).all()
    np.testing.assert_array_equal(rows["close"], usd_quotes()["Close"])
    np.testing.assert_array_equal(rows["adj_close"], usd_quotes()["Adj Close"])
    assert rows["volume"].tolist() == [1_000, 2_000, 0]  # volume = 0 ist gültig (Q18b)


@pytest.fixture
def db_with_assets(test_db):
    with test_db.begin() as conn:
        for t in TEST_TICKERS:
            conn.execute(text("INSERT INTO assets (ticker) VALUES (:t)"), {"t": t})
    return test_db


def test_repository_upsert_updates_adjusted_values(db_with_assets):
    repo = PriceRepository()
    first = to_raw_prices(usd_quotes(), asset_id=1)
    other = to_raw_prices(usd_quotes(), asset_id=2)
    assert repo.upsert_raw(first) == 3
    repo.upsert_raw(other)

    adjusted = first.assign(adj_close=first["adj_close"] * 0.9)
    repo.upsert_raw(adjusted)

    df = pd.read_sql("SELECT asset_id, adj_close FROM raw_prices ORDER BY asset_id, date", db_with_assets)
    np.testing.assert_allclose(df.loc[df["asset_id"] == 1, "adj_close"], adjusted["adj_close"])
    np.testing.assert_allclose(df.loc[df["asset_id"] == 2, "adj_close"], other["adj_close"])  # unberührt
    assert len(df) == 6
