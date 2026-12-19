"""I-Tests AP 06: `fx_rates` und `fundamentals` auf der Test-DB (F-02.02, F-03.02, F-14.03).

Kein Aufruf von Yahoo (MIGRATION_PLAN 6.4): `FinanceAdapter` ist gefälscht.
Ticker: Test-Ticker (Q20m); Währungen synthetisch (H-01).
"""

import logging

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import text

from db.repositories.fx_rates import FxRateRepository
from pipeline import ingest_fx_rates, process_fundamentals
from tests.regression.reference import TEST_TICKERS


def fake_closes(start, rate):
    idx = pd.bdate_range(pd.Timestamp(start), "2025-07-04", name="Date")
    return pd.Series(rate, index=idx, name="Close")


class FakeFxAdapter:
    rates = {"EUR=X": 0.9, "CHFEUR=X": 1.05}
    failing: set = set()
    requests: list = []

    def __init__(self, tick):
        self.tick = tick

    def get_fx_history(self, start):
        FakeFxAdapter.requests.append((self.tick, start))
        if self.tick in self.failing:
            raise ConnectionError("Abruf fehlgeschlagen")
        if self.tick not in self.rates:
            return pd.Series(dtype=float)  # wie Yahoo bei unbekanntem Ticker (Testabruf: 404)
        return fake_closes(start, self.rates[self.tick])


@pytest.fixture
def fake_fx(monkeypatch):
    FakeFxAdapter.failing, FakeFxAdapter.requests = set(), []
    FakeFxAdapter.rates = {"EUR=X": 0.9, "CHFEUR=X": 1.05}
    monkeypatch.setattr(ingest_fx_rates, "FinanceAdapter", FakeFxAdapter)
    return FakeFxAdapter


@pytest.fixture
def db_with_data(test_db):
    """Drei Assets: EUR, USD (Kurse ab 2020-01-02), ohne Währung; Fundamentaldaten in USD, CHF, JPY."""
    t0, t1, t2 = TEST_TICKERS
    with test_db.begin() as conn:
        conn.execute(text(
            "INSERT INTO assets (asset_id, ticker, currency) VALUES "
            f"(1, '{t0}', 'EUR'), (2, '{t1}', 'USD'), (3, '{t2}', NULL)"
        ))
        conn.execute(text(
            "INSERT INTO raw_prices (asset_id, date, adj_close) VALUES "
            "(1, '2019-06-03', 10), (2, '2020-01-02', 20), (2, '2020-01-03', 21), (3, '2018-01-02', 5)"
        ))
        conn.execute(text(
            "INSERT INTO fundamentals_raw (asset_id, report_date, period, measure, value, reported_currency) VALUES "
            "(2, '2019-06-30', 'FY', 'revenue', 1000, 'USD'),"
            "(2, '2024-06-30', 'FY', 'revenue', 2000, 'USD'),"
            "(1, '2024-12-31', 'FY', 'revenue', 300, 'CHF'),"
            "(1, '2024-12-31', 'FY', 'ebitda', 50, 'EUR'),"
            "(1, '2024-12-31', 'FY', 'netIncome', 70, 'JPY')"
        ))
    return test_db


def test_required_currencies_from_prices_and_fundamentals(db_with_data):
    # USD: frühestes Datum aus den Fundamentaldaten (vor den Kursen); Asset ohne Währung zählt nicht
    assert FxRateRepository().required_currencies() == {
        "CHF": "2024-12-31", "EUR": "2019-06-03", "JPY": "2024-12-31", "USD": "2019-06-30"}


def test_ingest_fx_rates(db_with_data, fake_fx, settings, caplog):
    with caplog.at_level(logging.INFO):
        ingest_fx_rates.run(settings)

    # Basiswährung wird nie angefragt; Start = frühestes Datum − 7 Tage; Regel und Ausnahme
    assert sorted(fake_fx.requests) == [
        ("CHFEUR=X", "2024-12-24"), ("EUR=X", "2019-06-23"), ("JPYEUR=X", "2024-12-24")]
    stored = pd.read_sql("SELECT currency, MIN(date) AS first, COUNT(*) AS n, "
                         "MIN(rate_to_base) AS rate FROM fx_rates GROUP BY currency", db_with_data)
    assert stored["currency"].tolist() == ["CHF", "USD"]  # JPY ohne Kurs → keine Zeile
    assert stored["first"].tolist() == ["2024-12-24", "2019-06-24"]
    assert stored["rate"].tolist() == [1.05, 0.9]
    assert "No FX rates for JPY (JPYEUR=X)" in caplog.text
    assert f"Assets without currency, no FX rates requested: {TEST_TICKERS[2]}" in caplog.text
    assert "FX rates loaded for 2 of 3 currencies" in caplog.text

    # Zweiter Lauf: Upsert ohne Kopien, geänderter Kurs wird übernommen
    n_before = pd.read_sql("SELECT COUNT(*) AS n FROM fx_rates", db_with_data)["n"][0]
    fake_fx.rates = {**fake_fx.rates, "EUR=X": 0.8}
    ingest_fx_rates.run(settings)
    usd = pd.read_sql("SELECT DISTINCT rate_to_base FROM fx_rates WHERE currency = 'USD'", db_with_data)
    assert usd["rate_to_base"].tolist() == [0.8]
    assert pd.read_sql("SELECT COUNT(*) AS n FROM fx_rates", db_with_data)["n"][0] == n_before


def test_failed_fx_download_does_not_abort(db_with_data, fake_fx, settings, caplog):
    fake_fx.failing = {"EUR=X"}

    ingest_fx_rates.run(settings)

    assert "FX download failed for USD (EUR=X)" in caplog.text
    assert pd.read_sql("SELECT DISTINCT currency FROM fx_rates", db_with_data)["currency"].tolist() == ["CHF"]


def test_process_fundamentals_in_eur(db_with_data, fake_fx, settings):
    ingest_fx_rates.run(settings)
    with db_with_data.begin() as conn:  # veraltete Zeile wird beim Ersetzen je Asset entfernt
        conn.execute(text("INSERT INTO fundamentals (asset_id, report_date, period, measure, value) "
                          "VALUES (2, '2000-12-31', 'FY', 'revenue', 1)"))

    process_fundamentals.run(settings)

    eur = pd.read_sql("SELECT asset_id, report_date, measure, value FROM fundamentals "
                      "ORDER BY asset_id, report_date, measure", db_with_data)
    values = {(r.asset_id, r.report_date, r.measure): r.value for r in eur.itertuples()}
    assert set(values) == {(1, "2024-12-31", "ebitda"), (1, "2024-12-31", "netIncome"),
                           (1, "2024-12-31", "revenue"), (2, "2019-06-30", "revenue"),
                           (2, "2024-06-30", "revenue")}
    assert values[(1, "2024-12-31", "ebitda")] == 50  # EUR unverändert
    assert values[(1, "2024-12-31", "revenue")] == pytest.approx(300 * 1.05)  # CHF
    assert np.isnan(values[(1, "2024-12-31", "netIncome")])  # JPY ohne Kurs → NULL, nie Faktor 1
    assert values[(2, "2019-06-30", "revenue")] == pytest.approx(1000 * 0.9)  # So → Kurs vom Fr
    assert values[(2, "2024-06-30", "revenue")] == pytest.approx(2000 * 0.9)

    process_fundamentals.run(settings)  # idempotent
    pd.testing.assert_frame_equal(eur, pd.read_sql(
        "SELECT asset_id, report_date, measure, value FROM fundamentals "
        "ORDER BY asset_id, report_date, measure", db_with_data))
