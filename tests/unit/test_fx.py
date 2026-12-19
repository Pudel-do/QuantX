"""U-Tests AP 06: FX-Kurse und Fundamentaldaten in EUR (F-02.02, F-03.02, F-14.03).

Abweichungen A-03 (alle Kennzahlen, ffill zum Berichtsdatum) und A-10 (ohne Kurs
NaN, nie Faktor 1). Keine Regressionsreferenz (H-01): synthetische Fälle.
Kein Aufruf von Yahoo (MIGRATION_PLAN 6.4): `yf.download` ist gefälscht.
Ticker: Test-Ticker (Q20m).
"""

import logging

import numpy as np
import pandas as pd
import pytest

import core.finance_adapter as finance_adapter
from config.settings import FxSettings, validate_fx_config
from core.finance_adapter import FinanceAdapter
from core.fx import fx_ticker, rates_as_of
from pipeline.ingest_fx_rates import fx_plan, fx_start, to_fx_rows
from pipeline.process_fundamentals import to_base_currency
from tests.regression.reference import TEST_TICKERS

EXCEPTIONS = {"USD": "EUR=X", "GBp": "GBPEUR=X"}
FX = FxSettings(base_currency="EUR", currency_ticker=EXCEPTIONS)

# USD-Kurse Mo–Fr; Wochenende 2025-06-28/29 ohne Kurs
USD_RATES = pd.Series(
    [0.90, 0.91, 0.92, 0.93, 0.94],
    index=["2025-06-23", "2025-06-24", "2025-06-25", "2025-06-26", "2025-06-27"],
)


# --- Ticker-Regel und Zeitraum (Q18h) ------------------------------------------

def test_ticker_rule_and_exceptions():
    assert fx_ticker("CHF", "EUR", EXCEPTIONS) == "CHFEUR=X"  # Regel
    assert fx_ticker("JPY", "EUR", EXCEPTIONS) == "JPYEUR=X"
    assert fx_ticker("USD", "EUR", EXCEPTIONS) == "EUR=X"  # Ausnahme hat Vorrang
    assert fx_ticker("GBp", "EUR", EXCEPTIONS) == "GBPEUR=X"


def test_start_is_earliest_date_minus_seven_days():
    assert fx_start("2020-01-02") == "2019-12-26"
    assert fx_start("2024-03-01") == "2024-02-23"


def test_plan_covers_foreign_currencies_without_base():
    required = {"EUR": "2020-01-02", "USD": "2020-01-02", "CHF": "2021-06-30"}

    plan = fx_plan(required, FX)

    assert plan == {"CHF": ("CHFEUR=X", "2021-06-23"), "USD": ("EUR=X", "2019-12-26")}


def test_fx_rows_drop_missing_and_non_positive_rates():
    closes = pd.Series([0.9, np.nan, 0.0, -1.0, 0.95],
                       index=pd.DatetimeIndex(["2025-01-02", "2025-01-03", "2025-01-06",
                                               "2025-01-07", "2025-01-08"], name="Date"))

    rows = to_fx_rows("USD", closes)

    assert rows.columns.tolist() == ["currency", "date", "rate_to_base"]
    assert rows["date"].tolist() == ["2025-01-02", "2025-01-08"]
    assert rows["rate_to_base"].tolist() == [0.9, 0.95]
    assert set(rows["currency"]) == {"USD"}


# --- Kurs zum Stichtag (Q3c) -----------------------------------------------------

def test_rate_as_of_uses_same_day_or_last_rate_before():
    dates = ["2025-06-24", "2025-06-28", "2025-06-30", "2025-06-22"]

    rates = rates_as_of(dates, USD_RATES)

    np.testing.assert_allclose(rates[:3], [0.91, 0.94, 0.94])  # Tag selbst, Sa → Fr, Mo → Fr
    assert np.isnan(rates[3])  # vor dem ersten Kurs: NaN, nie 1


def test_rate_as_of_without_rates_is_nan():
    assert np.isnan(rates_as_of(["2025-06-24"], pd.Series(dtype=float))).all()
    assert np.isnan(rates_as_of(["2025-06-24"], pd.Series([np.nan], index=["2025-06-23"]))).all()


# --- Umrechnung der Fundamentaldaten (A-03, A-10) ----------------------------------

def raw_rows(rows):
    return pd.DataFrame(rows, columns=["asset_id", "report_date", "period", "measure",
                                       "value", "reported_currency"])


def test_all_measures_converted_at_report_date_with_ffill():
    raw = raw_rows([
        (1, "2025-06-29", "FY", "revenue", 1000, "USD"),         # Sonntag → Kurs vom Freitag
        (1, "2025-06-29", "FY", "netIncome", 250.5, "USD"),      # float wird ebenfalls umgerechnet
        (1, "2025-06-24", "FY", "totalAssets", -200, "USD"),
    ])

    eur = to_base_currency(raw, {"USD": USD_RATES}, "EUR")

    assert eur.columns.tolist() == ["asset_id", "report_date", "period", "measure", "value"]
    np.testing.assert_allclose(eur["value"], [1000 * 0.94, 250.5 * 0.94, -200 * 0.91])


def test_base_currency_values_unchanged():
    raw = raw_rows([(2, "2025-06-30", "FY", "revenue", 123.0, "EUR")])

    eur = to_base_currency(raw, {}, "EUR")

    assert eur["value"].tolist() == [123.0]


def test_currency_without_rates_stays_nan_never_factor_one(caplog):
    raw = raw_rows([
        (1, "2025-06-30", "FY", "revenue", 1000, "XXX"),
        (1, "2025-06-30", "FY", "ebitda", 500, "USD"),
    ])

    with caplog.at_level(logging.WARNING):
        eur = to_base_currency(raw, {"USD": USD_RATES}, "EUR")

    assert np.isnan(eur["value"].iloc[0])
    assert eur["value"].iloc[0] != 1000
    assert eur["value"].iloc[1] == pytest.approx(500 * 0.94)
    assert "No FX rates for XXX" in caplog.text


def test_no_rate_before_report_date_stays_nan(caplog):
    raw = raw_rows([(1, "2025-06-20", "FY", "revenue", 1000, "USD")])

    with caplog.at_level(logging.WARNING):
        eur = to_base_currency(raw, {"USD": USD_RATES}, "EUR")

    assert np.isnan(eur["value"].iloc[0])
    assert "on or before report date" in caplog.text


def test_missing_reported_currency_stays_nan(caplog):
    raw = raw_rows([(1, "2025-06-30", "FY", "revenue", 1000, None)])

    with caplog.at_level(logging.WARNING):
        eur = to_base_currency(raw, {"USD": USD_RATES}, "EUR")

    assert np.isnan(eur["value"].iloc[0])
    assert "without reported currency" in caplog.text


# --- Abruf (F-02.02) -----------------------------------------------------------------

@pytest.fixture
def fake_download(monkeypatch):
    calls = []

    def download(**kwargs):
        calls.append(kwargs)
        return fake_download.response

    monkeypatch.setattr(finance_adapter.yf, "download", download)
    fake_download.calls = calls
    return fake_download


def test_fx_history_returns_close_until_today(fake_download):
    idx = pd.DatetimeIndex(["2025-01-02", "2025-01-03"], name="Date")
    fake_download.response = pd.DataFrame({"Close": [0.96, 0.97], "Adj Close": [0.96, 0.97],
                                           "Open": [0.95, 0.96]}, index=idx)

    closes = FinanceAdapter("CHFEUR=X").get_fx_history("2024-12-26")

    assert closes.tolist() == [0.96, 0.97]
    call = fake_download.calls[0]
    assert call["tickers"] == "CHFEUR=X"
    assert call["start"] == "2024-12-26"
    assert call["end"] is None  # Ende = heute (Q18h)
    assert call["auto_adjust"] is False


@pytest.mark.parametrize("response", [pd.DataFrame(), None])
def test_fx_history_empty_response(fake_download, response):
    fake_download.response = response

    assert FinanceAdapter("XXXEUR=X").get_fx_history("2024-12-26").empty


# --- Konfiguration (G1) --------------------------------------------------------------

def test_versioned_fx_config_is_valid(settings):
    assert settings.fx.base_currency == "EUR"
    assert settings.fx.currency_ticker == {"USD": "EUR=X", "GBp": "GBPEUR=X"}


@pytest.mark.parametrize("config, fragment", [
    ({"currency_ticker": {}}, "base_currency: Pflichtschlüssel fehlt"),
    ({"base_currency": "EUR", "currency_ticker": {}, "extra": 1}, "extra: unbekannter Schlüssel"),
    ({"base_currency": "", "currency_ticker": {}}, "darf nicht leer sein"),
    ({"base_currency": "EUR", "currency_ticker": {"CHF": ""}}, "currency_ticker.CHF"),
    ({"base_currency": "EUR", "currency_ticker": {"CHF": 5}}, "currency_ticker.CHF"),
    ({"base_currency": "EUR", "currency_ticker": {"EUR": "EUR=X"}}, "Basiswährung"),
    ({"base_currency": "EUR", "currency_ticker": []}, "currency_ticker: erwartet object"),
    ([], "erwartet Objekt"),
])
def test_invalid_fx_config(config, fragment):
    errors = validate_fx_config(config)

    assert len(errors) == 1, errors
    assert fragment in errors[0], errors[0]
