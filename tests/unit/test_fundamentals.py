"""U-Tests AP 05: Fundamentaldaten roh (F-14.01, F-14.02; Q10a–d, Q17e).

Kein Aufruf von FMP (MIGRATION_PLAN 6.4): `requests.get` ist gefälscht, der
API-Key ein Testwert. Ticker: Test-Ticker (Q20m).
"""

import logging

import pandas as pd
import pytest
import requests

import core.finance_adapter as finance_adapter
from config.settings import validate_constants
from core.finance_adapter import FinanceAdapter, FmpRequestError
from pipeline import ingest_fundamentals
from pipeline.ingest_fundamentals import fetch_fundamentals, to_fundamentals_raw
from tests.regression.reference import TEST_TICKERS

TICKER = TEST_TICKERS[0]
FAKE_KEY = "TESTKEY-123456"
MEASURES = ["revenue", "netIncome", "totalAssets"]


def record(date="2025-06-30", period="FY", **values):
    return {"date": date, "symbol": TICKER, "reportedCurrency": "USD", "period": period,
            "fiscalYear": "2025", "otherField": 5, **values}


# --- Umformung ins Langformat -------------------------------------------------

def test_only_configured_measures_in_reported_currency():
    df = to_fundamentals_raw([[record(revenue=100, netIncome=10, ebitda=50)]], MEASURES, 1, TICKER)

    assert df.columns.tolist() == ["asset_id", "report_date", "period", "measure", "value", "reported_currency"]
    assert sorted(df["measure"]) == ["netIncome", "revenue"]  # ebitda/otherField nicht konfiguriert
    assert df.set_index("measure")["value"].to_dict() == {"revenue": 100.0, "netIncome": 10.0}
    assert set(df["reported_currency"]) == {"USD"}  # keine Umrechnung
    assert set(df["report_date"]) == {"2025-06-30"}


def test_period_taken_from_response():
    df = to_fundamentals_raw([[record(period="Q1", revenue=1)], [record(revenue=2)]], MEASURES, 1, TICKER)

    assert sorted(df["period"]) == ["FY", "Q1"]


@pytest.mark.parametrize("bad", [{"period": "TTM"}, {"period": None}, {"date": "kein Datum"}, {"date": None}])
def test_invalid_period_or_date_skips_record(bad, caplog):
    df = to_fundamentals_raw([[{**record(revenue=1), **bad}, record(date="2024-06-30", revenue=2)]],
                             MEASURES, 1, TICKER)

    assert df["value"].tolist() == [2.0]
    assert "1 FMP records without valid period/date skipped" in caplog.text


@pytest.mark.parametrize("value", [None, "n/a", float("nan"), float("inf"), True])
def test_missing_or_non_numeric_value_gives_no_row(value, caplog):
    df = to_fundamentals_raw([[record(revenue=value, netIncome=7)]], MEASURES, 1, TICKER)

    assert df["measure"].tolist() == ["netIncome"]
    assert "1 missing or non-numeric fundamental values skipped" in caplog.text


def test_duplicate_measure_first_endpoint_wins():
    income = [record(revenue=100, netIncome=10)]
    cashflow = [record(netIncome=99)]
    df = to_fundamentals_raw([income, [], cashflow], MEASURES, 1, TICKER)

    assert df.loc[df["measure"] == "netIncome", "value"].tolist() == [10.0]
    assert len(df) == 2


def test_empty_responses_give_empty_frame():
    df = to_fundamentals_raw([[], [], []], MEASURES, 1, TICKER)

    assert df.empty and "value" in df.columns


# --- Adapter: FMP-Abruf ----------------------------------------------------------

class FakeResponse:
    def __init__(self, status_code=200, body=None, json_error=False):
        self.status_code = status_code
        self._body = body
        self._json_error = json_error

    def json(self):
        if self._json_error:
            raise ValueError("kein JSON")
        return self._body


@pytest.fixture
def fmp(monkeypatch):
    """Gefälschtes `requests.get`; Antwort über `fmp.response` steuerbar."""
    monkeypatch.setenv("API_KEY_FMP", FAKE_KEY)
    calls = []

    def get(url, params=None, timeout=None):
        calls.append({"url": url, "params": params, "timeout": timeout})
        if isinstance(fmp.response, Exception):
            raise fmp.response
        return fmp.response

    monkeypatch.setattr(finance_adapter.requests, "get", get)
    fmp.calls = calls
    fmp.response = FakeResponse(body=[record(revenue=1)])
    return fmp


def test_get_fundamental_returns_response_unchanged(fmp):
    result = FinanceAdapter(TICKER).get_fundamental("income-statement")

    assert result == [record(revenue=1)]
    call = fmp.calls[0]
    assert call["url"].endswith("/stable/income-statement") and FAKE_KEY not in call["url"]
    assert call["params"] == {"symbol": TICKER, "apikey": FAKE_KEY}
    assert call["timeout"] == finance_adapter.FMP_TIMEOUT_SECONDS


@pytest.mark.parametrize("response, text", [
    (FakeResponse(status_code=402, json_error=True), "returned status 402"),
    (FakeResponse(json_error=True), "returned no JSON"),
    (FakeResponse(body={"Error Message": f"Limit reached for key {FAKE_KEY}"}), "returned no data"),
])
def test_no_data_responses_give_empty_list(fmp, caplog, response, text):
    fmp.response = response

    assert FinanceAdapter(TICKER).get_fundamental("income-statement") == []
    assert text in caplog.text
    assert FAKE_KEY not in caplog.text


def test_connection_error_hides_url_and_key(fmp):
    fmp.response = requests.ConnectionError(
        f"Max retries exceeded with url: /stable/income-statement?symbol={TICKER}&apikey={FAKE_KEY}"
    )
    with pytest.raises(FmpRequestError) as info:
        FinanceAdapter(TICKER).get_fundamental("income-statement")

    assert FAKE_KEY not in str(info.value) and "apikey" not in str(info.value)
    assert info.value.__suppress_context__  # Originalmeldung mit URL erscheint nicht im Traceback


def test_mask_secret(monkeypatch):
    monkeypatch.setenv("API_KEY_FMP", FAKE_KEY)
    assert FinanceAdapter.mask_secret(f"x {FAKE_KEY} y") == "x *** y"
    monkeypatch.delenv("API_KEY_FMP")
    assert FinanceAdapter.mask_secret("unverändert") == "unverändert"


# --- Pipeline-Schritt ----------------------------------------------------------

def test_failed_endpoint_is_logged_others_kept(fmp, monkeypatch, caplog):
    def get_fundamental(self, fd_kpi):
        if fd_kpi == "balance-sheet-statement":
            raise RuntimeError(f"kaputt {FAKE_KEY}")
        return [record(revenue=1)]

    monkeypatch.setattr(FinanceAdapter, "get_fundamental", get_fundamental)
    responses = fetch_fundamentals(TICKER, ["income-statement", "balance-sheet-statement"])

    assert responses == [[record(revenue=1)], []]
    assert f"Fundamentals download balance-sheet-statement failed for {TICKER}" in caplog.text
    assert FAKE_KEY not in caplog.text


def test_missing_api_key_skips_step(test_db, settings, monkeypatch, caplog):
    def forbidden(*args, **kwargs):
        raise AssertionError("ohne API-Key kein Abruf")

    monkeypatch.setattr(ingest_fundamentals, "fetch_fundamentals", forbidden)
    with caplog.at_level(logging.ERROR):
        ingest_fundamentals.run(settings)  # API_KEY_FMP fehlt (conftest)

    assert "FMP API key not set, fundamentals skipped for all assets" in caplog.text
    assert pd.read_sql("SELECT COUNT(*) AS n FROM fundamentals_raw", test_db)["n"][0] == 0


# --- Konfiguration -------------------------------------------------------------

@pytest.mark.parametrize("change, message", [
    (lambda f: f.pop("measures"), "measures: Pflichtschlüssel fehlt"),
    (lambda f: f.update(measures=[]), "Liste darf nicht leer sein"),
    (lambda f: f.update(measures=["revenue", "revenue"]), "Kennzahlen doppelt"),
    (lambda f: f.update(measures=["revenue", 3]), "measures[1]: erwartet str"),
    (lambda f: f.update(income=1), "fundamentals.income: erwartet str"),
    (lambda f: f.update(quarterly="x"), "fundamentals.quarterly: unbekannter Schlüssel"),
])
def test_fundamentals_constants_validated(constants, change, message):
    change(constants["fundamentals"])

    assert any(message in e for e in validate_constants(constants))


def test_template_constants_valid(constants):
    assert validate_constants(constants) == []
