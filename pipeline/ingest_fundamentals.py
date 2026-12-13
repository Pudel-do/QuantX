"""Pipeline-Schritt: Fundamentaldaten roh (F-14.01, F-14.02; AP 05).

Für alle Assets in `assets` außer der Benchmark (Q20o, präzisiert Q10d/Q17a)
werden die FMP-Endpunkte aus `constant.json["fundamentals"]` abgerufen. Nur die konfigurierten Kennzahlen
werden im Langformat in `fundamentals_raw` geschrieben (Q10b, Q10c), in
Berichtswährung und ohne Umrechnung (Q3).

Regeln (Entscheidungen AP 05):
- F1: fehlender oder nicht numerischer Wert → keine Zeile (protokolliert).
- F2: `period` aus der Antwort; unbekannte Periode → Datensatz verworfen (protokolliert).
- F3: kein API-Key → einmal protokolliert, Schritt übersprungen, Lauf läuft weiter.
- F4: doppelte Kennzahl aus mehreren Endpunkten → erste Quelle in der Reihenfolge
  GuV → Bilanz → Cashflow gewinnt (wie `main:drop_duplicate_fundamental_cols`).
- Abruffehler und leere Antworten je Asset protokollieren, weiter (Q17e).
"""

import logging
import math
from datetime import date

import pandas as pd

from core.finance_adapter import FinanceAdapter
from db.repositories.assets import AssetRepository
from db.repositories.fundamentals import FUNDAMENTAL_KEYS, FundamentalsRepository

log = logging.getLogger(__name__)

PERIODS = ("FY", "Q1", "Q2", "Q3", "Q4")
COLUMNS = FUNDAMENTAL_KEYS + ["value", "reported_currency"]
ENDPOINT_KEYS = ("income", "balance_sheet", "cashflow")  # Reihenfolge = Vorrang (F4)


def endpoints(settings):
    config = settings.constants["fundamentals"]
    return [config[key] for key in ENDPOINT_KEYS]


def fetch_fundamentals(ticker, endpoint_list):
    """Antworten je Endpunkt in Abrufreihenfolge. Ein fehlgeschlagener Endpunkt
    wird protokolliert und ergibt eine leere Liste; die übrigen bleiben nutzbar."""
    adapter = FinanceAdapter(ticker)
    responses = []
    for endpoint in endpoint_list:
        try:
            responses.append(adapter.get_fundamental(endpoint))
        except Exception as exc:  # Meldung ohne Traceback, damit keine URL ins Log gelangt
            message = FinanceAdapter.mask_secret(f"{type(exc).__name__}: {exc}")
            log.warning(f"Fundamentals download {endpoint} failed for {ticker}: {message}")
            responses.append([])
    return responses


def _is_number(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _report_date(value):
    try:
        return date.fromisoformat(str(value)[:10]).isoformat()
    except ValueError:
        return None


def to_fundamentals_raw(responses, measures, asset_id, ticker):
    """FMP-Antworten (Liste je Endpunkt) → Zeilen für `fundamentals_raw`."""
    rows = []
    invalid_records = 0
    missing_values = 0
    for records in responses:
        for record in records:
            period = record.get("period")
            report_date = _report_date(record.get("date"))
            if period not in PERIODS or report_date is None:
                invalid_records += 1
                continue
            currency = record.get("reportedCurrency")
            for measure in measures:
                if measure not in record:
                    continue  # Kennzahl gehört zu einem anderen Endpunkt
                value = record[measure]
                if not _is_number(value):
                    missing_values += 1
                    continue
                rows.append((asset_id, report_date, period, measure, float(value), currency))

    if invalid_records:
        log.warning(f"{ticker}: {invalid_records} FMP records without valid period/date skipped")
    if missing_values:
        log.warning(f"{ticker}: {missing_values} missing or non-numeric fundamental values skipped")

    df = pd.DataFrame(rows, columns=COLUMNS)
    df = df.drop_duplicates(subset=FUNDAMENTAL_KEYS, keep="first")  # F4
    if not df.empty:
        not_delivered = sorted(set(measures) - set(df["measure"]))
        if not_delivered:
            log.info(f"{ticker}: measures not delivered by FMP: {', '.join(not_delivered)}")
    return df.reset_index(drop=True)


def run(settings):
    if not FinanceAdapter.has_fmp_api_key():
        log.error("FMP API key not set, fundamentals skipped for all assets")
        return
    endpoint_list = endpoints(settings)
    measures = settings.constants["fundamentals"]["measures"]
    repository = FundamentalsRepository()
    loaded = 0
    assets = AssetRepository().get_ticker_ids(exclude_benchmark=True)  # Q20o
    for ticker, asset_id in assets.items():
        responses = fetch_fundamentals(ticker, endpoint_list)
        rows = to_fundamentals_raw(responses, measures, asset_id, ticker)
        if rows.empty:
            log.warning(f"No fundamental data for {ticker}, asset skipped")
            continue
        n = repository.upsert_raw(rows)
        loaded += 1
        log.info(f"Upserted {n} fundamental values for {ticker}")
    log.info(f"Fundamentals loaded for {loaded} of {len(assets)} assets")
