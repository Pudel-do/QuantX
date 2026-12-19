"""Pipeline-Schritt: Wechselkurse (F-02.02, F-03.02; AP 06).

Regeln (Q3, Q3c, Q18h, Entscheidung G2):
- Währungen: alle aus `assets.currency` (Assets mit Rohpreisen) und aus der
  Berichtswährung der rohen Fundamentaldaten, ohne die Basiswährung.
- Start je Währung: frühestes Datum aus Rohpreisen und Berichtsdaten dieser
  Währung minus 7 Kalendertage; Ende = heute; je Lauf voller Abruf mit Upsert.
- Ticker: Regel `<Währung><Basis>=X`, Ausnahmen in `exchange_rates.json`.
- Kein Kurs ermittelbar → protokollieren, weiter (Q17e); die betroffenen
  EUR-Werte bleiben NaN (A-10). Assets ohne Währung werden protokolliert.
"""

import logging
from datetime import date, timedelta

import pandas as pd

from core.finance_adapter import FinanceAdapter
from core.fx import fx_ticker
from db.repositories.fx_rates import FxRateRepository

log = logging.getLogger(__name__)

LOOKBACK_DAYS = 7


def fx_start(first_date: str) -> str:
    """Startdatum des Abrufs: frühestes Datum − 7 Kalendertage (Q18h)."""
    return (date.fromisoformat(first_date[:10]) - timedelta(days=LOOKBACK_DAYS)).isoformat()


def fx_plan(required: dict[str, str], fx_settings) -> dict[str, tuple[str, str]]:
    """Währung → (Ticker, Start) für alle benötigten Fremdwährungen."""
    base = fx_settings.base_currency
    return {
        currency: (fx_ticker(currency, base, fx_settings.currency_ticker), fx_start(first_date))
        for currency, first_date in sorted(required.items())
        if currency != base
    }


def to_fx_rows(currency: str, closes: pd.Series) -> pd.DataFrame:
    """Schlusskurse → Zeilen für `fx_rates`; fehlende und nicht positive Kurse entfallen."""
    closes = pd.to_numeric(closes, errors="coerce")
    closes = closes[closes.notna() & (closes > 0)]
    return pd.DataFrame({
        "currency": currency,
        "date": pd.to_datetime(closes.index).strftime("%Y-%m-%d"),
        "rate_to_base": closes.to_numpy(dtype=float),
    })


def run(settings):
    repository = FxRateRepository()
    without_currency = repository.assets_without_currency()
    if without_currency:
        log.warning(f"Assets without currency, no FX rates requested: {', '.join(without_currency)}")

    plan = fx_plan(repository.required_currencies(), settings.fx)
    loaded = 0
    for currency, (ticker, start) in plan.items():
        try:
            closes = FinanceAdapter(ticker).get_fx_history(start)
        except Exception as exc:
            log.warning(f"FX download failed for {currency} ({ticker}): {type(exc).__name__}: {exc}")
            continue
        rows = to_fx_rows(currency, closes)
        if rows.empty:
            log.warning(f"No FX rates for {currency} ({ticker}); values in {currency} stay NaN")
            continue
        n = repository.upsert(rows)
        loaded += 1
        log.info(f"Upserted {n} FX rates for {currency} ({ticker}) from {rows['date'].iloc[0]}")
    log.info(f"FX rates loaded for {loaded} of {len(plan)} currencies")
