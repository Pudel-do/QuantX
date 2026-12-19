"""Pipeline-Schritt: Fundamentaldaten in EUR (F-14.03; AP 06).

`fundamentals_raw` (Berichtswährung) ⋈ `fx_rates` → `fundamentals` (EUR),
je Asset ersetzt (Q8, Q10b). Ersetzt `FinanceAdapter._fundamental_converter`.

Regeln (Q3c, Q18h, A-03, Entscheidung G2):
- Alle konfigurierten Kennzahlen werden umgerechnet (alle sind Geldbeträge), nicht nur `int`-Werte.
- Kurs zum Berichtsdatum; fehlt er an diesem Tag, gilt der letzte Kurs davor (ffill).
- Werte in Basiswährung bleiben unverändert.
- Kein Kurs am oder vor dem Berichtsdatum, Währung ohne Kurse oder fehlende
  Berichtswährung → EUR-Wert NaN (NULL) und Logeintrag, nie Faktor 1 (A-10).
"""

import logging

import numpy as np
import pandas as pd

from core.fx import rates_as_of
from db.repositories.fundamentals import FUNDAMENTAL_KEYS, FundamentalsRepository
from db.repositories.fx_rates import FxRateRepository

log = logging.getLogger(__name__)

EUR_COLUMNS = FUNDAMENTAL_KEYS + ["value"]


def to_base_currency(raw: pd.DataFrame, rates: dict[str, pd.Series], base_currency: str) -> pd.DataFrame:
    """Rohe Fundamentaldaten → Werte in Basiswährung (Spalten wie `fundamentals`)."""
    converted = np.full(len(raw), np.nan)
    currency = raw["reported_currency"]
    values = raw["value"].to_numpy(dtype=float)

    is_base = (currency == base_currency).to_numpy()
    converted[is_base] = values[is_base]

    missing_currency = currency.isna().to_numpy()
    if missing_currency.any():
        log.warning(f"{missing_currency.sum()} fundamental values without reported currency stay NaN")

    foreign = ~is_base & ~missing_currency
    for cur in sorted(currency[foreign].unique()):
        mask = (currency == cur).to_numpy()
        series = rates.get(cur)
        if series is None or series.dropna().empty:
            log.warning(f"No FX rates for {cur}: {mask.sum()} fundamental values stay NaN")
            continue
        factor = rates_as_of(raw.loc[mask, "report_date"], series)
        converted[mask] = values[mask] * factor
        without_rate = int(np.isnan(factor).sum())
        if without_rate:
            log.warning(f"No FX rate for {cur} on or before report date: {without_rate} values stay NaN")

    result = raw[FUNDAMENTAL_KEYS].copy()
    result["value"] = converted
    return result.reset_index(drop=True)


def run(settings):
    base = settings.fx.base_currency
    repository = FundamentalsRepository()
    raw = repository.read_raw()
    if raw.empty:
        log.info("No raw fundamentals, nothing to convert")
        return
    foreign = sorted(set(raw["reported_currency"].dropna()) - {base})
    rates = FxRateRepository().read_rates(foreign)
    eur = to_base_currency(raw, rates, base)

    for asset_id, rows in eur.groupby("asset_id", sort=True):
        n = repository.replace_eur(int(asset_id), rows[EUR_COLUMNS])
        n_nan = int(rows["value"].isna().sum())
        log.info(f"Replaced {n} fundamental values in {base} for asset_id {asset_id} ({n_nan} without FX rate)")
