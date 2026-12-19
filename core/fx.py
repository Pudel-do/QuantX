"""Währungslogik ohne DB und ohne Abruf (Q3, Q3c, Q18h; AP 06).

- `fx_ticker`: Yahoo-Ticker einer Währung nach der Regel `<Währung><Basis>=X`,
  Ausnahmen aus `exchange_rates.json` haben Vorrang.
- `rates_as_of`: Kurs je Stichtag = letzter verfügbarer Kurs am oder vor dem
  Stichtag (forward fill, Q3c); ohne Vorgängerwert NaN, nie Faktor 1 (A-10).

Wird in AP 07 auch für die EUR-Umrechnung der Kurse genutzt.
"""

import numpy as np
import pandas as pd


def fx_ticker(currency: str, base_currency: str, exceptions: dict[str, str]) -> str:
    """Yahoo-Ticker, der EUR je 1 Einheit `currency` liefert (z. B. `CHFEUR=X`)."""
    return exceptions.get(currency, f"{currency}{base_currency}=X")


def rates_as_of(dates, rates: pd.Series) -> np.ndarray:
    """Kurs je Stichtag aus einer Kursreihe (Index = Datum, Werte = `rate_to_base`).

    Für jeden Stichtag gilt der letzte Kurs am oder vor diesem Tag; Lücken und
    Wochenenden werden so fortgeschrieben (Q3c). Gibt es keinen Kurs am oder vor
    dem Stichtag, ist das Ergebnis NaN.
    """
    stichtage = pd.to_datetime(pd.Index(dates))
    rates = rates.dropna()
    rates = rates.set_axis(pd.to_datetime(rates.index)).sort_index()
    if rates.empty:
        return np.full(len(stichtage), np.nan)
    positions = rates.index.searchsorted(stichtage, side="right") - 1
    values = rates.to_numpy(dtype=float)[positions.clip(min=0)]
    return np.where(positions >= 0, values, np.nan)
