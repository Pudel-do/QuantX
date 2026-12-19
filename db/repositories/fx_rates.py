"""Datenzugriff auf `fx_rates` (F-03.02, Q3, Q3c, Q18h). Rohtabelle: Upsert.

`rate_to_base` = Einheiten Basiswährung (EUR) je 1 Einheit Fremdwährung.
"""

import pandas as pd
from sqlalchemy import bindparam, text

from db.engine import get_engine
from misc.schema_utils import upsert

FX_KEYS = ["currency", "date"]

# Frühestes Datum je Währung aus den Rohpreisen (Währung des Assets) und den
# rohen Fundamentaldaten (Berichtswährung) (Q18h).
_REQUIRED_CURRENCIES_SQL = """
    SELECT currency, MIN(first_date) AS first_date
    FROM (
        SELECT a.currency AS currency, MIN(r.date) AS first_date
        FROM raw_prices r JOIN assets a USING (asset_id)
        WHERE a.currency IS NOT NULL
        GROUP BY a.currency
        UNION ALL
        SELECT reported_currency AS currency, MIN(report_date) AS first_date
        FROM fundamentals_raw
        WHERE reported_currency IS NOT NULL
        GROUP BY reported_currency
    ) AS dates
    GROUP BY currency
    ORDER BY currency
"""


class FxRateRepository:

    def required_currencies(self) -> dict[str, str]:
        """Währung → frühestes Datum (ISO-Text) aus Rohpreisen und rohen Fundamentaldaten."""
        with get_engine().connect() as conn:
            rows = conn.execute(text(_REQUIRED_CURRENCIES_SQL)).fetchall()
        return {currency: str(first_date)[:10] for currency, first_date in rows}

    def assets_without_currency(self) -> list[str]:
        """Ticker der Assets ohne `currency`; für sie wird kein Kurs abgefragt (G2, AP 06)."""
        with get_engine().connect() as conn:
            rows = conn.execute(
                text("SELECT ticker FROM assets WHERE currency IS NULL ORDER BY ticker")
            ).fetchall()
        return [r[0] for r in rows]

    def upsert(self, df: pd.DataFrame) -> int:
        """Schreibt Kurse je Währung und Tag; rückwirkend geänderte Werte werden übernommen."""
        return upsert("fx_rates", FX_KEYS, df)

    def read_rates(self, currencies) -> dict[str, pd.Series]:
        """Kursreihen je Währung (Index = Datum, aufsteigend); Währungen ohne Kurs fehlen."""
        currencies = list(currencies)
        if not currencies:
            return {}
        stmt = text(
            "SELECT currency, date, rate_to_base FROM fx_rates "
            "WHERE currency IN :currencies ORDER BY currency, date"
        ).bindparams(bindparam("currencies", expanding=True))
        with get_engine().connect() as conn:
            df = pd.DataFrame(
                conn.execute(stmt, {"currencies": currencies}).fetchall(),
                columns=["currency", "date", "rate_to_base"],
            )
        return {
            currency: group.set_index("date")["rate_to_base"]
            for currency, group in df.groupby("currency")
        }
