"""Datenzugriff auf die Fundamentaldaten (F-14.02, F-14.03, Q10b, Q8).

- `fundamentals_raw`: Rohtabelle, Upsert, Werte in Berichtswährung (AP 05).
- `fundamentals`: abgeleitete Tabelle, je Asset ersetzt, Werte in EUR (AP 06).
"""

import pandas as pd
from sqlalchemy import text

from db.engine import get_engine
from misc.schema_utils import replace_for_asset, upsert

FUNDAMENTAL_KEYS = ["asset_id", "report_date", "period", "measure"]
RAW_COLUMNS = FUNDAMENTAL_KEYS + ["value", "reported_currency"]


class FundamentalsRepository:

    def upsert_raw(self, df: pd.DataFrame) -> int:
        """Schreibt Kennzahlen je Asset, Berichtsdatum, Periode und Kennzahl; geänderte Werte werden übernommen."""
        return upsert("fundamentals_raw", FUNDAMENTAL_KEYS, df)

    def read_raw(self) -> pd.DataFrame:
        """Alle rohen Fundamentaldaten (eine Abfrage für alle Assets)."""
        sql = (
            f"SELECT {', '.join(RAW_COLUMNS)} FROM fundamentals_raw "
            "ORDER BY asset_id, report_date, period, measure"
        )
        with get_engine().connect() as conn:
            rows = conn.execute(text(sql)).fetchall()
        return pd.DataFrame(rows, columns=RAW_COLUMNS)

    def replace_eur(self, asset_id: int, df: pd.DataFrame) -> int:
        """Ersetzt die EUR-Werte eines Assets in `fundamentals` (eine Transaktion)."""
        return replace_for_asset("fundamentals", asset_id, df)
