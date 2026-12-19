"""Datenzugriff auf `ma_strategy` und `price_features.sma_opt_*` (F-05.06; Q4, Q4c, Q18d; AP 09).

Beide gehören dem Pipeline-Schritt `optimize_ma_strategy` und werden gemeinsam geschrieben,
damit `ma_strategy` und `sma_opt_*` nie auseinanderlaufen (eine Transaktion je Asset).
"""

import math

import pandas as pd
from sqlalchemy import bindparam, text

from db.engine import get_engine

MA_STRATEGY_COLUMNS = [
    "asset_id", "sma_short_window", "sma_long_window", "market_return", "strategy_return",
    "outperformance", "use_train", "train_ratio", "sample_start", "sample_end", "optimized_at",
]


def _none_if_nan(value):
    if value is None:
        return None
    value = value.item() if hasattr(value, "item") else value
    return None if isinstance(value, float) and math.isnan(value) else value


class MaStrategyRepository:

    def save(self, row: dict, sma_opt: pd.DataFrame) -> None:
        """Überschreibt die Zeile des Assets in `ma_strategy` (Q4c) und setzt
        `sma_opt_short`/`sma_opt_long` je Handelstag (`sma_opt`: `date`, `sma_opt_short`,
        `sma_opt_long`) – in einer Transaktion."""
        cols = ", ".join(MA_STRATEGY_COLUMNS)
        params = ", ".join(f":{c}" for c in MA_STRATEGY_COLUMNS)
        updates = ", ".join(f"{c} = excluded.{c}" for c in MA_STRATEGY_COLUMNS if c != "asset_id")
        upsert_sql = (f"INSERT INTO ma_strategy ({cols}) VALUES ({params}) "
                      f"ON CONFLICT (asset_id) DO UPDATE SET {updates}")
        update_sql = ("UPDATE price_features SET sma_opt_short = :sma_opt_short, "
                      "sma_opt_long = :sma_opt_long WHERE asset_id = :asset_id AND date = :date")
        asset_id = int(row["asset_id"])
        records = [
            {"asset_id": asset_id, "date": d,
             "sma_opt_short": _none_if_nan(s), "sma_opt_long": _none_if_nan(lg)}
            for d, s, lg in sma_opt[["date", "sma_opt_short", "sma_opt_long"]].itertuples(index=False)
        ]
        with get_engine().begin() as conn:
            conn.execute(text(upsert_sql), {c: _none_if_nan(row.get(c)) for c in MA_STRATEGY_COLUMNS})
            if records:
                conn.execute(text(update_sql), records)

    def clear_except(self, asset_ids) -> int:
        """Entfernt Ergebnisse aller Assets außer `asset_ids` (J3): Zeile in `ma_strategy`
        löschen, `sma_opt_*` auf NULL. Liefert die Zahl gelöschter `ma_strategy`-Zeilen."""
        keep = sorted(int(a) for a in asset_ids)
        where = "WHERE asset_id NOT IN :keep" if keep else ""
        delete_sql = text(f"DELETE FROM ma_strategy {where}")
        null_sql = text(
            "UPDATE price_features SET sma_opt_short = NULL, sma_opt_long = NULL "
            f"{where + ' AND' if keep else 'WHERE'} "
            "(sma_opt_short IS NOT NULL OR sma_opt_long IS NOT NULL)")
        params = {}
        if keep:
            delete_sql = delete_sql.bindparams(bindparam("keep", expanding=True))
            null_sql = null_sql.bindparams(bindparam("keep", expanding=True))
            params = {"keep": keep}
        with get_engine().begin() as conn:
            deleted = conn.execute(delete_sql, params).rowcount
            conn.execute(null_sql, params)
        return deleted

    def read_all(self) -> pd.DataFrame:
        with get_engine().connect() as conn:
            rows = conn.execute(text(
                f"SELECT {', '.join(MA_STRATEGY_COLUMNS)} FROM ma_strategy ORDER BY asset_id")).fetchall()
        return pd.DataFrame(rows, columns=MA_STRATEGY_COLUMNS)
