"""Datenzugriff auf `forecasts` (F-07.09, F-08.01; Q7, Q7a, Q20k; AP 11a)."""

import pandas as pd
from sqlalchemy import text

from db.engine import get_engine
from db.repositories.pipeline_runs import utc_now


def forecast_rows(forecast: pd.DataFrame, version_id: int, asset_id: int, kind: str, as_of_date) -> list[dict]:
    """Zeilen für `forecasts` aus dem Ergebnis von `OneStepLSTM.predict`."""
    created_at = utc_now()
    return [
        {"version_id": int(version_id), "asset_id": int(asset_id), "kind": kind,
         "as_of_date": pd.Timestamp(as_of_date).strftime("%Y-%m-%d"),
         "target_date": pd.Timestamp(t).strftime("%Y-%m-%d"), "horizon_step": int(h),
         "predicted_value": float(v), "created_at": created_at}
        for h, t, v in forecast[["horizon_step", "target_date", "value"]].itertuples(index=False)
    ]


class ForecastRepository:

    COLUMNS = ["version_id", "asset_id", "kind", "as_of_date", "target_date", "horizon_step",
               "predicted_value", "created_at"]

    def insert(self, conn, rows: list[dict]) -> int:
        """Schreibt Prognosen; vorhandene Schlüssel bleiben unverändert (`ON CONFLICT DO NOTHING`,
        Q20k). Liefert die Zahl neu geschriebener Zeilen."""
        if not rows:
            return 0
        sql = (f"INSERT INTO forecasts ({', '.join(self.COLUMNS)}) "
               f"VALUES ({', '.join(':' + c for c in self.COLUMNS)}) "
               "ON CONFLICT (version_id, as_of_date, target_date) DO NOTHING")
        before = conn.execute(text("SELECT COUNT(*) FROM forecasts")).scalar_one()
        conn.execute(text(sql), rows)
        return conn.execute(text("SELECT COUNT(*) FROM forecasts")).scalar_one() - before

    def exists(self, version_id: int, as_of_date, kind: str) -> bool:
        with get_engine().connect() as conn:
            n = conn.execute(text(
                "SELECT COUNT(*) FROM forecasts WHERE version_id = :v AND as_of_date = :d AND kind = :k"),
                {"v": int(version_id), "d": pd.Timestamp(as_of_date).strftime("%Y-%m-%d"),
                 "k": kind}).scalar_one()
        return n > 0
