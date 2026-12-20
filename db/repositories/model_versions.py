"""Datenzugriff auf `model_versions` (F-09.02, F-09.04–F-09.09; Q5, Q5b, Q5f, Q7c, Q19i; AP 11a, 11b).

Schreibende Methoden mit Parameter `conn` laufen in der Transaktion des Aufrufers, damit Version,
Holdout-Prognosen und Artefakte gemeinsam entstehen oder gemeinsam entfallen (M3).
"""

from dataclasses import dataclass

from sqlalchemy import text

from db.engine import get_engine
from db.repositories.pipeline_runs import utc_now

VERSION_COLUMNS = [
    "version_id", "config_id", "parent_version_id", "evaluated_version_id", "is_full_fit",
    "data_start", "data_end", "prediction_days", "trained_at", "best_epoch", "rmse", "mae", "mape",
    "eval_start", "eval_end", "eval_n_obs", "artifact_dir", "training_log_path",
    "evaluation_log_path", "artifacts_removed", "is_active", "activated_at",
]


@dataclass(frozen=True)
class Version:
    version_id: int
    config_id: int
    parent_version_id: int | None
    evaluated_version_id: int | None
    is_full_fit: bool
    data_start: str
    data_end: str
    prediction_days: int
    trained_at: str
    best_epoch: int | None
    rmse: float | None
    mae: float | None
    mape: float | None
    eval_start: str | None
    eval_end: str | None
    eval_n_obs: int | None
    artifact_dir: str | None
    training_log_path: str | None
    evaluation_log_path: str | None
    artifacts_removed: bool
    is_active: bool
    activated_at: str | None


def _version(row) -> Version | None:
    if row is None:
        return None
    values = dict(zip(VERSION_COLUMNS, row))
    for key in ("is_full_fit", "artifacts_removed", "is_active"):
        values[key] = bool(values[key])
    return Version(**values)


class ModelVersionRepository:

    def insert(self, conn, row: dict) -> int:
        """Neue Version (nie Überschreiben, Q5); liefert `version_id`."""
        cols = [c for c in VERSION_COLUMNS if c in row and c != "version_id"]
        sql = (f"INSERT INTO model_versions ({', '.join(cols)}) "
               f"VALUES ({', '.join(':' + c for c in cols)}) RETURNING version_id")
        return int(conn.execute(text(sql), {c: row[c] for c in cols}).scalar_one())

    def get(self, version_id: int) -> Version | None:
        with get_engine().connect() as conn:
            row = conn.execute(text(f"SELECT {', '.join(VERSION_COLUMNS)} FROM model_versions "
                                    "WHERE version_id = :v"), {"v": int(version_id)}).fetchone()
        return _version(row)

    def latest(self, config_id: int, full_fit: bool) -> Version | None:
        """Neueste Version einer Konfiguration und Art (Bewertung bzw. Full-Fit, M2)."""
        with get_engine().connect() as conn:
            row = conn.execute(text(
                f"SELECT {', '.join(VERSION_COLUMNS)} FROM model_versions "
                "WHERE config_id = :c AND is_full_fit = :f ORDER BY version_id DESC LIMIT 1"),
                {"c": int(config_id), "f": bool(full_fit)}).fetchone()
        return _version(row)

    def full_fit_of(self, evaluated_version_id: int) -> Version | None:
        """Neuester Full-Fit zu einer Bewertungsversion (Wiederverwendung, M2)."""
        with get_engine().connect() as conn:
            row = conn.execute(text(
                f"SELECT {', '.join(VERSION_COLUMNS)} FROM model_versions "
                "WHERE evaluated_version_id = :v AND is_full_fit = true "
                "ORDER BY version_id DESC LIMIT 1"), {"v": int(evaluated_version_id)}).fetchone()
        return _version(row)

    def candidates(self, asset_id: int, prediction_days: int) -> list[Version]:
        """Auswahlkandidaten per SQL (F-09.06, Q7c, Q19i): neueste Bewertungsversion je aktiver
        Konfiguration des Assets, nur mit aktuellem Horizont und vorhandenem RMSE; sortiert nach
        `eval_end` absteigend, RMSE aufsteigend, `version_id` aufsteigend (M5)."""
        sql = f"""
            WITH latest AS (
                SELECT v.*, ROW_NUMBER() OVER (PARTITION BY v.config_id ORDER BY v.version_id DESC) AS rn
                FROM model_versions v JOIN model_configs c ON c.config_id = v.config_id
                WHERE c.asset_id = :a AND c.is_active = true AND v.is_full_fit = false
            )
            SELECT {', '.join(VERSION_COLUMNS)} FROM latest
            WHERE rn = 1 AND prediction_days = :pd AND rmse IS NOT NULL
            ORDER BY eval_end DESC, rmse ASC, version_id ASC"""
        with get_engine().connect() as conn:
            rows = conn.execute(text(sql), {"a": int(asset_id), "pd": int(prediction_days)}).fetchall()
        return [_version(r) for r in rows]

    def active(self, asset_id: int) -> Version | None:
        with get_engine().connect() as conn:
            row = conn.execute(text(
                f"SELECT {', '.join('v.' + c for c in VERSION_COLUMNS)} FROM model_versions v "
                "JOIN model_configs c ON c.config_id = v.config_id "
                "WHERE c.asset_id = :a AND v.is_active = true"), {"a": int(asset_id)}).fetchall()
        if len(row) > 1:
            raise RuntimeError(f"asset_id {asset_id}: {len(row)} aktive Versionen")
        return _version(row[0]) if row else None

    def activate(self, asset_id: int, version_id: int) -> bool:
        """Setzt `version_id` als einzige aktive Version des Assets (M5); liefert True bei Wechsel."""
        with get_engine().begin() as conn:
            current = conn.execute(text(
                "SELECT v.version_id FROM model_versions v JOIN model_configs c USING (config_id) "
                "WHERE c.asset_id = :a AND v.is_active = true"), {"a": int(asset_id)}).scalars().all()
            if current == [int(version_id)]:
                return False
            conn.execute(text(
                "UPDATE model_versions SET is_active = false WHERE is_active = true AND config_id IN "
                "(SELECT config_id FROM model_configs WHERE asset_id = :a)"), {"a": int(asset_id)})
            conn.execute(text("UPDATE model_versions SET is_active = true, activated_at = :t "
                              "WHERE version_id = :v"), {"t": utc_now(), "v": int(version_id)})
        return True

    def deactivate_without_forecast_flag(self) -> int:
        """Prognose abgeschaltet (F-09.09, Q5g): aktive Versionen von Assets mit
        `forecast_flag = false` deaktivieren, nichts löschen. Liefert die Zahl."""
        with get_engine().begin() as conn:
            return conn.execute(text(
                "UPDATE model_versions SET is_active = false WHERE is_active = true AND config_id IN "
                "(SELECT c.config_id FROM model_configs c JOIN assets a ON a.asset_id = c.asset_id "
                "WHERE a.forecast_flag = false)")).rowcount

    # --- Aufbewahrung der Modelldateien (F-09.08, Q5b; AP 11b) ------------------------------

    def asset_ids_with_versions(self) -> list[int]:
        with get_engine().connect() as conn:
            return conn.execute(text(
                "SELECT DISTINCT c.asset_id FROM model_versions v "
                "JOIN model_configs c ON c.config_id = v.config_id ORDER BY c.asset_id")).scalars().all()

    def of_asset(self, asset_id: int) -> list[Version]:
        """Alle Versionen eines Assets (alle Konfigurationen und Arten), neueste zuerst."""
        with get_engine().connect() as conn:
            rows = conn.execute(text(
                f"SELECT {', '.join('v.' + c for c in VERSION_COLUMNS)} FROM model_versions v "
                "JOIN model_configs c ON c.config_id = v.config_id "
                "WHERE c.asset_id = :a ORDER BY v.version_id DESC"), {"a": int(asset_id)}).fetchall()
        return [_version(r) for r in rows]

    def mark_artifacts_removed(self, version_id: int) -> None:
        """Dateien der Version gelöscht; Metadaten und Pfade bleiben (Q5b)."""
        with get_engine().begin() as conn:
            conn.execute(text("UPDATE model_versions SET artifacts_removed = true WHERE version_id = :v"),
                         {"v": int(version_id)})
