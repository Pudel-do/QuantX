"""Datenzugriff auf `model_configs` (F-09.01; Q5, Q5d, Q19e, Q19h; AP 10).

`sync` hält die Standardkonfigurationen (`origin = 'parameter'`) eines Assets mit
`parameter.json` in Übereinstimmung; nichts wird gelöscht (Historie):
- neue Kombination aus Name und Fingerabdruck → neue aktive Zeile,
- unverändert → bleibt,
- geänderter Fingerabdruck → alte Zeile inaktiv, neue aktiv (bzw. frühere Zeile mit demselben
  Fingerabdruck reaktiviert, L7),
- Name nicht mehr in der Liste → inaktiv.
Getunte Konfigurationen (`origin = 'tuned'`) bleiben dabei unberührt (Q19e). Sie entstehen über
`insert_tuned` (höchstens eine aktive je Asset) und werden über `deactivate_tuned` abgeschaltet
(AP 11b).
"""

import json
from dataclasses import dataclass

from sqlalchemy import text

from core.model_configs import ConfigDefinition, from_stored
from db.engine import get_engine
from db.repositories.pipeline_runs import utc_now

TUNING_COLUMNS = ("tuned_at", "tuning_data_end", "tuning_search_space", "tuning_best_val_loss",
                  "tuning_trials")


@dataclass(frozen=True)
class SyncResult:
    created: int = 0
    reactivated: int = 0
    deactivated: int = 0
    unchanged: int = 0


@dataclass(frozen=True)
class StoredConfig:
    config_id: int
    asset_id: int
    config: ConfigDefinition


class ModelConfigRepository:

    def sync(self, asset_id: int, definitions: list[ConfigDefinition]) -> SyncResult:
        """Gleicht die Standardkonfigurationen des Assets ab (eine Transaktion)."""
        asset_id = int(asset_id)
        wanted = {d.name: d for d in definitions}
        if len(wanted) != len(definitions):
            raise ValueError("Konfigurationsnamen sind nicht eindeutig")
        created = reactivated = deactivated = unchanged = 0
        with get_engine().begin() as conn:
            rows = conn.execute(text(
                "SELECT config_id, name, fingerprint, is_active FROM model_configs "
                "WHERE asset_id = :a AND origin = 'parameter'"), {"a": asset_id}).fetchall()

            for config_id, name, fp, is_active in rows:
                keep = name in wanted and wanted[name].fingerprint == fp
                if is_active and not keep:
                    conn.execute(text("UPDATE model_configs SET is_active = false WHERE config_id = :id"),
                                 {"id": config_id})
                    deactivated += 1

            existing = {(name, fp): (config_id, is_active) for config_id, name, fp, is_active in rows}
            for definition in definitions:
                found = existing.get((definition.name, definition.fingerprint))
                if found is None:
                    conn.execute(text(self._insert_sql()), self._insert_params(asset_id, definition))
                    created += 1
                elif not found[1]:
                    conn.execute(text("UPDATE model_configs SET is_active = true WHERE config_id = :id"),
                                 {"id": found[0]})
                    reactivated += 1
                else:
                    unchanged += 1
        return SyncResult(created, reactivated, deactivated, unchanged)

    def active(self, asset_id: int) -> list[StoredConfig]:
        """Aktive Konfigurationen eines Assets (alle Herkünfte), nach `config_id`."""
        with get_engine().connect() as conn:
            rows = conn.execute(text(
                "SELECT config_id, asset_id, name, definition, origin FROM model_configs "
                "WHERE asset_id = :a AND is_active = true ORDER BY config_id"),
                {"a": int(asset_id)}).fetchall()
        return [StoredConfig(r[0], r[1], from_stored(r[2], r[3], r[4])) for r in rows]

    def insert_tuned(self, asset_id: int, definition: ConfigDefinition, tuning: dict) -> int:
        """Speichert eine getunte Konfiguration (Q19e) als einzige aktive getunte des Assets;
        die vorherige wird inaktiv (Historie). `tuning`: `tuned_at`, `tuning_data_end`,
        `tuning_search_space` (JSON-Text), `tuning_best_val_loss`, `tuning_trials`.
        Liefert `config_id`."""
        if definition.origin != "tuned":
            raise ValueError("insert_tuned erwartet origin = 'tuned'")
        missing = sorted(set(TUNING_COLUMNS) - set(tuning))
        if missing:
            raise ValueError(f"fehlende Tuning-Metadaten: {', '.join(missing)}")
        params = {**self._insert_params(int(asset_id), definition),
                  **{c: tuning[c] for c in TUNING_COLUMNS}}
        with get_engine().begin() as conn:
            self._deactivate_tuned(conn, int(asset_id))
            sql = self._insert_sql(TUNING_COLUMNS) + " RETURNING config_id"
            return int(conn.execute(text(sql), params).scalar_one())

    def deactivate_tuned(self, asset_id: int) -> int:
        """Schaltet die aktive getunte Konfiguration des Assets ab (Wartungsbefehl, Q19e);
        nichts wird gelöscht. Liefert die Zahl deaktivierter Zeilen."""
        with get_engine().begin() as conn:
            return self._deactivate_tuned(conn, int(asset_id))

    def active_tuned(self, asset_id: int) -> list[tuple[int, str]]:
        """(`config_id`, `name`) der aktiven getunten Konfigurationen des Assets."""
        with get_engine().connect() as conn:
            rows = conn.execute(text(
                "SELECT config_id, name FROM model_configs WHERE asset_id = :a "
                "AND origin = 'tuned' AND is_active = true ORDER BY config_id"),
                {"a": int(asset_id)}).fetchall()
        return [(r[0], r[1]) for r in rows]

    @staticmethod
    def _deactivate_tuned(conn, asset_id: int) -> int:
        return conn.execute(text(
            "UPDATE model_configs SET is_active = false "
            "WHERE asset_id = :a AND origin = 'tuned' AND is_active = true"), {"a": asset_id}).rowcount

    @staticmethod
    def _insert_sql(extra: tuple[str, ...] = ()) -> str:
        cols = ["asset_id", "name", "origin", "fingerprint", "definition", "model_type",
                "target_column", "features", "sequence_length", "scaler", "data_start", "seed",
                "is_active", "created_at", *extra]
        return (f"INSERT INTO model_configs ({', '.join(cols)}) "
                f"VALUES ({', '.join(':' + c for c in cols)})")

    @staticmethod
    def _insert_params(asset_id: int, d: ConfigDefinition) -> dict:
        return {
            "asset_id": asset_id,
            "name": d.name,
            "origin": d.origin,
            "fingerprint": d.fingerprint,
            "definition": json.dumps(d.definition, sort_keys=True, separators=(",", ":")),
            "model_type": d["model_type"],
            "target_column": d.target_column,
            "features": json.dumps(d.features),
            "sequence_length": d["sequence_length"],
            "scaler": d["scaler"],
            "data_start": d["data_start"],
            "seed": d["seed"],
            "is_active": True,
            "created_at": utc_now(),
        }
