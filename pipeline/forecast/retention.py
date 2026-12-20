"""Schritt „Aufbewahrung der Modelldateien“ (F-09.08; Q5b, Q5c; AP 11b, Entscheidungen N3/N4).

Je Asset bleiben die Dateien der letzten N Versionen (`forecast.model_files_keep`, gezählt über
alle Konfigurationen und beide Arten nach `version_id`) und der aktiven Version erhalten. Bei
älteren Versionen werden nur Netz (`model.keras`) und Scaler (`scalers.joblib`) gelöscht; die
TensorBoard-Logs bleiben (Q5c), ebenso alle Metadaten und Pfade (`artifacts_removed = true`).
Läuft bei jedem Forecast-Lauf für alle Assets mit Versionen, auch mit `--ticker` (N3).
"""

import logging
from pathlib import Path

from db.repositories.model_versions import ModelVersionRepository, Version

log = logging.getLogger(__name__)

# Dateinamen wie `core/models.py` (dort ohne Import, damit dieser Schritt kein Keras lädt)
ARTIFACT_FILES = ("model.keras", "scalers.joblib")


def versions_to_clean(versions: list[Version], keep: int) -> list[Version]:
    """Versionen, deren Dateien gelöscht werden: nicht unter den letzten `keep` (nach
    `version_id`), nicht aktiv, noch nicht bereinigt, mit Artefaktpfad."""
    if keep < 0:
        raise ValueError("model_files_keep darf nicht negativ sein")
    newest = {v.version_id for v in sorted(versions, key=lambda v: v.version_id, reverse=True)[:keep]}
    return [v for v in versions
            if v.version_id not in newest and not v.is_active and not v.artifacts_removed
            and v.artifact_dir]


def remove_artifact_files(directory: Path) -> list[Path]:
    """Löscht Netz und Scaler im Versionsordner; liefert die gelöschten Dateien."""
    removed = []
    for name in ARTIFACT_FILES:
        path = directory / name
        if path.exists():
            path.unlink()
            removed.append(path)
    return removed


def run(settings, versions: ModelVersionRepository | None = None) -> int:
    """Bereinigt alle Assets; liefert die Zahl bereinigter Versionen."""
    from pipeline.forecast.refit import resolve_path

    versions = versions or ModelVersionRepository()
    keep = settings.forecast.model_files_keep
    cleaned = 0
    for asset_id in versions.asset_ids_with_versions():
        for version in versions_to_clean(versions.of_asset(asset_id), keep):
            directory = resolve_path(version.artifact_dir)
            try:
                if not directory.exists():
                    log.warning(f"Version {version.version_id}: artifact dir {version.artifact_dir} "
                                "missing, marked as removed")
                remove_artifact_files(directory)
            except OSError:
                log.exception(f"Version {version.version_id}: artifacts could not be removed, kept")
                continue
            versions.mark_artifacts_removed(version.version_id)
            cleaned += 1
    log.info(f"Retention: artifacts of {cleaned} model versions removed (keep last {keep} "
             "per asset plus active)")
    return cleaned
