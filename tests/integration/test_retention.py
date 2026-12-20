"""Tests AP 11b: Aufbewahrung der Modelldateien (F-09.08; Q5b, Q5c; N3, N4). Ohne Training:
Versionen und Artefaktordner werden direkt angelegt (absolute Pfade unter `tmp_path`)."""

import logging

import pytest
from sqlalchemy import text

from core.models import MODEL_FILE, SCALER_FILE
from db.repositories.model_versions import ModelVersionRepository
from pipeline.forecast import retention
from pipeline.forecast.retention import ARTIFACT_FILES, versions_to_clean
from tests.model_rows import insert_config, insert_version


def make_artifacts(directory):
    (directory / "logs" / "training").mkdir(parents=True)
    (directory / "logs" / "training" / "events.out").write_text("log")
    for name in ARTIFACT_FILES:
        (directory / name).write_text("x")
    return directory


@pytest.fixture
def versions(test_db, tmp_path):
    """MSFT: 6 Versionen über zwei Konfigurationen, aktiv ist die älteste (1);
    NFLX: 2 Versionen. Liefert {version_id: Ordner}."""
    dirs = {}
    with test_db.begin() as conn:
        conn.execute(text("INSERT INTO assets (asset_id, ticker) VALUES (1, 'MSFT'), (2, 'NFLX')"))
        c1, c2 = insert_config(conn, 1, "default"), insert_config(conn, 1, "other")
        c3 = insert_config(conn, 2, "default")
        for i, (config_id, active) in enumerate([(c1, True), (c1, False), (c2, False),
                                                 (c1, False), (c2, False), (c1, False),
                                                 (c3, False), (c3, True)], start=1):
            d = make_artifacts(tmp_path / "models" / f"v{i}")
            vid = insert_version(conn, config_id, is_full_fit=i % 2 == 0, is_active=active,
                                 artifact_dir=d.as_posix())
            dirs[vid] = d
    return dirs


def settings_with_keep(settings, keep):
    from dataclasses import replace
    return replace(settings, forecast=replace(settings.forecast, model_files_keep=keep))


def removed_flags(engine):
    with engine.connect() as conn:
        return dict(conn.execute(text("SELECT version_id, artifacts_removed FROM model_versions")).fetchall())


def test_artifact_file_names_match_model():
    assert ARTIFACT_FILES == (MODEL_FILE, SCALER_FILE)


def test_versions_to_clean_keeps_newest_and_active(versions):
    all_msft = ModelVersionRepository().of_asset(1)
    assert [v.version_id for v in all_msft] == [6, 5, 4, 3, 2, 1]
    assert [v.version_id for v in versions_to_clean(all_msft, 3)] == [3, 2]
    assert [v.version_id for v in versions_to_clean(all_msft, 0)] == [6, 5, 4, 3, 2]
    assert versions_to_clean(all_msft, 10) == []
    with pytest.raises(ValueError):
        versions_to_clean(all_msft, -1)


def test_retention_removes_model_files_keeps_logs_and_metadata(versions, test_db, settings):
    assert retention.run(settings_with_keep(settings, 3)) == 2
    flags = removed_flags(test_db)
    assert [v for v, removed in flags.items() if removed] == [2, 3]
    for vid, d in versions.items():
        has_files = all((d / name).exists() for name in ARTIFACT_FILES)
        assert has_files == (vid not in (2, 3))
        assert (d / "logs" / "training" / "events.out").exists()  # Q5c
    with test_db.connect() as conn:  # Metadaten und Pfade bleiben
        n, paths = conn.execute(text(
            "SELECT COUNT(*), COUNT(artifact_dir) FROM model_versions")).fetchone()
    assert n == paths == 8


def test_second_run_removes_nothing(versions, settings):
    s = settings_with_keep(settings, 3)
    retention.run(s)
    assert retention.run(s) == 0


def test_active_version_always_kept(versions, test_db, settings):
    retention.run(settings_with_keep(settings, 0))
    flags = removed_flags(test_db)
    assert not flags[1] and not flags[8]  # aktiv je Asset
    assert all(flags[v] for v in (2, 3, 4, 5, 6, 7))
    assert (versions[1] / MODEL_FILE).exists() and (versions[8] / MODEL_FILE).exists()


def test_missing_directory_is_marked_with_warning(versions, test_db, settings, caplog):
    import shutil
    shutil.rmtree(versions[2])
    with caplog.at_level(logging.WARNING):
        retention.run(settings_with_keep(settings, 3))
    assert removed_flags(test_db)[2]
    assert "artifact dir" in caplog.text and "missing" in caplog.text
