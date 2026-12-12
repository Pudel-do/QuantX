"""U-Tests: Engine-Konfiguration (F-X.07) und Schutzprüfung gegen `db/data.db` (F-X.08, Q20h c)."""

import os

import pytest

import db.engine as db_engine
from tests.db_guard import PROTECTED_DB, ProductionDatabaseError, assert_not_production


def test_missing_db_type_gives_clear_error():
    with pytest.raises(RuntimeError, match="DB_TYPE ist nicht gesetzt"):
        db_engine.get_engine()


def test_unsupported_db_type(monkeypatch):
    monkeypatch.setenv("DB_TYPE", "mysql")
    with pytest.raises(ValueError, match="Nicht unterstützter DB_TYPE"):
        db_engine.get_engine()


def test_default_sqlite_path_is_project_relative(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # Arbeitsverzeichnis darf keine Rolle spielen
    assert db_engine.DEFAULT_SQLITE_PATH == db_engine.PROJECT_ROOT / "db" / "data.db"
    assert db_engine.DEFAULT_SQLITE_PATH.is_absolute()


@pytest.mark.parametrize("url", [
    f"sqlite:///{PROTECTED_DB}",
    f"sqlite:///{PROTECTED_DB.as_posix()}",
    f"sqlite:///{os.path.relpath(PROTECTED_DB)}",
    "postgresql+psycopg2://u:p@localhost:5432/db",
])
def test_guard_rejects_production_urls(url):
    with pytest.raises(ProductionDatabaseError):
        assert_not_production(url)


def test_guard_accepts_temporary_db(tmp_path):
    assert_not_production(f"sqlite:///{tmp_path / 'test.db'}")
    assert_not_production("sqlite:///:memory:")


def test_guard_blocks_default_path_without_connecting(monkeypatch):
    # DB_TYPE=sqlite ohne SQLITE_PATH zeigt auf db/data.db → Abbruch vor dem Erzeugen der Engine
    monkeypatch.setenv("DB_TYPE", "sqlite")
    with pytest.raises(ProductionDatabaseError):
        db_engine.get_engine()
    assert db_engine._ENGINE is None


def test_guard_blocks_explicit_production_path(monkeypatch):
    monkeypatch.setenv("DB_TYPE", "sqlite")
    monkeypatch.setenv("SQLITE_PATH", str(PROTECTED_DB))
    with pytest.raises(ProductionDatabaseError):
        db_engine.get_engine()


def test_reset_engine(test_db):
    assert db_engine._ENGINE is test_db
    db_engine.reset_engine()
    assert db_engine._ENGINE is None
    assert db_engine.get_engine() is not test_db
