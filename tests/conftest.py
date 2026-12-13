"""Gemeinsame Fixtures (F-X.08, Q20h c).

- Jeder Test läuft ohne DB-Umgebung und ohne FMP-API-Key aus der `.env`; die
  Engine wird vor und nach jedem Test zurückgesetzt.
- Schutzprüfung (autouse): Jeder Versuch, eine Engine auf `db/data.db`
  (oder nicht SQLite) zu erzeugen, lässt den Test fehlschlagen, bevor eine
  Verbindung entsteht.
- `test_db`: temporäre SQLite-DB mit angelegtem Schema.
"""

import json

import pytest

import db.engine as db_engine
from config.settings import CONFIG_DIR, TEMPLATE_FILE, CONSTANT_FILE, build_settings
from tests.db_guard import assert_not_production

DB_ENV_VARS = ("DB_TYPE", "SQLITE_PATH", "PG_USER", "PG_PASSWORD", "PG_HOST", "PG_PORT", "PG_DB")
# Ohne API-Key überspringt der FMP-Schritt alle Assets (AP 05, F3): Tests erreichen FMP nie (6.4).
SOURCE_ENV_VARS = ("API_KEY_FMP",)


@pytest.fixture(autouse=True)
def _protect_production_db(monkeypatch):
    for var in DB_ENV_VARS + SOURCE_ENV_VARS:
        monkeypatch.delenv(var, raising=False)

    def no_http(*args, **kwargs):
        raise AssertionError("Tests rufen keine externen Dienste auf (MIGRATION_PLAN 6.4)")

    monkeypatch.setattr("requests.get", no_http)

    original_create_engine = db_engine.create_engine

    def guarded_create_engine(url, *args, **kwargs):
        assert_not_production(url)
        return original_create_engine(url, *args, **kwargs)

    monkeypatch.setattr(db_engine, "create_engine", guarded_create_engine)
    db_engine.reset_engine()
    yield
    engine = db_engine._ENGINE
    db_engine.reset_engine()
    if engine is not None:
        assert_not_production(engine.url)


@pytest.fixture
def test_db(tmp_path, monkeypatch):
    """Temporäre SQLite-DB mit Schema (F-X.01); liefert die Engine."""
    from db import init_tables

    monkeypatch.setenv("DB_TYPE", "sqlite")
    monkeypatch.setenv("SQLITE_PATH", str(tmp_path / "test.db"))
    db_engine.reset_engine()
    init_tables.run()
    yield db_engine.get_engine()
    db_engine.reset_engine()


@pytest.fixture
def template_params():
    """Inhalt der versionierten Vorlage `parameter.example.json` (veränderbare Kopie)."""
    return json.loads((CONFIG_DIR / TEMPLATE_FILE).read_text(encoding="utf-8"))


@pytest.fixture
def constants():
    return json.loads((CONFIG_DIR / CONSTANT_FILE).read_text(encoding="utf-8"))


@pytest.fixture
def settings(template_params, constants):
    """Settings-Objekt aus der Vorlage."""
    return build_settings(template_params, constants)
