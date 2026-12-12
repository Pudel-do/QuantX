"""I-Tests: Einstiegspunkte ohne Import-Nebeneffekte (F-X.07, Q20h a) und
Abbruch bei ungültiger Konfiguration vor dem ersten Schreibzugriff (Q20g b)."""

import importlib
import sys

import dotenv
import pytest

import config.settings as config_settings
import db.engine as db_engine
from config.settings import SettingsError

ENTRYPOINTS = ["app", "run_pipeline", "run_maintenance"]


@pytest.mark.parametrize("module_name", ENTRYPOINTS)
def test_import_has_no_side_effects(module_name, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError(f"{module_name}: Seiteneffekt beim Import")

    monkeypatch.setattr(dotenv, "load_dotenv", forbidden)
    monkeypatch.setattr(db_engine, "get_engine", forbidden)
    monkeypatch.setattr(config_settings, "load_settings", forbidden)
    monkeypatch.delitem(sys.modules, module_name, raising=False)

    module = importlib.import_module(module_name)

    assert callable(module.main)
    assert db_engine._ENGINE is None
    assert not hasattr(module, "app") or callable(getattr(module, "app"))


@pytest.fixture
def empty_config_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(config_settings, "CONFIG_DIR", tmp_path)  # keine parameter.json
    monkeypatch.setattr(dotenv, "load_dotenv", lambda *a, **k: False)
    return tmp_path


def test_run_pipeline_aborts_before_writing(empty_config_dir, monkeypatch):
    import db.init_tables
    import run_pipeline

    def no_write():
        raise AssertionError("Schema-Initialisierung trotz ungültiger Konfiguration")

    monkeypatch.setattr(db.init_tables, "run", no_write)
    with pytest.raises(SettingsError, match="parameter.json"):
        run_pipeline.main()


def test_app_aborts_before_building(empty_config_dir, monkeypatch):
    import app

    def no_build():
        raise AssertionError("Dashboard trotz ungültiger Konfiguration aufgebaut")

    monkeypatch.setattr(app, "create_app", no_build)
    with pytest.raises(SettingsError, match="parameter.json"):
        app.main()
