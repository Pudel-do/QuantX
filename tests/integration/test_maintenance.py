"""Tests AP 11b: Wartungsbefehle `remove-asset` (F-01.06, Q17d, N5) und `deactivate-tuned`
(Q19e, N6), getunte Konfigurationen im Repository, Views der Holdout-Bewertung (F-08.04,
Q5c-Nachtrag). Ohne Training."""

import math

import pandas as pd
import pytest
from sqlalchemy import inspect, text

from core.model_configs import make_definition
from db.repositories.assets import ASSET_TABLES, AssetRepository
from db.repositories.model_configs import ModelConfigRepository
from misc.schema_utils import list_views
from pipeline.forecast import refit
from run_maintenance import (_build_parser, configured_tickers, deactivate_tuned_command,
                             remove_asset_command)
from tests.model_rows import insert_config, insert_forecast, insert_version


def count(engine, table, where="1 = 1", **params):
    with engine.connect() as conn:
        return int(conn.execute(text(f"SELECT COUNT(*) FROM {table} WHERE {where}"), params).scalar_one())


def answer(text_):
    return lambda prompt: text_


# --- remove-asset ------------------------------------------------------------------------------

@pytest.fixture
def two_assets(test_db, tmp_path, monkeypatch):
    """OLD (1, nicht in der Konfiguration) und NFLX (2) mit Daten in allen Asset-Tabellen."""
    monkeypatch.setattr(refit, "MODELS_DIR", tmp_path / "models")
    with test_db.begin() as conn:
        conn.execute(text("INSERT INTO assets (asset_id, ticker) VALUES (1, 'OLD'), (2, 'NFLX')"))
        conn.execute(text("INSERT INTO fx_rates (currency, date, rate_to_base) VALUES ('USD', '2024-01-02', 0.9)"))
        for a in (1, 2):
            p = {"a": a}
            conn.execute(text("INSERT INTO raw_prices (asset_id, date) VALUES (:a, '2024-01-02')"), p)
            conn.execute(text("INSERT INTO price_features (asset_id, date) VALUES (:a, '2024-01-02')"), p)
            conn.execute(text("INSERT INTO return_features (asset_id, date) VALUES (:a, '2024-01-02')"), p)
            conn.execute(text("INSERT INTO stock_infos (asset_id, as_of_date, measure, value) "
                              "VALUES (:a, '2024-01-02', 'trailingPE', 20)"), p)
            conn.execute(text("INSERT INTO fundamentals_raw (asset_id, report_date, period, measure, value) "
                              "VALUES (:a, '2023-12-31', 'FY', 'revenue', 1)"), p)
            conn.execute(text("INSERT INTO fundamentals (asset_id, report_date, period, measure) "
                              "VALUES (:a, '2023-12-31', 'FY', 'revenue')"), p)
            conn.execute(text("INSERT INTO ma_strategy (asset_id, sma_short_window, sma_long_window, "
                              "use_train, optimized_at) VALUES (:a, 20, 200, true, '2026-01-01')"), p)
            c = insert_config(conn, a)
            v = insert_version(conn, c)
            insert_forecast(conn, v, a, "holdout", "2024-01-01", "2024-01-02", 1, 1.0)
    for ticker in ("OLD", "NFLX"):
        (tmp_path / "models" / ticker / "x").mkdir(parents=True)
    return test_db


def test_asset_tables_cover_every_table_with_asset_id(test_db):
    insp = inspect(test_db)
    with_asset_id = {t for t in insp.get_table_names()
                     if "asset_id" in [c["name"] for c in insp.get_columns(t)]}
    assert with_asset_id | {"model_versions"} == set(ASSET_TABLES)
    assert ASSET_TABLES[-1] == "assets" and ASSET_TABLES.index("model_versions") < ASSET_TABLES.index("model_configs")


def test_remove_asset_deletes_everything_of_the_asset(two_assets, settings, tmp_path):
    before = AssetRepository().asset_data_counts(1)
    assert all(n == 1 for n in before.values())
    assert remove_asset_command("old", settings, input_fn=answer("OLD")) == 0
    assert all(n == 0 for n in AssetRepository().asset_data_counts(1).values())
    assert all(n == 1 for n in AssetRepository().asset_data_counts(2).values())  # NFLX unverändert
    assert count(two_assets, "fx_rates") == 1
    assert not (tmp_path / "models" / "OLD").exists()
    assert (tmp_path / "models" / "NFLX").exists()


def test_remove_asset_aborts_without_confirmation(two_assets, settings, tmp_path):
    assert remove_asset_command("OLD", settings, input_fn=answer("no")) == 1
    assert all(n == 1 for n in AssetRepository().asset_data_counts(1).values())
    assert (tmp_path / "models" / "OLD").exists()


def test_remove_asset_refuses_configured_ticker(two_assets, settings):
    assert "NFLX" in configured_tickers(settings) and "IWDA.L" in configured_tickers(settings)
    calls = []
    assert remove_asset_command("nflx", settings, input_fn=lambda p: calls.append(p) or "NFLX") == 1
    assert calls == []  # keine Rückfrage, nichts gelöscht
    assert count(two_assets, "assets", "ticker = 'NFLX'") == 1


def test_remove_unknown_asset(two_assets, settings):
    assert remove_asset_command("NOPE", settings, input_fn=answer("NOPE")) == 1


def test_parser_has_maintenance_subcommands():
    parser = _build_parser()
    assert parser.parse_args(["remove-asset", "OLD"]).ticker == "OLD"
    assert parser.parse_args(["deactivate-tuned", "MSFT"]).command == "deactivate-tuned"


# --- getunte Konfigurationen und deactivate-tuned -------------------------------------------------

def tuning_meta(n=3):
    return {"tuned_at": "2026-01-01 00:00:00", "tuning_data_end": "2024-06-28",
            "tuning_search_space": "{}", "tuning_best_val_loss": 0.5, "tuning_trials": n}


def tuned_definition(settings, name, seq=20):
    raw = {**settings.forecast.defaults, "sequence_length": seq, "target_column": "adj_close"}
    return make_definition(name, raw, origin="tuned")


@pytest.fixture
def msft(test_db):
    with test_db.begin() as conn:
        conn.execute(text("INSERT INTO assets (asset_id, ticker, forecast_flag) VALUES (1, 'MSFT', true)"))
        insert_config(conn, 1, "default")
    return test_db


def test_insert_tuned_keeps_one_active_tuned_config(msft, settings):
    repo = ModelConfigRepository()
    first = repo.insert_tuned(1, tuned_definition(settings, "tuned_MSFT_1"), tuning_meta())
    second = repo.insert_tuned(1, tuned_definition(settings, "tuned_MSFT_2", 30), tuning_meta(5))
    assert repo.active_tuned(1) == [(second, "tuned_MSFT_2")]
    with msft.connect() as conn:
        rows = conn.execute(text("SELECT config_id, origin, is_active, tuning_trials, tuned_at "
                                 "FROM model_configs ORDER BY config_id")).fetchall()
    assert [(r[1], bool(r[2])) for r in rows] == [("parameter", True), ("tuned", False), ("tuned", True)]
    assert rows[1][0] == first and rows[2][3] == 5 and rows[2][4] is not None
    with msft.connect() as conn:  # beide Herkünfte aktiv nebeneinander (Training/Auswahl)
        active = conn.execute(text("SELECT name FROM model_configs WHERE is_active = true "
                                   "ORDER BY config_id")).scalars().all()
    assert active == ["default", "tuned_MSFT_2"]


def test_insert_tuned_rejects_parameter_origin_and_missing_metadata(msft, settings):
    repo = ModelConfigRepository()
    with pytest.raises(ValueError):
        repo.insert_tuned(1, make_definition("x", {**settings.forecast.defaults,
                                                   "target_column": "adj_close"}), tuning_meta())
    with pytest.raises(ValueError):
        repo.insert_tuned(1, tuned_definition(settings, "t"), {"tuned_at": "x"})


def test_sync_leaves_tuned_config_untouched(msft, settings):
    repo = ModelConfigRepository()
    tuned = repo.insert_tuned(1, tuned_definition(settings, "tuned_MSFT_1"), tuning_meta())
    repo.sync(1, [])  # alle Standardkonfigurationen entfernt
    assert repo.active_tuned(1) == [(tuned, "tuned_MSFT_1")]


def test_deactivate_tuned_command(msft, settings):
    repo = ModelConfigRepository()
    tuned = repo.insert_tuned(1, tuned_definition(settings, "tuned_MSFT_1"), tuning_meta())
    with msft.begin() as conn:
        version = insert_version(conn, tuned, is_full_fit=True, is_active=True)
    assert deactivate_tuned_command("msft", input_fn=answer("no")) == 1
    assert repo.active_tuned(1) != []
    assert deactivate_tuned_command("MSFT", input_fn=answer("MSFT")) == 0
    assert repo.active_tuned(1) == []
    assert count(msft, "model_configs", "origin = 'parameter' AND is_active = true") == 1
    # aktive Version bleibt bis zum nächsten Forecast-Lauf (N6)
    assert count(msft, "model_versions", "version_id = :v AND is_active = true", v=version) == 1
    assert deactivate_tuned_command("MSFT", input_fn=answer("MSFT")) == 1  # nichts mehr aktiv
    assert deactivate_tuned_command("NOPE", input_fn=answer("NOPE")) == 1


# --- Views der Holdout-Bewertung (F-08.04, Q5c-Nachtrag) ---------------------------------------

@pytest.fixture
def evaluations(test_db):
    """MSFT mit zwei Konfigurationen (adj_close/close als Ziel), je eine Bewertungsversion mit
    Holdout über 3 Handelstage (inkl. Lücke 2024-07-04), Full-Fit der ersten ist aktiv."""
    days = ["2024-07-02", "2024-07-03", "2024-07-05"]
    with test_db.begin() as conn:
        conn.execute(text("INSERT INTO assets (asset_id, ticker, forecast_flag) VALUES (1, 'MSFT', true)"))
        for i, d in enumerate(["2024-07-01"] + days):
            conn.execute(text("INSERT INTO price_features (asset_id, date, adj_close, close) "
                              "VALUES (1, :d, :a, :c)"), {"d": d, "a": 100.0 + i, "c": 200.0 + i})
        c1 = insert_config(conn, 1, "default", target_column="adj_close")
        c2 = insert_config(conn, 1, "other", target_column="close", origin="tuned")
        v1 = insert_version(conn, c1, rmse=0.5)
        v2 = insert_version(conn, c2, rmse=2.0)
        insert_version(conn, c1, is_full_fit=True, is_active=True, evaluated_version_id=v1)
        for step, d in enumerate(days, start=1):
            insert_forecast(conn, v1, 1, "holdout", "2024-07-01", d, step, 100.0 + step + 0.5)
            insert_forecast(conn, v2, 1, "holdout", "2024-07-01", d, step, 200.0 + step - 2.0)
            insert_forecast(conn, v1, 1, "future", "2024-07-05", f"2024-07-{8 + step:02d}", step, 1.0)
    return test_db, v1, v2


def test_holdout_views_exist(test_db):
    assert {"v_model_evaluations", "v_holdout_evaluation"} <= set(list_views())


def test_model_evaluations_lists_all_evaluated_versions(evaluations):
    engine, v1, v2 = evaluations
    df = pd.read_sql(text("SELECT * FROM v_model_evaluations ORDER BY version_id"), engine)
    assert df["version_id"].tolist() == [v1, v2]  # kein Full-Fit
    assert df["config_name"].tolist() == ["default", "other"]
    assert df["origin"].tolist() == ["parameter", "tuned"]
    assert df["is_selected"].astype(bool).tolist() == [True, False]
    assert df["ticker"].unique().tolist() == ["MSFT"]


def test_holdout_evaluation_joins_actual_of_target_column(evaluations):
    engine, v1, v2 = evaluations
    df = pd.read_sql(text("SELECT * FROM v_holdout_evaluation ORDER BY version_id, horizon_step"), engine)
    assert len(df) == 6  # nur holdout, keine future-Zeilen
    first, second = df[df.version_id == v1], df[df.version_id == v2]
    assert first["actual_value"].tolist() == [101.0, 102.0, 103.0]   # adj_close
    assert second["actual_value"].tolist() == [201.0, 202.0, 203.0]  # close
    rmse = lambda g: math.sqrt(((g.predicted_value - g.actual_value) ** 2).mean())
    assert rmse(first) == pytest.approx(0.5) and rmse(second) == pytest.approx(2.0)
