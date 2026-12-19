"""I-Tests: Schema-Initialisierung und gestufter Neuaufbau (F-X.01, Q8, E-10)."""

import pytest
from sqlalchemy import text

from db import init_tables
from misc.schema_utils import init_schema, list_tables, list_views
import run_maintenance

EXPECTED_TABLES = {"assets", "raw_prices", "price_features", "return_features"}


def _count(engine, table):
    with engine.connect() as conn:
        return conn.execute(text(f"SELECT COUNT(*) FROM {table}")).scalar_one()


@pytest.fixture
def filled_db(test_db):
    with test_db.begin() as conn:
        conn.execute(text("INSERT INTO assets (ticker) VALUES ('4GLD.DE')"))
        conn.execute(text(
            "INSERT INTO raw_prices (asset_id, date, adj_close) VALUES (1, '2024-01-02', 50.0)"
        ))
        conn.execute(text(
            "INSERT INTO price_features (asset_id, date, adj_close) VALUES (1, '2024-01-02', 50.0)"
        ))
        conn.execute(text(
            "INSERT INTO return_features (asset_id, date, return_vola) VALUES (1, '2024-01-02', 0.1)"
        ))
        conn.execute(text("CREATE VIEW v_test AS SELECT ticker FROM assets"))
    return test_db


def test_schema_creates_all_tables(test_db):
    assert EXPECTED_TABLES <= set(list_tables())


def test_init_schema_twice_keeps_data(filled_db):
    init_tables.run()
    init_tables.run()
    for table in EXPECTED_TABLES:
        assert _count(filled_db, table) == 1, table


def test_missing_sql_dir_is_skipped(test_db, tmp_path):
    init_schema([tmp_path / "does_not_exist"])  # kein FileNotFoundError


def test_every_registered_table_exists_in_schema(test_db):
    registered = set(init_tables.DERIVED_TABLES + init_tables.RAW_TABLES
                     + init_tables.MASTER_TABLES + init_tables.HISTORY_TABLES)
    assert registered == set(list_tables())


def test_tables_for_scope_order():
    existing = ["assets", "raw_prices", "price_features", "return_features", "stock_infos", "extra"]
    assert init_tables.tables_for_scope("derived", existing) == ["price_features", "return_features"]
    assert init_tables.tables_for_scope("raw", existing) == [
        "price_features", "return_features", "raw_prices"]
    assert init_tables.tables_for_scope("all", existing) == [
        "price_features", "return_features", "stock_infos", "raw_prices", "assets", "extra"]
    with pytest.raises(ValueError):
        init_tables.tables_for_scope("everything", existing)


def test_reset_derived_keeps_raw_and_assets(filled_db):
    dropped = init_tables.reset_schema("derived")
    assert dropped == ["price_features", "return_features", "fundamentals", "ma_strategy"]
    assert _count(filled_db, "assets") == 1
    assert _count(filled_db, "raw_prices") == 1
    assert _count(filled_db, "price_features") == 0
    assert _count(filled_db, "return_features") == 0
    assert EXPECTED_TABLES <= set(list_tables())
    assert "v_test" not in list_views()  # Views werden immer neu angelegt


def test_reset_raw_keeps_assets(filled_db):
    # asset_id bleibt stabil, damit Historie nicht auf falsche Assets zeigt (Q20n, P-05)
    dropped = init_tables.reset_schema("raw")
    assert "assets" not in dropped
    assert _count(filled_db, "assets") == 1
    for table in ["raw_prices", "price_features", "return_features"]:
        assert _count(filled_db, table) == 0, table


def test_reset_raw_keeps_history_consistent(filled_db):
    with filled_db.begin() as conn:
        conn.execute(text(
            "INSERT INTO stock_infos (asset_id, as_of_date, measure, value) "
            "VALUES (1, '2026-12-12', 'trailingPE', 20.0)"
        ))
    init_tables.reset_schema("raw")
    with filled_db.connect() as conn:
        ticker = conn.execute(text(
            "SELECT a.ticker FROM stock_infos s JOIN assets a USING (asset_id)"
        )).scalar_one()
    assert ticker == "4GLD.DE"


def test_reset_all_drops_assets_after_history(filled_db):
    dropped = init_tables.reset_schema("all")
    assert dropped.index("stock_infos") < dropped.index("assets")
    assert dropped.index("pipeline_runs") < dropped.index("assets")
    for table in EXPECTED_TABLES:
        assert _count(filled_db, table) == 0, table


def test_reset_all_drops_unregistered_tables(filled_db):
    with filled_db.begin() as conn:
        conn.execute(text("CREATE TABLE extra (x INTEGER)"))
    init_tables.reset_schema("all")
    assert "extra" not in list_tables()
    assert EXPECTED_TABLES <= set(list_tables())


# --- run_maintenance.py reset-schema ------------------------------------------

def test_maintenance_requires_scope():
    with pytest.raises(SystemExit):
        run_maintenance._build_parser().parse_args(["reset-schema"])


def test_maintenance_parses_scope():
    args = run_maintenance._build_parser().parse_args(["reset-schema", "--raw"])
    assert args.scope == "raw"


def test_maintenance_aborts_without_confirmation(filled_db):
    result = run_maintenance.reset_schema_command("raw", input_fn=lambda _: "ja")
    assert result == 1
    assert _count(filled_db, "assets") == 1


def test_maintenance_resets_after_confirmation(filled_db):
    result = run_maintenance.reset_schema_command("derived", input_fn=lambda _: "derived")
    assert result == 0
    assert _count(filled_db, "price_features") == 0
    assert _count(filled_db, "assets") == 1


def test_feature_tables_match_target_schema(test_db):
    """AP 07 (MIGRATION_PLAN Kap. 2): `price` entfällt, `return` → `daily_returns` (Q12)."""
    from sqlalchemy import inspect

    columns = lambda t: [c["name"] for c in inspect(test_db).get_columns(t)]
    assert columns("price_features") == [
        "asset_id", "date", "open", "high", "low", "close", "adj_close", "volume",
        "sma_short", "sma_long", "ema_short", "ema_long", "rsi", "macd", "atr", "obv",
        "sma_opt_short", "sma_opt_long"]
    assert columns("return_features") == ["asset_id", "date", "daily_returns", "return_vola"]


def test_ma_strategy_matches_target_schema(test_db):
    """AP 09 (MIGRATION_PLAN Kap. 2, Q4, Q4c): eine Zeile je Asset, abgeleitete Tabelle (J4)."""
    from sqlalchemy import inspect

    insp = inspect(test_db)
    assert [c["name"] for c in insp.get_columns("ma_strategy")] == [
        "asset_id", "sma_short_window", "sma_long_window", "market_return", "strategy_return",
        "outperformance", "use_train", "train_ratio", "sample_start", "sample_end", "optimized_at"]
    assert insp.get_pk_constraint("ma_strategy")["constrained_columns"] == ["asset_id"]
    assert "ma_strategy" in init_tables.DERIVED_TABLES


def test_model_configs_matches_target_schema(test_db):
    """AP 10 (MIGRATION_PLAN Kap. 2, Q19e, Q19g, Q19h): Historientabelle, eindeutig je Asset,
    Name und Fingerabdruck, Herkunft geprüft."""
    import pytest
    import sqlalchemy
    from sqlalchemy import inspect, text

    insp = inspect(test_db)
    assert [c["name"] for c in insp.get_columns("model_configs")] == [
        "config_id", "asset_id", "name", "origin", "fingerprint", "definition", "model_type",
        "target_column", "features", "sequence_length", "scaler", "data_start", "seed", "is_active",
        "created_at", "tuned_at", "tuning_data_end", "tuning_search_space", "tuning_best_val_loss",
        "tuning_trials"]
    assert insp.get_pk_constraint("model_configs")["constrained_columns"] == ["config_id"]
    assert "model_configs" in init_tables.HISTORY_TABLES
    row = ("INSERT INTO model_configs (asset_id, name, origin, fingerprint, definition, model_type, "
           "target_column, features, sequence_length, scaler, data_start, seed, is_active, created_at) "
           "VALUES (1, 'default', :origin, 'abc', '{}', 'OneStepLSTM', 'adj_close', '[]', 20, "
           "'StandardScaler', '2020-01-01', 42, true, '2026-01-01 00:00:00')")
    with test_db.begin() as conn:
        conn.execute(text(row), {"origin": "parameter"})
    with pytest.raises(sqlalchemy.exc.IntegrityError):
        with test_db.begin() as conn:
            conn.execute(text(row), {"origin": "parameter"})  # UNIQUE (asset_id, name, fingerprint)
    with pytest.raises(sqlalchemy.exc.IntegrityError):
        with test_db.begin() as conn:
            conn.execute(text(row.replace("'abc'", "'def'")), {"origin": "manual"})  # CHECK origin


def test_model_versions_and_forecasts_match_target_schema(test_db):
    """AP 11a (MIGRATION_PLAN Kap. 2, Q5, Q7, Q19a, Q19f, Q20k, M3): Historientabellen,
    Prognose-PK (version_id, as_of_date, target_date), kind geprüft, Dashboard-Views angelegt."""
    import sqlalchemy
    from sqlalchemy import inspect

    insp = inspect(test_db)
    assert [c["name"] for c in insp.get_columns("model_versions")] == [
        "version_id", "config_id", "parent_version_id", "evaluated_version_id", "is_full_fit",
        "data_start", "data_end", "prediction_days", "trained_at", "best_epoch", "rmse", "mae", "mape",
        "eval_start", "eval_end", "eval_n_obs", "artifact_dir", "training_log_path",
        "evaluation_log_path", "artifacts_removed", "is_active", "activated_at"]
    assert [c["name"] for c in insp.get_columns("forecasts")] == [
        "version_id", "asset_id", "kind", "as_of_date", "target_date", "horizon_step",
        "predicted_value", "created_at"]
    assert insp.get_pk_constraint("forecasts")["constrained_columns"] == [
        "version_id", "as_of_date", "target_date"]
    assert "idx_forecasts_asset_kind_target" in {i["name"] for i in insp.get_indexes("forecasts")}
    assert list(init_tables.HISTORY_TABLES[:3]) == ["forecasts", "model_versions", "model_configs"]
    assert {"v_active_model", "v_latest_future_forecast", "v_forecast_backtest"} <= set(list_views())
    with test_db.begin() as conn:
        conn.execute(text("INSERT INTO assets (asset_id, ticker) VALUES (1, 'MSFT')"))
    with pytest.raises(sqlalchemy.exc.IntegrityError):
        with test_db.begin() as conn:
            conn.execute(text(
                "INSERT INTO forecasts VALUES (1, 1, 'other', '2024-01-01', '2024-01-02', 1, 1.0, 'x')"))


def test_reset_all_with_forecast_history_and_views(test_db):
    """Neuaufbau „all“ löscht Prognosen vor Versionen und Konfigurationen; Views werden neu angelegt."""
    with test_db.begin() as conn:
        conn.execute(text("INSERT INTO assets (asset_id, ticker) VALUES (1, 'MSFT')"))
        conn.execute(text(
            "INSERT INTO model_configs (config_id, asset_id, name, origin, fingerprint, definition, "
            "model_type, target_column, features, sequence_length, scaler, data_start, seed, is_active, "
            "created_at) VALUES (1, 1, 'd', 'parameter', 'f', '{}', 'OneStepLSTM', 'adj_close', '[]', 5, "
            "'StandardScaler', '2020-01-01', 42, true, 'x')"))
        conn.execute(text(
            "INSERT INTO model_versions (version_id, config_id, is_full_fit, data_start, data_end, "
            "prediction_days, trained_at) VALUES (1, 1, true, '2024-01-01', '2024-06-28', 10, 'x')"))
        conn.execute(text(
            "INSERT INTO forecasts VALUES (1, 1, 'future', '2024-06-28', '2024-07-01', 1, 1.0, 'x')"))
    dropped = init_tables.reset_schema("all")
    assert dropped.index("forecasts") < dropped.index("model_versions") < dropped.index("model_configs")
    for table in ("forecasts", "model_versions", "model_configs", "assets"):
        assert _count(test_db, table) == 0
    assert "v_active_model" in list_views()
