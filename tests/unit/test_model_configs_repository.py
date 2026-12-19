"""U-Tests AP 10 auf der Test-DB: `ModelConfigRepository.sync` und `read_model_data`
(F-09.01, F-07.01; Q19e, Q19h, Entscheidungen L5, L7)."""

import json

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import text

from core.model_configs import make_definition
from db.repositories.model_configs import ModelConfigRepository
from db.repositories.prices import PriceRepository
from misc.schema_utils import replace_for_asset

TARGET = "adj_close"


@pytest.fixture
def asset(test_db):
    with test_db.begin() as conn:
        conn.execute(text("INSERT INTO assets (asset_id, ticker, forecast_flag) VALUES (1, '4GLD.DE', true)"))
    return 1


def definition(template_params, name="default", **changes):
    raw = {**template_params["forecast"]["defaults"], "target_column": TARGET, **changes}
    return make_definition(name, raw)


def rows(engine):
    return pd.read_sql("SELECT config_id, name, fingerprint, is_active, origin FROM model_configs "
                       "ORDER BY config_id", engine)


def test_sync_creates_and_keeps_unchanged(test_db, asset, template_params):
    repo = ModelConfigRepository()
    d = definition(template_params)
    assert repo.sync(asset, [d]).created == 1
    result = repo.sync(asset, [d])
    assert (result.created, result.unchanged, result.deactivated) == (0, 1, 0)
    stored = rows(test_db)
    assert len(stored) == 1 and stored["is_active"].tolist() == [1]

    meta = pd.read_sql("SELECT * FROM model_configs", test_db).iloc[0]
    assert meta["target_column"] == TARGET
    assert json.loads(meta["features"]) == ["rsi", "atr", "obv", "macd"]
    assert meta["seed"] == 42 and meta["sequence_length"] == 20 and meta["scaler"] == "StandardScaler"
    assert json.loads(meta["definition"]) == d.definition
    assert meta["created_at"] is not None and meta["tuned_at"] is None


def test_changed_definition_deactivates_old_and_creates_new(test_db, asset, template_params):
    repo = ModelConfigRepository()
    old = definition(template_params)
    new = definition(template_params, epochs=10)
    repo.sync(asset, [old])
    result = repo.sync(asset, [new])
    assert (result.created, result.deactivated) == (1, 1)
    stored = rows(test_db)
    assert stored["fingerprint"].tolist() == [old.fingerprint, new.fingerprint]
    assert stored["is_active"].tolist() == [0, 1]


def test_removed_name_becomes_inactive_nothing_deleted(test_db, asset, template_params):
    repo = ModelConfigRepository()
    repo.sync(asset, [definition(template_params), definition(template_params, "second", seed=1)])
    result = repo.sync(asset, [definition(template_params)])
    assert result.deactivated == 1
    stored = rows(test_db)
    assert len(stored) == 2
    assert dict(zip(stored["name"], stored["is_active"])) == {"default": 1, "second": 0}


def test_returning_definition_is_reactivated(test_db, asset, template_params):
    """L7: früherer Fingerabdruck wird reaktiviert, keine neue Zeile; je Name höchstens eine aktiv."""
    repo = ModelConfigRepository()
    a, b = definition(template_params), definition(template_params, epochs=10)
    repo.sync(asset, [a])
    repo.sync(asset, [b])
    result = repo.sync(asset, [a])
    assert (result.reactivated, result.deactivated, result.created) == (1, 1, 0)
    stored = rows(test_db)
    assert len(stored) == 2
    assert stored.loc[stored["is_active"] == 1, "fingerprint"].tolist() == [a.fingerprint]


def test_tuned_configs_are_untouched(test_db, asset, template_params):
    repo = ModelConfigRepository()
    tuned = make_definition("tuned_4GLD.DE_x", {**template_params["forecast"]["defaults"],
                                                "target_column": TARGET, "seed": 3}, origin="tuned")
    with test_db.begin() as conn:
        conn.execute(text(repo._insert_sql()), repo._insert_params(asset, tuned))
    repo.sync(asset, [definition(template_params)])
    repo.sync(asset, [])
    stored = rows(test_db)
    assert dict(zip(stored["origin"], stored["is_active"])) == {"tuned": 1, "parameter": 0}


def test_active_returns_definitions(test_db, asset, template_params):
    repo = ModelConfigRepository()
    d = definition(template_params)
    repo.sync(asset, [d, definition(template_params, "other", seed=5)])
    repo.sync(asset, [d])
    active = repo.active(asset)
    assert [s.config.name for s in active] == ["default"]
    assert active[0].config.fingerprint == d.fingerprint
    assert active[0].config.definition == d.definition


def test_read_model_data_joins_tables_and_checks_columns(test_db, asset):
    dates = ["2024-01-02", "2024-01-03", "2024-01-04"]
    replace_for_asset("price_features", asset, pd.DataFrame(
        {"asset_id": asset, "date": dates, "adj_close": [10.0, 11.0, 12.0], "rsi": [np.nan, 50.0, 60.0]}))
    replace_for_asset("return_features", asset, pd.DataFrame(
        {"asset_id": asset, "date": dates[1:], "daily_returns": [0.1, 0.09]}))
    repo = PriceRepository()
    assert {"rsi", "adj_close", "daily_returns", "return_vola"} <= set(repo.model_data_columns())
    assert "asset_id" not in repo.model_data_columns() and "date" not in repo.model_data_columns()

    df = repo.read_model_data(asset, ["rsi", "daily_returns", "adj_close"], "2024-01-03")
    assert list(df.columns) == ["rsi", "daily_returns", "adj_close"]
    assert list(df.index) == list(pd.to_datetime(dates[1:]))
    assert df["daily_returns"].tolist() == [0.1, 0.09]

    full = repo.read_model_data(asset, ["daily_returns"], "2024-01-01")
    assert np.isnan(full["daily_returns"].iloc[0])  # fehlt in return_features → NaN (L6)
    with pytest.raises(ValueError, match="foo"):
        repo.read_model_data(asset, ["foo"], "2024-01-01")
