"""U-Tests AP 11a ohne Training: Holdout-Ausrichtung, Bedarfsprüfung, Auswahl, Aktivierung,
Prognosen und Views (F-08.01, F-08.05, F-09.04, F-09.06, F-07.09; Q19a, Q19f, Q19i, Q20k;
A-15, A-18; Entscheidungen M1, M5)."""

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import text

from core.model_configs import make_definition
from core.models import OneStepLSTM
from db.repositories.forecasts import ForecastRepository, forecast_rows
from db.repositories.model_versions import ModelVersionRepository, Version
from misc.schema_utils import replace_for_asset
from pipeline.forecast.refit import choose_candidate, needs_training

TARGET = "adj_close"


def config(**changes):
    raw = {"model_type": "OneStepLSTM", "data_start": "2020-01-01", "features": ["rsi", "atr"],
           "sequence_length": 5, "train_ratio": 0.75, "scaler": "StandardScaler", "n_layers": 1,
           "neurons": [4], "drop_rates": [0.0], "drop_rates_recurrent": [0.0],
           "dense_activation": "linear", "optimizer": "adam", "learning_rate": 0.01, "epochs": 2,
           "patience": 1, "batch_size": 16, "seed": 42, "target_column": TARGET}
    raw.update(changes)
    return make_definition("test", raw)


def version(**values):
    base = dict(version_id=1, config_id=1, parent_version_id=None, evaluated_version_id=None,
                is_full_fit=False, data_start="2024-01-01", data_end="2024-06-28", prediction_days=10,
                trained_at="x", best_epoch=3, rmse=1.0, mae=1.0, mape=0.01, eval_start="2024-06-17",
                eval_end="2024-06-28", eval_n_obs=10, artifact_dir=None, training_log_path=None,
                evaluation_log_path=None, artifacts_removed=False, is_active=False, activated_at=None)
    base.update(values)
    return Version(**base)


# --- Holdout-Ausrichtung (Q19a, A-15) --------------------------------------------------------

class RampNet:
    """„Perfekter“ Prognostiker für lineare Reihen: nächster Wert = letzter + (letzter − vorletzter)."""

    def __call__(self, seq, training=False):
        seq = np.asarray(seq)
        return 2 * seq[:, -1, :] - seq[:, -2, :]


def test_perfect_forecaster_gives_zero_rmse():
    idx = pd.bdate_range("2024-01-01", periods=80)
    t = np.arange(80, dtype=float)
    data = pd.DataFrame({"rsi": 10 + 0.5 * t, "atr": 3 - 0.01 * t, TARGET: 100 + 2 * t}, index=idx)
    model = OneStepLSTM(config(), prediction_days=10)
    model.fit_scalers(model.split(data).train)
    model.model = RampNet()
    forecast, errors = model.evaluate_holdout(data)
    # Toleranz 1e-3: die Rekursion rechnet wie Keras in float32 (Werte um 250 → Rundung ~1e-5);
    # ein Versatz um sequence_length = 5 Tage wie in main ergäbe RMSE = 5 · 2 = 10.
    assert errors["rmse"] == pytest.approx(0.0, abs=1e-3)
    assert errors["n_obs"] == 10
    assert list(forecast["target_date"]) == list(idx[-10:])  # letzte prediction_days Handelstage
    # Kontrolle: Kontext am Ende des Validierungssets (Verhalten main) wäre um 5 Tage versetzt
    val_end = model.split(data).val.iloc[-5:]
    shifted = model.predict(val_end, 10, target_dates=idx[-10:])
    assert shifted["value"].iloc[0] == pytest.approx(data[TARGET].iloc[-15], abs=1e-3)


# --- Bedarfsprüfung (F-09.04, Q19i) ----------------------------------------------------------

def test_needs_training_cases():
    latest = version(data_end="2024-06-28", prediction_days=10)
    assert needs_training(None, "2024-06-28", 10, False) == "initial training"
    assert needs_training(latest, "2024-06-28", 10, False) is None
    assert needs_training(latest, "2024-07-01", 10, False).startswith("new data")
    assert needs_training(latest, "2024-06-28", 20, False).startswith("horizon changed")
    assert needs_training(latest, "2024-06-28", 10, True) == "forced refit"


# --- Auswahl (F-09.06, M1, M5) ---------------------------------------------------------------

def test_choose_candidate_current_data_and_window():
    a = version(version_id=1, config_id=1, rmse=0.5, data_end="2024-06-27", eval_end="2024-06-27")
    b = version(version_id=2, config_id=2, rmse=0.9)
    c = version(version_id=3, config_id=3, rmse=1.1)
    ordered = [b, c, a]  # wie SQL: eval_end ↓, rmse ↑
    current = {1: "2024-06-28", 2: "2024-06-28", 3: "2024-06-28"}
    assert choose_candidate(ordered, current).version_id == 2  # a ist veraltet (M1)
    assert choose_candidate(ordered, {3: "2024-06-28"}).version_id == 3
    assert choose_candidate(ordered, {}) is None


def insert_config(conn, config_id, asset_id=1, active=True):
    conn.execute(text(
        "INSERT INTO model_configs (config_id, asset_id, name, origin, fingerprint, definition, "
        "model_type, target_column, features, sequence_length, scaler, data_start, seed, is_active, "
        "created_at) VALUES (:c, :a, :n, 'parameter', :c, '{}', 'OneStepLSTM', 'adj_close', '[]', 5, "
        "'StandardScaler', '2020-01-01', 42, :act, 'x')"),
        {"c": config_id, "a": asset_id, "n": f"cfg{config_id}", "act": active})


def insert_version(conn, version_id, config_id, rmse, pd_=10, full=False, eval_end="2024-06-28",
                   active=False):
    conn.execute(text(
        "INSERT INTO model_versions (version_id, config_id, is_full_fit, data_start, data_end, "
        "prediction_days, trained_at, rmse, eval_start, eval_end, is_active) VALUES "
        "(:v, :c, :f, '2024-01-01', :e, :pd, 'x', :r, '2024-06-17', :e, :act)"),
        {"v": version_id, "c": config_id, "f": full, "e": eval_end, "pd": pd_, "r": rmse, "act": active})


@pytest.fixture
def assets(test_db):
    with test_db.begin() as conn:
        conn.execute(text("INSERT INTO assets (asset_id, ticker, forecast_flag) VALUES "
                          "(1, '4GLD.DE', true), (2, 'GAGG.MI', false)"))
    return test_db


def test_candidates_sql_against_synthetic_metadata(assets):
    with assets.begin() as conn:
        for cid, active in [(1, True), (2, True), (3, False), (4, True)]:
            insert_config(conn, cid, active=active)
        insert_version(conn, 10, 1, rmse=0.2)              # älter, durch 11 ersetzt
        insert_version(conn, 11, 1, rmse=0.8)              # neueste von cfg1
        insert_version(conn, 12, 2, rmse=0.5)              # neueste von cfg2 → Minimum
        insert_version(conn, 13, 3, rmse=0.1)              # inaktive Konfiguration
        insert_version(conn, 14, 4, rmse=0.3, pd_=20)      # anderer Horizont (Q19i)
        insert_version(conn, 15, 2, rmse=0.05, full=True)  # Full-Fit ist kein Kandidat
    found = ModelVersionRepository().candidates(1, prediction_days=10)
    assert [v.version_id for v in found] == [12, 11]


def test_candidates_tie_smallest_version_id(assets):
    with assets.begin() as conn:
        insert_config(conn, 1)
        insert_config(conn, 2)
        insert_version(conn, 21, 2, rmse=0.5)
        insert_version(conn, 20, 1, rmse=0.5)
    assert [v.version_id for v in ModelVersionRepository().candidates(1, 10)] == [20, 21]


def test_activate_keeps_single_active_version(assets):
    repo = ModelVersionRepository()
    with assets.begin() as conn:
        insert_config(conn, 1)
        insert_version(conn, 1, 1, rmse=0.5, full=True, active=True)
        insert_version(conn, 2, 1, rmse=0.4, full=True)
    assert repo.activate(1, 2) is True
    assert repo.activate(1, 2) is False  # unverändert
    assert repo.active(1).version_id == 2
    assert repo.get(1).is_active is False


def test_deactivate_without_forecast_flag(assets):
    with assets.begin() as conn:
        insert_config(conn, 1, asset_id=1)
        insert_config(conn, 2, asset_id=2)
        insert_version(conn, 1, 1, rmse=0.5, full=True, active=True)
        insert_version(conn, 2, 2, rmse=0.5, full=True, active=True)
    assert ModelVersionRepository().deactivate_without_forecast_flag() == 1
    rows = pd.read_sql("SELECT version_id, is_active FROM model_versions ORDER BY version_id", assets)
    assert rows["is_active"].tolist() == [1, 0]


# --- Prognosen und Views (Q20k, Q19f, A-18) --------------------------------------------------

def future_rows(version_id, as_of, dates, values, asset_id=1):
    df = pd.DataFrame({"horizon_step": range(1, len(dates) + 1), "target_date": pd.to_datetime(dates),
                       "value": values})
    return forecast_rows(df, version_id, asset_id, "future", as_of)


def test_forecast_insert_is_idempotent(assets):
    with assets.begin() as conn:
        insert_config(conn, 1)
        insert_version(conn, 1, 1, rmse=0.5, full=True)
    repo = ForecastRepository()
    rows = future_rows(1, "2024-06-28", ["2024-07-01", "2024-07-02"], [1.0, 2.0])
    with assets.begin() as conn:
        assert repo.insert(conn, rows) == 2
    changed = future_rows(1, "2024-06-28", ["2024-07-01", "2024-07-02"], [9.0, 9.0])
    with assets.begin() as conn:
        assert repo.insert(conn, changed) == 0  # nichts überschrieben
    assert pd.read_sql("SELECT predicted_value FROM forecasts ORDER BY horizon_step", assets
                       )["predicted_value"].tolist() == [1.0, 2.0]
    assert repo.exists(1, "2024-06-28", "future") and not repo.exists(1, "2024-06-28", "holdout")


def test_backtest_view_maps_step_to_trading_day_with_holiday(assets):
    """A-18: Feiertag 2024-07-04 im Horizont → Schritt 3 ↔ 2024-07-05 (nicht Werktag 2024-07-03 + 1)."""
    trading = ["2024-06-28", "2024-07-01", "2024-07-02", "2024-07-03", "2024-07-05"]
    replace_for_asset("price_features", 1, pd.DataFrame(
        {"asset_id": 1, "date": trading, "adj_close": [10.0, 11, 12, 13, 15], "close": [10.0, 11, 12, 13, 15]}))
    with assets.begin() as conn:
        insert_config(conn, 1)
        insert_version(conn, 1, 1, rmse=0.5, full=True, active=True)
        ForecastRepository().insert(conn, future_rows(
            1, "2024-06-28", ["2024-07-01", "2024-07-02", "2024-07-03", "2024-07-04", "2024-07-05"],
            [11.1, 12.1, 13.1, 14.1, 15.1]))
    bt = pd.read_sql("SELECT * FROM v_forecast_backtest ORDER BY horizon_step", assets)
    assert bt["horizon_step"].tolist() == [1, 2, 3, 4]  # Schritt 5 ohne Ist-Kurs
    assert bt["actual_date"].tolist() == ["2024-07-01", "2024-07-02", "2024-07-03", "2024-07-05"]
    assert bt.loc[3, "target_date"] == "2024-07-04"  # Werktag bleibt Anzeige
    assert bt["actual_adj_close"].tolist() == [11.0, 12.0, 13.0, 15.0]


def test_latest_future_forecast_and_active_model_views(assets):
    replace_for_asset("price_features", 1, pd.DataFrame(
        {"asset_id": 1, "date": ["2024-06-27", "2024-06-28"], "adj_close": [9.0, 10.0], "close": [9.5, 10.5]}))
    with assets.begin() as conn:
        insert_config(conn, 1)
        insert_version(conn, 1, 1, rmse=0.5, full=True)
        insert_version(conn, 2, 1, rmse=0.4, full=True, active=True)
        repo = ForecastRepository()
        repo.insert(conn, future_rows(1, "2024-06-27", ["2024-06-28"], [1.0]))
        repo.insert(conn, future_rows(2, "2024-06-28", ["2024-07-01", "2024-07-02"], [2.0, 3.0]))
    latest = pd.read_sql("SELECT * FROM v_latest_future_forecast ORDER BY horizon_step", assets)
    assert latest["version_id"].unique().tolist() == [2]
    assert latest["as_of_date"].unique().tolist() == ["2024-06-28"]
    assert latest["as_of_adj_close"].unique().tolist() == [10.0]
    assert latest["as_of_close"].unique().tolist() == [10.5]
    active = pd.read_sql("SELECT * FROM v_active_model", assets)
    assert active["version_id"].tolist() == [2] and active["config_name"].tolist() == ["cfg1"]
