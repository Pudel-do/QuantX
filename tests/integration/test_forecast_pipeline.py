"""I-Tests AP 11a: Forecast-Pipeline als protokollierter, idempotenter Lauf mit Training
(F-07.09, F-07.10, F-08.01, F-08.02, F-08.05, F-09.02–F-09.07, F-09.09, F-09.10; M1–M7).

Kleines Netz (1 LSTM-Schicht, 4 Neuronen, 2 Epochen, Seed 42), synthetische Modelldaten
(80 Handelstage), Artefakte unter `tmp_path` (MODELS_DIR umgelenkt). Kein Zugriff auf
`db/data.db`, Yahoo oder FMP.
"""

import logging

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import text

from config.settings import build_settings
from db.repositories.pipeline_runs import PipelineRunRepository
from misc.schema_utils import replace_for_asset
from pipeline.forecast import refit
from run_forecast_pipeline import DataRunNotSuccessful, build_parser, main, run_forecast_pipeline

pytestmark = pytest.mark.slow

PRED_DAYS = 10
N_DAYS = 80
TINY_NET = {"features": ["rsi", "atr"], "sequence_length": 5, "n_layers": 1, "neurons": [4],
            "drop_rates": [0.0], "drop_rates_recurrent": [0.0], "epochs": 2, "patience": 1,
            "batch_size": 16, "learning_rate": 0.01}


def make_settings(template_params, constants, prediction_days=PRED_DAYS, configs=None):
    params = template_params
    params["forecast"]["prediction_days"] = prediction_days
    params["forecast"]["defaults"].update(TINY_NET)
    params["forecast"]["configs"] = configs or [{"name": "default"}]
    return build_settings(params, constants)


def write_prices(asset_id, n=N_DAYS):
    rng = np.random.default_rng(asset_id)
    idx = pd.bdate_range("2024-01-01", periods=n)
    t = np.arange(n, dtype=float)
    close = 100 + t + rng.normal(0, 0.5, n)
    replace_for_asset("price_features", asset_id, pd.DataFrame({
        "asset_id": asset_id, "date": idx.strftime("%Y-%m-%d"), "adj_close": close,
        "close": close * 1.01, "rsi": 50 + 10 * np.sin(t / 5), "atr": 1 + 0.01 * t}))
    return idx


def successful_data_run():
    runs = PipelineRunRepository()
    runs.finish(runs.start("data"), "success")


@pytest.fixture
def env(test_db, tmp_path, monkeypatch):
    monkeypatch.setattr(refit, "MODELS_DIR", tmp_path / "models")
    with test_db.begin() as conn:
        conn.execute(text("INSERT INTO assets (asset_id, ticker, forecast_flag) VALUES "
                          "(1, 'MSFT', true), (2, 'NFLX', true), (3, 'IWDA.L', false)"))
    for asset_id in (1, 2, 3):
        write_prices(asset_id)
    successful_data_run()
    return test_db


def query(engine, sql, **params):
    return pd.read_sql(text(sql), engine, params=params)


def count(engine, table):
    return int(query(engine, f"SELECT COUNT(*) AS n FROM {table}")["n"].iloc[0])


# --- erster Lauf ----------------------------------------------------------------------------

def test_first_run_trains_evaluates_activates_and_forecasts(env, settings_factory, tmp_path):
    """A-12/A-13: Bewertungsversion plus Full-Fit bis zum letzten Datentag, Kennzahlen übernommen."""
    run_id = run_forecast_pipeline(settings_factory())

    runs = query(env, "SELECT pipeline, status FROM pipeline_runs WHERE run_id = :r", r=run_id)
    assert runs.values.tolist() == [["forecast", "success"]]

    versions = query(env, "SELECT * FROM model_versions ORDER BY version_id")
    assert len(versions) == 4  # je Asset mit forecast_flag: Bewertungsversion + Full-Fit
    assert set(query(env, "SELECT DISTINCT asset_id FROM model_configs")["asset_id"]) == {1, 2}
    last_day = pd.bdate_range("2024-01-01", periods=N_DAYS)[-1].strftime("%Y-%m-%d")

    for asset_id in (1, 2):
        rows = query(env, "SELECT v.* FROM model_versions v JOIN model_configs c USING (config_id) "
                          "WHERE c.asset_id = :a ORDER BY v.version_id", a=asset_id)
        ev, full = rows.iloc[0], rows.iloc[1]
        assert not ev["is_full_fit"] and full["is_full_fit"]
        assert full["evaluated_version_id"] == ev["version_id"]
        assert ev["data_end"] == full["data_end"] == last_day
        assert ev["prediction_days"] == PRED_DAYS
        assert ev["eval_end"] == last_day and ev["eval_n_obs"] == PRED_DAYS
        assert np.isfinite(ev["rmse"]) and ev["rmse"] > 0
        for col in ("rmse", "mae", "mape", "eval_start", "eval_end", "best_epoch"):
            assert full[col] == ev[col]  # Kennzahlen übernommen (Q19d)
        assert 1 <= ev["best_epoch"] <= 2
        assert bool(full["is_active"]) and not bool(ev["is_active"])
        assert full["activated_at"] is not None
        for path in (ev["artifact_dir"], full["artifact_dir"]):
            directory = refit.resolve_path(path)
            assert directory.is_relative_to(tmp_path / "models")
            assert (directory / "model.keras").is_file() and (directory / "scalers.joblib").is_file()
        assert refit.resolve_path(ev["training_log_path"]).is_dir()

        holdout = query(env, "SELECT * FROM forecasts WHERE version_id = :v ORDER BY horizon_step",
                        v=int(ev["version_id"]))
        assert len(holdout) == PRED_DAYS and set(holdout["kind"]) == {"holdout"}
        assert holdout["target_date"].iloc[-1] == last_day

        future = query(env, "SELECT * FROM forecasts WHERE version_id = :v ORDER BY horizon_step",
                       v=int(full["version_id"]))
        assert len(future) == PRED_DAYS and set(future["kind"]) == {"future"}
        assert set(future["as_of_date"]) == {last_day}
        assert future["horizon_step"].tolist() == list(range(1, PRED_DAYS + 1))
        assert future["target_date"].iloc[0] > last_day

    active = query(env, "SELECT asset_id, version_id FROM v_active_model ORDER BY asset_id")
    assert active["asset_id"].tolist() == [1, 2]
    latest = query(env, "SELECT DISTINCT asset_id, version_id FROM v_latest_future_forecast")
    assert sorted(latest["version_id"]) == sorted(active["version_id"])


def test_second_run_writes_nothing(env, settings_factory, caplog):
    settings = settings_factory()
    run_forecast_pipeline(settings)
    before = {t: count(env, t) for t in ("model_versions", "forecasts", "model_configs")}
    caplog.set_level(logging.INFO, logger="pipeline.forecast.refit")
    run_forecast_pipeline(settings)
    assert {t: count(env, t) for t in before} == before
    assert caplog.text.count("already exists, nothing written") == 2
    assert "training evaluation version" not in caplog.text


# --- Neutraining bei Bedarf (F-09.04, Q19i, M2) -----------------------------------------------

def test_new_data_creates_new_versions_with_parent(env, settings_factory):
    settings = settings_factory()
    run_forecast_pipeline(settings, tickers=["MSFT"])
    old = query(env, "SELECT * FROM model_versions ORDER BY version_id")
    write_prices(1, n=N_DAYS + 3)
    run_forecast_pipeline(settings, tickers=["MSFT"])

    rows = query(env, "SELECT * FROM model_versions ORDER BY version_id")
    assert len(rows) == 4
    def records(df):  # NULL einheitlich als None, unabhängig vom dtype
        # `artifacts_removed` setzt die Aufbewahrung (AP 11b, F-09.08), eigene Prüfung unten
        df = df.drop(columns=["is_active", "artifacts_removed"]).reset_index(drop=True).astype(object)
        return df.where(df.notna(), None).to_dict("records")

    assert records(rows.iloc[:2]) == records(old)  # alte Versionen bleiben unverändert
    # Vorlage `model_files_keep` = 3: nur die Dateien der ältesten Version sind entfernt
    assert rows["artifacts_removed"].astype(bool).tolist() == [True, False, False, False]
    new_ev, new_full = rows.iloc[2], rows.iloc[3]
    assert new_ev["parent_version_id"] == old.iloc[0]["version_id"]
    assert new_full["parent_version_id"] == old.iloc[1]["version_id"]
    assert new_full["evaluated_version_id"] == new_ev["version_id"]
    assert rows["is_active"].astype(bool).tolist() == [False, False, False, True]
    assert new_ev["data_end"] > old.iloc[0]["data_end"]
    # beide Prognosen bleiben erhalten (Historie, Q20k)
    assert query(env, "SELECT COUNT(DISTINCT as_of_date) AS n FROM forecasts WHERE kind = 'future'"
                 )["n"].iloc[0] == 2


def test_changed_horizon_triggers_refit(env, template_params, constants):
    run_forecast_pipeline(make_settings(template_params, constants), tickers=["MSFT"])
    run_forecast_pipeline(make_settings(template_params, constants, prediction_days=5),
                          tickers=["MSFT"])
    rows = query(env, "SELECT prediction_days, is_full_fit, is_active FROM model_versions "
                      "ORDER BY version_id")
    assert rows["prediction_days"].tolist() == [10, 10, 5, 5]
    assert rows["is_active"].astype(bool).tolist() == [False, False, False, True]
    future = query(env, "SELECT COUNT(*) AS n FROM forecasts f JOIN model_versions v USING (version_id) "
                        "WHERE f.kind = 'future' AND v.is_active")
    assert future["n"].iloc[0] == 5


def test_force_refit_creates_new_versions_without_new_data(env, settings_factory):
    settings = settings_factory()
    run_forecast_pipeline(settings, tickers=["MSFT"])
    run_forecast_pipeline(settings, tickers=["MSFT"], force_refit=True)
    rows = query(env, "SELECT * FROM model_versions ORDER BY version_id")
    assert len(rows) == 4
    assert rows.iloc[2]["parent_version_id"] == rows.iloc[0]["version_id"]
    assert rows["data_end"].nunique() == 1
    assert rows["is_active"].astype(bool).tolist() == [False, False, False, True]
    # A-12 (Regressionsprüfung Y3): gleiche Konfiguration, Daten und Seed → gleiche Kennzahlen
    # (Neutraining von Grund auf, Seed vor jedem Fit; Toleranz für Gleitkomma-Reihenfolgen der CPU)
    old_eval, new_eval = rows.iloc[0], rows.iloc[2]
    assert new_eval["best_epoch"] == old_eval["best_epoch"]
    for col in ("rmse", "mae", "mape"):
        assert new_eval[col] == pytest.approx(old_eval[col], rel=1e-4), col


def test_missing_future_forecast_is_recovered_from_artifacts(env, settings_factory, caplog):
    """M2: Abbruch nach dem Full-Fit → nächster Lauf lädt die Artefakte und schreibt nur die Prognose."""
    settings = settings_factory()
    run_forecast_pipeline(settings, tickers=["MSFT"])
    expected = query(env, "SELECT target_date, predicted_value FROM forecasts WHERE kind = 'future' "
                          "ORDER BY horizon_step")
    with env.begin() as conn:
        conn.execute(text("DELETE FROM forecasts WHERE kind = 'future'"))
    caplog.set_level(logging.INFO, logger="pipeline.forecast.refit")
    run_forecast_pipeline(settings, tickers=["MSFT"])
    assert count(env, "model_versions") == 2  # kein Neutraining
    assert "training" not in caplog.text and "full fit" not in caplog.text
    recovered = query(env, "SELECT target_date, predicted_value FROM forecasts WHERE kind = 'future' "
                           "ORDER BY horizon_step")
    pd.testing.assert_frame_equal(recovered, expected, rtol=1e-5)


def test_selection_takes_minimal_rmse_of_several_configs(env, template_params, constants):
    settings = make_settings(template_params, constants,
                             configs=[{"name": "default"}, {"name": "seq4", "sequence_length": 4},
                                      {"name": "lr", "learning_rate": 0.05}])
    run_forecast_pipeline(settings, tickers=["MSFT"])
    evals = query(env, "SELECT version_id, rmse, eval_end FROM model_versions WHERE NOT is_full_fit")
    assert len(evals) == 3 and evals["eval_end"].nunique() == 1
    best = evals.sort_values(["rmse", "version_id"]).iloc[0]
    active = query(env, "SELECT evaluated_version_id FROM model_versions WHERE is_active")
    assert active["evaluated_version_id"].tolist() == [best["version_id"]]
    assert count(env, "model_versions") == 4  # nur ein Full-Fit (der gewählten Version)


# --- Auswahl der Assets, Deaktivierung, Laufbedingungen ---------------------------------------

def test_ticker_option_limits_assets(env, settings_factory, caplog):
    caplog.set_level(logging.WARNING, logger="pipeline.forecast.refit")
    run_forecast_pipeline(settings_factory(), tickers=["nflx", "IWDA.L"])
    assert set(query(env, "SELECT DISTINCT asset_id FROM model_configs")["asset_id"]) == {2}
    assert "Ticker IWDA.L has no forecast_flag or is unknown, skipped" in caplog.text


def test_forecast_flag_false_deactivates_for_all_assets(env, settings_factory):
    """F-09.09, M7: auch bei `--ticker` werden alle Assets ohne forecast_flag deaktiviert."""
    settings = settings_factory()
    run_forecast_pipeline(settings)
    with env.begin() as conn:
        conn.execute(text("UPDATE assets SET forecast_flag = false WHERE asset_id = 2"))
    run_forecast_pipeline(settings, tickers=["MSFT"])
    active = query(env, "SELECT asset_id FROM v_active_model")
    assert active["asset_id"].tolist() == [1]
    assert count(env, "forecasts") > 0  # Historie bleibt


def test_short_history_skips_config(env, settings_factory, caplog):
    write_prices(2, n=40)  # min. 52 Zeilen bei seq 5, train_ratio .75, Horizont 10 (L4)
    caplog.set_level(logging.WARNING, logger="pipeline.forecast.refit")
    run_forecast_pipeline(settings_factory(), tickers=["NFLX"])
    assert count(env, "model_versions") == 0 and count(env, "forecasts") == 0
    assert "40 rows, at least 52 needed, config skipped" in caplog.text
    assert "no current evaluated model version" in caplog.text


@pytest.mark.parametrize("status", ["failed", "running", None])
def test_requires_successful_latest_data_run(test_db, tmp_path, monkeypatch, settings_factory, status):
    """M4: neuester Datenlauf fehlt oder nicht erfolgreich → Forecast-Lauf `failed`, nichts trainiert."""
    monkeypatch.setattr(refit, "MODELS_DIR", tmp_path / "models")
    runs = PipelineRunRepository()
    runs.finish(runs.start("data"), "success")
    if status is None:
        with test_db.begin() as conn:
            conn.execute(text("DELETE FROM pipeline_runs"))
    else:
        run_id = runs.start("data")
        if status != "running":
            runs.finish(run_id, status)
    with pytest.raises(DataRunNotSuccessful):
        run_forecast_pipeline(settings_factory())
    forecast_runs = query(test_db, "SELECT status FROM pipeline_runs WHERE pipeline = 'forecast'")
    assert forecast_runs["status"].tolist() == ["failed"]
    assert count(test_db, "model_versions") == 0


def test_main_returns_1_without_successful_data_run(test_db, monkeypatch, settings_factory):
    monkeypatch.setattr("config.settings.load_settings", settings_factory)
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: None)
    assert main([]) == 1


def test_parser_options():
    args = build_parser().parse_args(["--ticker", "MSFT", "NFLX", "--force-refit"])
    assert args.ticker == ["MSFT", "NFLX"] and args.force_refit is True
    args = build_parser().parse_args([])
    assert args.ticker is None and args.force_refit is False


def test_failure_removes_artifacts_and_writes_nothing(env, settings_factory, monkeypatch, tmp_path):
    """M3: Fehler nach dem Training → keine Versionszeile, keine Prognosen, kein Artefaktordner."""
    from core.models import OneStepLSTM

    def broken(self, data):
        raise RuntimeError("Holdout kaputt")

    monkeypatch.setattr(OneStepLSTM, "evaluate_holdout", broken)
    run_forecast_pipeline(settings_factory(), tickers=["MSFT"])  # Fehler je Asset, Lauf erfolgreich
    assert count(env, "model_versions") == 0 and count(env, "forecasts") == 0
    models = tmp_path / "models"
    assert not models.exists() or not any(models.rglob("model.keras"))
    assert not models.exists() or not any(p.is_dir() for p in (models / "MSFT").glob("*"))


@pytest.fixture
def settings_factory(template_params, constants):
    return lambda: make_settings(template_params, constants)
