"""I-Tests AP 11b (slow): Tuning in der Forecast-Pipeline, Aufbewahrung im Lauf, Holdout-Bewertung
aus der DB (F-07.07, F-08.04, F-09.08; Q5b, Q5c-Nachtrag, Q19e; N1–N4).

Mini-Suchraum (Sequenzlänge 5, 1–2 Schichten mit 4/8 Neuronen), `epochs` 2 als `max_epochs`,
Seed 42, synthetische Modelldaten (80 Handelstage), Artefakte unter `tmp_path`. Tuning-Ergebnisse
sind nicht bitgenau reproduzierbar (Q19g); geprüft werden Struktur und Metadaten.
"""

import json
import logging
import math

import pandas as pd
import pytest
from sqlalchemy import text

from config.settings import build_settings
from pipeline.forecast import refit
from pipeline.forecast.tuning import SearchSpaceError
from run_forecast_pipeline import main, run_forecast_pipeline
from tests.integration.test_forecast_pipeline import (PRED_DAYS, TINY_NET, count, query,
                                                      successful_data_run, write_prices)

pytestmark = pytest.mark.slow

MINI_SPACE = {
    "seq_length": {"type": "choice", "values": [5]},
    "batch_size": {"type": "choice", "values": [16]},
    "num_layers": {"type": "int", "min": 1, "max": 2, "step": 1},
    "units": {"type": "choice", "values": [4, 8]},
    "dropout_rate": {"type": "choice", "values": [0.0]},
    "recurrent_dropout_rate": {"type": "choice", "values": [0.0]},
    "dense_activation": {"type": "choice", "values": ["linear"]},
    "optimizer": {"type": "choice", "values": ["adam", "rmsprop"]},
    "learning_rate": {"type": "float", "min": 0.001, "max": 0.01, "sampling": "log"},
}


@pytest.fixture
def make(template_params, constants):
    def factory(keep=10, space=None):
        params = json.loads(json.dumps(template_params))
        params["forecast"]["prediction_days"] = PRED_DAYS
        params["forecast"]["model_files_keep"] = keep
        params["forecast"]["defaults"].update(TINY_NET)
        params["forecast"]["configs"] = [{"name": "default"}]
        params["forecast"]["tuning_search_space"] = space or MINI_SPACE
        return build_settings(params, constants)
    return factory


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


def configs(engine):
    return query(engine, "SELECT c.*, a.ticker FROM model_configs c JOIN assets a USING (asset_id) "
                         "ORDER BY config_id")


def test_tune_creates_tuned_config_trained_in_same_run(env, make):
    run_forecast_pipeline(make(), tune=["msft"])
    df = configs(env)
    tuned = df[df.origin == "tuned"]
    assert len(tuned) == 1 and tuned.iloc[0]["ticker"] == "MSFT"
    row = tuned.iloc[0]
    assert row["name"].startswith("tuned_MSFT_") and bool(row["is_active"])
    assert row["tuning_trials"] >= 1 and row["tuning_best_val_loss"] > 0
    assert row["tuning_data_end"] == "2024-04-19"  # letzter der 80 Handelstage
    assert json.loads(row["tuning_search_space"]) == MINI_SPACE
    assert row["sequence_length"] == 5 and row["seed"] == 42
    definition = json.loads(row["definition"])
    assert definition["features"] == TINY_NET["features"] and definition["epochs"] == 2
    assert definition["n_layers"] in (1, 2) and set(definition["neurons"]) <= {4, 8}
    # im selben Lauf trainiert und bewertet, Auswahlkandidat (Q19e)
    evals = query(env, "SELECT * FROM v_model_evaluations WHERE ticker = 'MSFT'")
    assert set(evals["config_name"]) == {"default", row["name"]}
    assert count(env, "v_active_model") == 2  # MSFT und NFLX
    assert (df[df.ticker == "NFLX"].origin == "parameter").all()


def test_second_tuning_deactivates_previous(env, make):
    run_forecast_pipeline(make(), tune=["MSFT"])
    run_forecast_pipeline(make(), tune=["MSFT"])
    tuned = configs(env).query("origin == 'tuned'")
    assert len(tuned) == 2
    assert tuned["is_active"].astype(bool).tolist() == [False, True]
    with env.connect() as conn:  # höchstens eine aktive Version je Asset
        per_asset = conn.execute(text(
            "SELECT c.asset_id, COUNT(*) FROM model_versions v JOIN model_configs c USING (config_id) "
            "WHERE v.is_active = true GROUP BY c.asset_id")).fetchall()
    assert all(n == 1 for _, n in per_asset)


def test_tune_skips_asset_without_forecast_flag(env, make, caplog):
    with caplog.at_level(logging.WARNING):
        run_forecast_pipeline(make(), tune=["IWDA.L"])
    assert (configs(env).origin == "parameter").all()
    assert "IWDA.L has no forecast_flag" in caplog.text


def test_tuned_assets_are_added_to_ticker_selection(env, make):
    run_forecast_pipeline(make(), tickers=["NFLX"], tune=["MSFT"])
    trained = query(env, "SELECT DISTINCT a.ticker FROM model_versions v JOIN model_configs c "
                         "USING (config_id) JOIN assets a USING (asset_id)")["ticker"]
    assert set(trained) == {"MSFT", "NFLX"}


def test_invalid_search_space_aborts_before_writing(env, make, monkeypatch):
    bad = {**MINI_SPACE, "optimizer": {"type": "choice", "values": ["magic"]}}
    runs_before = count(env, "pipeline_runs")
    with pytest.raises(SearchSpaceError):
        run_forecast_pipeline(make(space=bad), tune=["MSFT"])
    assert count(env, "pipeline_runs") == runs_before and count(env, "model_configs") == 0
    monkeypatch.setattr("config.settings.load_settings", lambda: make(space=bad))
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: None)
    assert main(["--tune", "MSFT"]) == 1


def test_pipeline_applies_retention(env, make, tmp_path):
    run_forecast_pipeline(make(keep=1), tickers=["MSFT"])
    run_forecast_pipeline(make(keep=1), tickers=["MSFT"], force_refit=True)
    versions = query(env, "SELECT version_id, is_active, artifacts_removed, artifact_dir "
                          "FROM model_versions ORDER BY version_id")
    assert len(versions) == 4  # je Lauf Bewertung und Full-Fit
    kept = versions[~versions.artifacts_removed.astype(bool)]
    # letzte Version (aktiver Full-Fit) behält ihre Dateien, alle übrigen nicht
    assert kept["version_id"].tolist() == [versions["version_id"].max()]
    assert bool(kept.iloc[0]["is_active"])
    for _, v in versions.iterrows():
        directory = refit.resolve_path(v["artifact_dir"])
        assert (directory / "model.keras").exists() == (not v["artifacts_removed"])
        assert (directory / "logs" / "training").exists()  # Q5c


def test_holdout_rmse_from_view_equals_stored_rmse(env, make):
    run_forecast_pipeline(make())
    df = query(env, "SELECT * FROM v_holdout_evaluation")
    stored = query(env, "SELECT version_id, rmse, eval_n_obs FROM v_model_evaluations").set_index("version_id")
    assert set(df["version_id"]) == set(stored.index)
    for version_id, g in df.groupby("version_id"):
        assert len(g) == stored.loc[version_id, "eval_n_obs"] == PRED_DAYS
        assert g["actual_value"].notna().all()
        rmse = math.sqrt(((g["predicted_value"] - g["actual_value"]) ** 2).mean())
        assert rmse == pytest.approx(stored.loc[version_id, "rmse"], rel=1e-9)


def test_tune_all_tunes_every_forecast_asset(env, make):
    """`--tune-all`: je Asset mit `forecast_flag` eine getunte und die Standardkonfiguration,
    beide bewertet; Benchmark ohne Flag ausgenommen."""
    run_forecast_pipeline(make(), tune_all=True)
    df = configs(env)
    tuned = df[df.origin == "tuned"]
    assert sorted(tuned["ticker"]) == ["MSFT", "NFLX"]
    assert tuned["is_active"].astype(bool).all()
    evals = query(env, "SELECT ticker, origin FROM v_model_evaluations")
    for ticker in ("MSFT", "NFLX"):
        assert set(evals[evals.ticker == ticker]["origin"]) == {"parameter", "tuned"}
    assert "IWDA.L" not in set(df["ticker"])
    assert count(env, "v_active_model") == 2


def test_main_with_tune_all(env, make, monkeypatch):
    monkeypatch.setattr("config.settings.load_settings", lambda: make())
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: None)
    assert main(["--tune-all", "--ticker", "MSFT"]) == 0
    assert sorted(configs(env).query("origin == 'tuned'")["ticker"]) == ["MSFT", "NFLX"]


def test_resumed_trials_restore_optimizer_without_warnings(template_params, monkeypatch):
    """Regression (Abnahme AP 11b): Hyperband setzt Versuche aus Checkpoints fort. Der Zustand
    des Optimizers wird dabei geladen (keine Warnung „Skipping variable loading for optimizer“),
    die harmlose Meldung zu `build_from_config` ist ausgeblendet. `max_epochs` 3 erzwingt
    fortgesetzte Versuche (Hyperband-Runde mit 1 → 3 Epochen); Seed 42, synthetische Daten."""
    import warnings

    import keras_tuner as kt
    import numpy as np

    from pipeline.forecast import tuning

    resumed = []
    original = kt.Hyperband._build_hypermodel

    def spy(self, hp):
        if "tuner/trial_id" in hp.values:
            resumed.append(hp.values["tuner/trial_id"])
        return original(self, hp)

    monkeypatch.setattr(kt.Hyperband, "_build_hypermodel", spy)
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({"rsi": rng.normal(size=120), "atr": rng.normal(size=120),
                          "adj_close": 100 + np.cumsum(rng.normal(size=120))},
                         index=pd.bdate_range("2024-01-01", periods=120))
    base = {**template_params["forecast"]["defaults"], **TINY_NET, "epochs": 3, "seed": 42,
            "target_column": "adj_close"}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        tuning.search(base, MINI_SPACE, frame, PRED_DAYS, None)
    messages = [str(w.message) for w in caught if issubclass(w.category, UserWarning)]
    assert resumed, "Testaufbau: kein fortgesetzter Versuch"
    assert not [m for m in messages if "Skipping variable loading for optimizer" in m]
    assert not [m for m in messages if "had a build config" in m]
