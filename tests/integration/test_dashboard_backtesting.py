"""I-Tests AP 15: Backtesting-Sektion über Adapter, Views und Dash-Callbacks (F-12.09, F-08.04,
F-08.05; Q5c-Nachtrag, Q7b, Q7c, Q19i, A-14, A-18, A-21; V7–V10).

Synthetische Modelle für MSFT: Konfiguration 1 `default` (Zielspalte `adj_close`), Konfiguration 2
`tuned_MSFT` (Zielspalte `close`). Bewertungsversionen 1, 2 und 4 (4 älter, Horizont 60, ohne
Kennzahlen), Full-Fit 3 aus Version 2 (aktiv). `future`-Läufe von Version 3: A am Tag 10 (mit
Ist-Kursen), B am letzten Tag (ohne). Kurse mit einem fehlenden Handelstag (Tag 12), damit der h-te
Handelstag vom `target_date` abweicht (A-18). NFLX ohne Modell, IWDA.L Benchmark.
"""

import pandas as pd
import pytest
from sqlalchemy import text

from core.dashboard_adapter import PORTFOLIO_MARK, DashboardAdapter
from core.metrics import forecast_errors
from tests.integration.test_dashboard import add_run, component_ids, post_callback

BDAYS = pd.bdate_range("2024-01-01", periods=30)
ISO = BDAYS.strftime("%Y-%m-%d")
TRADING = [d for i, d in enumerate(ISO) if i != 12]   # Tag 12 ohne Kurs
RUN_A, RUN_B = f"{ISO[10]}|3", f"{ISO[-1]}|3"


def close_of(day):
    return 100.0 + list(ISO).index(day)


def adj_of(day):
    return close_of(day) - 1.0


@pytest.fixture
def db(test_db):
    with test_db.begin() as conn:
        conn.execute(text(
            "INSERT INTO assets (asset_id, ticker, short_name, long_name, benchmark_flag, forecast_flag) VALUES "
            "(1, 'MSFT', 'Microsoft', NULL, false, true), (2, 'NFLX', 'Netflix', NULL, false, false), "
            "(3, 'IWDA.L', 'iShares Core MSCI World', NULL, true, false)"))
        conn.execute(text("INSERT INTO price_features (asset_id, date, close, adj_close) VALUES (1, :d, :c, :a)"),
                     [{"d": d, "c": close_of(d), "a": adj_of(d)} for d in TRADING])
        config = ("INSERT INTO model_configs (config_id, asset_id, name, origin, fingerprint, definition, model_type, "
                  "target_column, features, sequence_length, scaler, data_start, seed, is_active, created_at) VALUES "
                  "(:id, 1, :n, :o, :f, :d, 'OneStepLSTM', :t, '[]', 5, 'StandardScaler', '2020-01-01', 42, true, 'x')")
        conn.execute(text(config), [
            {"id": 1, "n": "default", "o": "parameter", "f": "f1", "d": '{"epochs": 75}', "t": "adj_close"},
            {"id": 2, "n": "tuned_MSFT", "o": "tuned", "f": "f2", "d": '{"epochs": 10}', "t": "close"}])
        conn.execute(text(
            "INSERT INTO model_versions (version_id, config_id, evaluated_version_id, is_full_fit, data_start, "
            "data_end, prediction_days, trained_at, rmse, mae, mape, eval_start, eval_end, eval_n_obs, is_active) "
            "VALUES (:v, :c, :e, :ff, '2024-01-01', :de, :h, :t, :r, :m, :p, :es, :ee, :n, :a)"), [
            {"v": 1, "c": 1, "e": None, "ff": False, "de": ISO[5], "h": 90, "t": "2026-12-01 10:00:00",
             "r": 2.0, "m": 1.5, "p": 0.02, "es": ISO[6], "ee": ISO[8], "n": 3, "a": False},
            {"v": 2, "c": 2, "e": None, "ff": False, "de": ISO[5], "h": 90, "t": "2026-12-02 10:00:00",
             "r": 1.5, "m": 1.0, "p": 0.01, "es": ISO[6], "ee": ISO[8], "n": 3, "a": False},
            {"v": 3, "c": 2, "e": 2, "ff": True, "de": ISO[-1], "h": 90, "t": "2026-12-02 11:00:00",
             "r": 1.5, "m": 1.0, "p": 0.01, "es": ISO[6], "ee": ISO[8], "n": 3, "a": True},
            {"v": 4, "c": 1, "e": None, "ff": False, "de": ISO[3], "h": 60, "t": "2026-11-01 10:00:00",
             "r": None, "m": None, "p": None, "es": None, "ee": None, "n": None, "a": False}])
        forecast = "INSERT INTO forecasts VALUES (:v, 1, :k, :a, :t, :s, :p, 'x')"
        holdout = [{"v": v, "k": "holdout", "a": ISO[5], "t": ISO[6 + i], "s": i + 1, "p": close_of(ISO[6 + i]) + off}
                   for v, off in ((1, 2.0), (2, -0.5)) for i in range(3)]
        future_a = [{"v": 3, "k": "future", "a": ISO[10], "t": ISO[11 + i], "s": i + 1, "p": 112.0 + i}
                    for i in range(3)]
        future_b = [{"v": 3, "k": "future", "a": ISO[-1], "t": d.strftime("%Y-%m-%d"), "s": i + 1, "p": 130.0 + i}
                    for i, d in enumerate(pd.bdate_range(BDAYS[-1] + pd.offsets.BDay(), periods=3))]
        conn.execute(text(forecast), holdout + future_a + future_b)
    add_run(test_db, "data", "success")
    add_run(test_db, "forecast", "success")
    return test_db


@pytest.fixture
def adapter(db, settings):
    return DashboardAdapter(settings)


def test_backtest_assets_only_selection_with_models(adapter):
    assert adapter.backtest_tickers(["NFLX", "MSFT", "IWDA.L"]) == ["MSFT"]
    assert adapter.backtest_tickers([]) == []


def test_model_options_all_evaluation_versions_default_active_model(adapter):
    options, default = adapter.model_options("MSFT")
    assert [o["value"] for o in options] == [2, 1, 4]                     # neueste zuerst, ohne Full-Fit
    assert options[0]["label"] == f"#2 tuned_MSFT (tuned, {ISO[5]}) ★ · RMSE 1.50"
    assert options[2]["label"] == f"#4 default (parameter, {ISO[3]})"      # ohne Kennzahl kein RMSE
    assert default == [2]
    assert adapter.model_options("NFLX") == ([], [])


def test_model_options_without_active_model_default_newest(db, settings):
    with db.begin() as conn:
        conn.execute(text("UPDATE model_versions SET is_active = false"))
    add_run(db, "forecast", "success")
    assert DashboardAdapter(settings).model_options("MSFT")[1] == [2]
    with db.begin() as conn:
        conn.execute(text("UPDATE model_versions SET trained_at = '2026-12-03 10:00:00' WHERE version_id = 1"))
    add_run(db, "forecast", "success")
    assert DashboardAdapter(settings).model_options("MSFT")[1] == [1]


def test_holdout_view_actual_per_target_column_and_metrics(adapter, settings):
    c = settings.constants["dashboard"]
    view = adapter.holdout_view("MSFT", [1, 2, 99])                        # 99 unbekannt → ignoriert
    labels = [f"#1 default (parameter, {ISO[5]})", f"#2 tuned_MSFT (tuned, {ISO[5]}) ★"]
    assert list(view.predicted.columns) == labels
    assert list(view.actual.columns) == ["Actual (adj_close)", "Actual (close)"]
    days = pd.to_datetime(ISO[6:9])
    assert view.actual.loc[days, "Actual (adj_close)"].tolist() == [adj_of(d) for d in ISO[6:9]]
    assert view.actual.loc[days, "Actual (close)"].tolist() == [close_of(d) for d in ISO[6:9]]
    assert view.predicted.loc[days, labels[1]].tolist() == [close_of(d) - 0.5 for d in ISO[6:9]]
    rows = {r[c["model"]]: r for r in view.rows}
    assert rows[labels[1]][c["active"]] == "★" and rows[labels[0]][c["active"]] == ""
    assert rows[labels[0]][c["rmse"]] == 2.0 and rows[labels[0]][c["mape"]] == 0.02
    assert rows[labels[0]][c["horizon"]] == 90 and rows[labels[0]][c["eval_window"]] == f"{ISO[6]} – {ISO[8]}"
    assert '"epochs": 75' in view.tooltips[0][c["model"]]["value"]
    # Nachtrag B1: Tooltip nur in der Spalte „Model“, je Zeile genau einer
    assert len(view.tooltips) == len(view.rows)
    assert all(set(tooltip) == {c["model"]} for tooltip in view.tooltips)


def test_holdout_view_version_without_metrics_and_empty_choice(adapter, settings):
    c = settings.constants["dashboard"]
    view = adapter.holdout_view("MSFT", [4])
    assert view.predicted.empty or view.predicted.dropna(how="all").empty
    assert view.rows[0][c["rmse"]] is None and view.rows[0][c["horizon"]] == 60
    assert view.rows[0][c["eval_window"]] == "– – –"
    assert adapter.holdout_view("MSFT", []).rows == []
    assert adapter.holdout_view(None, [1]).rows == []


def test_forecast_run_options_default_newest_run_with_actuals(adapter):
    options, default = adapter.forecast_run_options("MSFT")
    assert [o["value"] for o in options] == [RUN_B, RUN_A]
    assert options[0]["label"] == f"{ISO[-1]} · tuned_MSFT (tuned) · 90 Tage · {PORTFOLIO_MARK}"
    assert options[1]["label"] == f"{ISO[10]} · tuned_MSFT (tuned) · 90 Tage"   # ohne Markierung
    assert default == [RUN_A]
    assert adapter.forecast_run_options("NFLX") == ([], [])


def test_forecast_backtest_h_th_trading_day_and_target_column(adapter, settings):
    """A-18: Schritt h ↔ h-ter Handelstag nach `as_of_date` (Tag 12 fehlt); Ist nach der
    Zielspalte der Konfiguration (`close`, V10); Kennzahlen gleich `forecast_errors` (Q7c)."""
    c = settings.constants["dashboard"]
    view = adapter.forecast_backtest_view("MSFT", [RUN_A])
    actual_days = [ISO[11], ISO[13], ISO[14]]
    line = view.forecasts.iloc[:, 0].dropna()
    assert list(line.index) == list(pd.to_datetime(actual_days))
    expected = forecast_errors([close_of(d) for d in actual_days], [112.0, 113.0, 114.0])
    row = view.rows[0]
    assert row[c["forecast_date"]] == ISO[10] and row[c["config"]] == "tuned_MSFT" and row[c["origin"]] == "tuned"
    assert row[c["n_obs"]] == 3 and row[c["horizon"]] == 90
    assert row[c["rmse"]] == pytest.approx(expected["rmse"], abs=1e-12)
    assert row[c["mae"]] == pytest.approx(expected["mae"], abs=1e-12)
    assert row[c["mape"]] == pytest.approx(expected["mape"], abs=1e-12)
    assert list(view.actual.columns) == ["Actual (close)"]
    assert view.actual.index[0] == pd.Timestamp(ISO[10]) and view.actual.index[-1] == pd.Timestamp(ISO[-1])
    assert view.notes == []


def test_forecast_backtest_run_without_actuals(adapter, settings):
    c = settings.constants["dashboard"]
    view = adapter.forecast_backtest_view("MSFT", [RUN_B, "gone|1"])
    assert view.rows[0][c["n_obs"]] == 0 and view.rows[0][c["rmse"]] is None
    assert view.forecasts.index[0] > pd.Timestamp(ISO[-1])                  # Schritte am target_date
    assert view.notes == ["Noch keine Ist-Kurse für die gewählten Prognosen."]
    assert list(view.forecasts.columns) == [f"Forecast {ISO[-1]} (#3) · {PORTFOLIO_MARK}"]
    assert adapter.forecast_backtest_view("MSFT", []).rows == []


def test_forecast_backtest_without_any_actual_no_dtype_warning(db, settings):
    """Nachtrag zu AP 15: Asset ganz ohne Ist-Kurse zu seinen Prognosen → keine FutureWarning
    (Ist-Spalten nach dem Join `object`)."""
    import warnings

    with db.begin() as conn:
        conn.execute(text("DELETE FROM forecasts WHERE kind = 'future' AND as_of_date = :a"), {"a": ISO[10]})
    add_run(db, "forecast", "success")
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        view = DashboardAdapter(settings).forecast_backtest_view("MSFT", [RUN_B])
    assert view.rows[0]["Observations"] == 0


def test_forecast_backtest_flags_other_horizon(adapter):
    adapter.prediction_days = 60
    view = adapter.forecast_backtest_view("MSFT", [RUN_A])
    assert any("Horizont ungleich 60 Tagen" in n for n in view.notes)


def test_dash_backtesting_callbacks(db, settings):
    from app import create_app

    app = create_app(settings)
    client = app.server.test_client()
    response = post_callback(
        client, ["tick_dropdown_models.options", "tick_dropdown_models.value", "backtesting_notes.children"],
        [{"id": "asset_selection", "property": "value", "value": ["NFLX", "MSFT"]}],
        ["asset_selection.value"], [{"id": "tick_dropdown_models", "property": "value", "value": None}])
    result = response.get_json()["response"]
    assert result["tick_dropdown_models"] == {"options": [{"label": "Microsoft", "value": "MSFT"}], "value": "MSFT"}

    response = post_callback(
        client, ["checklist_models.options", "checklist_models.value", "forecast_runs.options", "forecast_runs.value"],
        [{"id": "tick_dropdown_models", "property": "value", "value": "MSFT"}], ["tick_dropdown_models.value"])
    result = response.get_json()["response"]
    assert result["checklist_models"]["value"] == [2] and result["forecast_runs"]["value"] == [RUN_A]

    response = post_callback(
        client, ["holdout_line.figure", "validation_table.data", "validation_table.tooltip_data"],
        [{"id": "tick_dropdown_models", "property": "value", "value": "MSFT"},
         {"id": "checklist_models", "property": "value", "value": [2]}], ["checklist_models.value"])
    result = response.get_json()["response"]
    assert [t["name"] for t in result["holdout_line"]["figure"]["data"]] == [
        "Actual (close)", f"#2 tuned_MSFT (tuned, {ISO[5]}) ★"]
    assert len(result["validation_table"]["data"]) == 1

    response = post_callback(
        client, ["quote_backtest_line.figure", "forecast_backtest_table.data", "forecast_backtest_notes.children"],
        [{"id": "tick_dropdown_models", "property": "value", "value": "MSFT"},
         {"id": "forecast_runs", "property": "value", "value": [RUN_A]}], ["forecast_runs.value"])
    result = response.get_json()["response"]
    assert result["forecast_backtest_table"]["data"][0]["Observations"] == 3

    response = post_callback(
        client, ["tick_dropdown_models.options", "tick_dropdown_models.value", "backtesting_notes.children"],
        [{"id": "asset_selection", "property": "value", "value": ["NFLX"]}],
        ["asset_selection.value"], [{"id": "tick_dropdown_models", "property": "value", "value": "MSFT"}])
    result = response.get_json()["response"]
    assert result["tick_dropdown_models"]["value"] is None
    assert result["backtesting_notes"]["children"][0]["props"]["children"].startswith("Keine Assets")


def test_portfolio_mark_follows_the_portfolio_forecast(db, adapter):
    """Markiert ist genau der Lauf aus `v_latest_future_forecast`, den die Portfolio-Sektion nutzt
    (`latest_forecasts`); bei gleichem Datum die höhere Version (z. B. nach `--force-refit`)."""
    assert adapter.portfolio_forecast_run("MSFT") == RUN_B
    latest = adapter.latest_forecasts()
    assert set(latest.loc[latest["ticker"] == "MSFT", "as_of_date"]) == {ISO[-1]}
    assert adapter.portfolio_forecast_run("NFLX") is None and adapter.portfolio_forecast_run(None) is None

    with db.begin() as conn:  # zweite Version mit demselben Datum, wie nach `--force-refit`
        conn.execute(text(
            "INSERT INTO model_versions (version_id, config_id, evaluated_version_id, is_full_fit, data_start, "
            "data_end, prediction_days, trained_at, best_epoch, rmse, mae, mape, eval_start, eval_end, "
            "eval_n_obs, artifact_dir, is_active) SELECT 5, config_id, evaluated_version_id, is_full_fit, "
            "data_start, data_end, prediction_days, trained_at, best_epoch, rmse, mae, mape, eval_start, "
            "eval_end, eval_n_obs, artifact_dir, 0 FROM model_versions WHERE version_id = 3"))
        conn.execute(text(
            "INSERT INTO forecasts SELECT 5, asset_id, kind, as_of_date, target_date, horizon_step, "
            "predicted_value, created_at FROM forecasts WHERE version_id = 3 AND as_of_date = :a"),
            {"a": ISO[-1]})
    add_run(db, "forecast", "success")  # neue run_id → Cache wird neu geladen
    options, _ = adapter.forecast_run_options("MSFT")
    marked = [o["value"] for o in options if o["label"].endswith(PORTFOLIO_MARK)]
    assert marked == [f"{ISO[-1]}|5"]


def test_layout_tooltip_persistent_only_for_validation_table(db, settings):
    from app import create_app

    ids = component_ids(create_app(settings).layout())
    assert ids["validation_table"].tooltip_duration is None
    assert ids["forecast_backtest_table"].tooltip_duration == 2000
