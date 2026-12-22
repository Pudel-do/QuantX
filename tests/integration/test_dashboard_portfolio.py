"""I-Tests AP 14: Portfolio-Sektion über Adapter, Views und Dash-Callbacks (F-10.01–F-10.07,
F-11.01–F-11.05, F-12.07, F-12.08; Q20b–Q20d; U1–U6).

Test-DB: MSFT, NFLX (40 Werktage), AAPL (spätere Notierung, ohne Kurs), IWDA.L (Benchmark mit
eigenen Handelstagen); `future`-Prognose für MSFT. Renditen mit festem Seed (14).
"""

import math

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import text

from core.dashboard_adapter import DashboardAdapter
from dashboard.components.sliders import date_to_ts
from tests.integration.test_dashboard import add_run, component_ids, insert_returns, post_callback

DATES = pd.bdate_range("2024-01-01", periods=40)
ISO = DATES.strftime("%Y-%m-%d")
LAST = ISO[-1]
MIN_VAR, MAX_SHARPE, CUSTOM = "MINIMUM VARIANCE", "MAXIMUM SHARPE RATIO", "CUSTOM WEIGHTS"


def insert_forecast(engine, as_of, values, first_target="2024-02-26"):
    targets = pd.bdate_range(first_target, periods=len(values)).strftime("%Y-%m-%d")
    with engine.begin() as conn:
        conn.execute(text(
            "INSERT INTO model_configs (config_id, asset_id, name, origin, fingerprint, definition, "
            "model_type, target_column, features, sequence_length, scaler, data_start, seed, is_active, "
            "created_at) VALUES (1, 1, 'd', 'parameter', 'f', '{}', 'OneStepLSTM', 'adj_close', '[]', 5, "
            "'StandardScaler', '2020-01-01', 42, true, 'x')"))
        conn.execute(text(
            "INSERT INTO model_versions (version_id, config_id, is_full_fit, data_start, data_end, "
            "prediction_days, trained_at, is_active) VALUES (1, 1, true, '2024-01-01', :d, 3, 'x', true)"),
            {"d": as_of})
        conn.execute(text("INSERT INTO forecasts VALUES (1, 1, 'future', :a, :t, :s, :v, 'x')"),
                     [{"a": as_of, "t": t, "s": i + 1, "v": v} for i, (t, v) in enumerate(zip(targets, values))])


@pytest.fixture
def db(test_db):
    rng = np.random.default_rng(14)
    with test_db.begin() as conn:
        conn.execute(text(
            "INSERT INTO assets (asset_id, ticker, short_name, long_name, benchmark_flag, forecast_flag) VALUES "
            "(1, 'MSFT', 'Microsoft', NULL, false, true), (2, 'NFLX', 'Netflix', NULL, false, false), "
            "(3, 'IWDA.L', 'iShares Core MSCI World', NULL, true, false), (4, 'AAPL', 'Apple', NULL, false, false)"))
        conn.execute(text(
            "INSERT INTO price_features (asset_id, date, close, adj_close) VALUES "
            "(1, :d0, 99.0, 98.0), (1, :d, 100.0, 99.5), (2, :d, 50.0, 50.0), (3, :d, 80.0, 80.0)"),
            {"d0": ISO[-2], "d": LAST})
    insert_returns(test_db, 1, rng.normal(0.001, 0.01, 40), ISO)
    insert_returns(test_db, 2, rng.normal(0.0005, 0.02, 40), ISO)
    bench_days = [d for i, d in enumerate(ISO) if i not in (5, 17)]  # eigene Feiertage
    insert_returns(test_db, 3, rng.normal(0.0003, 0.008, len(bench_days)), bench_days)
    insert_returns(test_db, 4, rng.normal(0.001, 0.015, 20), ISO[20:])
    insert_forecast(test_db, LAST, [101.0, 102.0, 101.5])
    add_run(test_db, "data", "success")
    return test_db


@pytest.fixture
def adapter(db, settings):
    return DashboardAdapter(settings)


def view(adapter, constituents=("MSFT", "NFLX"), start=ISO[0], end=LAST, kind="Optimal Weight",
         shown=(MIN_VAR, MAX_SHARPE, CUSTOM), custom=None, position=MIN_VAR, edge=True):
    return adapter.portfolio_view(list(constituents), start, end, kind, list(shown),
                                  custom if custom is not None else {"MSFT": 0.6, "NFLX": 0.4},
                                  position, edge)


def test_portfolio_view_tables_lines_and_benchmark(adapter, settings):
    c = settings.constants["dashboard"]
    v = view(adapter)
    bench = "Benchmark (iShares Core MSCI World)"
    assert [r[c["asset"]] for r in v.performance_rows] == [MIN_VAR, MAX_SHARPE, CUSTOM, bench]
    assert v.weight_columns == [MIN_VAR, MAX_SHARPE, CUSTOM]
    weights = pd.DataFrame(v.weight_rows).set_index(c["asset"])
    assert list(weights.index) == ["Microsoft", "Netflix"]
    assert weights.sum().tolist() == pytest.approx([1.0, 1.0, 1.0], abs=1e-6)
    assert weights.loc["Microsoft", CUSTOM] == 0.6
    assert list(v.history.columns) == [MIN_VAR, MAX_SHARPE, CUSTOM]
    assert v.history.index[0] == DATES[1]                     # U1: erste Zeile verworfen
    assert v.benchmark.name == bench and v.benchmark.index.min() >= DATES[1]
    row = v.performance_rows[-1]
    assert row[c["bench_corr"]] == pytest.approx(1.0)


def test_portfolio_future_line_from_actual_price(adapter):
    v = view(adapter)
    msft = pd.DataFrame(v.weight_rows).set_index("Asset").loc["Microsoft", CUSTOM]
    line = v.future[CUSTOM].dropna()
    assert line.index[0] == DATES[-1] and line.iloc[0] == pytest.approx(v.history[CUSTOM].iloc[-1])
    expected_first = v.history[CUSTOM].iloc[-1] * math.exp(msft * math.log(101.0 / 99.5))  # adj_close
    assert line.iloc[1] == pytest.approx(expected_first)
    share = next(n for n in v.notes if n.startswith("Zukunftslinie"))
    assert f"{CUSTOM} 60%" in share


def test_custom_equal_to_displayed_min_var_gives_identical_metrics(adapter, settings):
    """N7: Custom Weights = angezeigte Min-Varianz-Gewichte (eine Nachkommastelle in Prozent) →
    gleiche Kennzahlen, gleiche Long-Positionen."""
    c = settings.constants["dashboard"]
    first = view(adapter, shown=(MIN_VAR,))
    shown = {r[c["asset"]]: r[MIN_VAR] for r in first.weight_rows}
    assert all(abs(round(w, 3) - w) < 1e-12 for w in shown.values())           # auf 0,1 % gerundet
    entered = {"MSFT": float(f"{shown['Microsoft'] * 100:.1f}") / 100,             # Eingabe wie im Feld
               "NFLX": float(f"{shown['Netflix'] * 100:.1f}") / 100}
    from core.portfolio import next_custom_weights
    custom, _ = next_custom_weights({"MSFT": 0.0, "NFLX": 0.0}, {}, entered, ["MSFT", "NFLX"])
    v = view(adapter, shown=(MIN_VAR, CUSTOM), custom=custom)
    rows = {r[c["asset"]]: r for r in v.performance_rows}
    for column in (c["total_ret"], c["ann_mean_ret"], c["ann_vola"], c["sharpe_ratio"], c["bench_corr"]):
        assert rows[MIN_VAR][column] == rows[CUSTOM][column]


def test_portfolio_without_future_line(adapter):
    v = view(adapter, edge=False)
    assert v.future.empty and any("Reglerende" in n for n in v.notes)
    v = view(adapter, constituents=("NFLX",), custom={"NFLX": 1.0})
    assert v.future.empty and any("keine Prognose" in n for n in v.notes)


def test_portfolio_older_forecast_flagged(db, settings):
    with db.begin() as conn:
        conn.execute(text("DELETE FROM forecasts"))
        conn.execute(text("UPDATE price_features SET adj_close = 97.0 WHERE asset_id = 1 AND date = :d"),
                     {"d": ISO[-2]})
        conn.execute(text("INSERT INTO forecasts VALUES (1, 1, 'future', :a, :t, 1, 98.0, 'x'), "
                          "(1, 1, 'future', :a, '2024-02-26', 2, 99.0, 'x')"), {"a": ISO[-2], "t": LAST})
    add_run(db, "forecast", "success")
    v = view(DashboardAdapter(settings))
    assert any(n.startswith("Ältere Prognosen") and ISO[-2] in n for n in v.notes)
    line = v.future[CUSTOM].dropna()
    assert list(line.index) == [DATES[-1], pd.Timestamp("2024-02-26")]   # nur Schritte nach dem Fenster


def test_portfolio_shortened_window_and_missing_price(adapter, settings):
    c = settings.constants["dashboard"]
    v = view(adapter, constituents=("MSFT", "AAPL"), custom={"MSFT": 0.5, "AAPL": 0.5}, position=CUSTOM)
    assert v.history.index[0] == DATES[20]
    assert any("Gemeinsames Fenster ab 2024-01-29" in n and "Apple" in n for n in v.notes)
    assert any(n.startswith("Kein Kurs für Apple") for n in v.notes)
    positions = {r[c["asset"]]: r for r in v.position_rows}
    apple = positions["Apple"]
    assert apple[c["opt_weight"]] == 0.5                               # Zeile bleibt (U3)
    assert all(apple[k] is None for k in (c["act_weight"], c["long_pos"], c["amount"], c["price"], c["price_date"]))
    assert positions["Microsoft"][c["long_pos"]] == math.floor(5000 * 0.5 / 100.0)
    assert positions["Microsoft"][c["price_date"]] == LAST


def test_portfolio_no_common_day(adapter):
    v = view(adapter, constituents=("MSFT", "AAPL"), end=ISO[15])
    assert v.history.empty and v.performance_rows == []
    assert v.notes == ["Kein gemeinsamer Handelstag der Bestandteile im Zeitraum: keine Berechnung."]


def test_portfolio_without_constituents(adapter):
    v = view(adapter, constituents=())
    assert v.history.empty and v.performance_rows == [] and v.weight_rows == [] and v.notes == []


def test_portfolio_invalid_custom_hidden(adapter):
    v = view(adapter, custom={"MSFT": 0.6, "NFLX": 0.6})
    assert CUSTOM not in v.weight_columns and CUSTOM not in v.history.columns
    assert any(n.startswith(f"{CUSTOM}: Summe 120.0 % statt 100 %") for n in v.notes)
    v = view(adapter, shown=(MIN_VAR,), custom={})                      # Custom nicht gewählt
    assert not any(n.startswith(CUSTOM) for n in v.notes)


def test_portfolio_actual_weights(adapter, settings):
    c = settings.constants["dashboard"]
    v = view(adapter, kind=c["act_weight"], shown=(CUSTOM,), position=CUSTOM)
    weights = pd.DataFrame(v.weight_rows).set_index(c["asset"])[CUSTOM]
    assert weights["Microsoft"] == pytest.approx(30 * 100.0 / 5000)    # floor(3000 / 100)
    assert weights["Netflix"] == pytest.approx(40 * 50.0 / 5000)
    positions = pd.DataFrame(v.position_rows).set_index(c["asset"])
    assert positions.loc["Microsoft", c["amount"]] == pytest.approx(3000.0)


def test_portfolio_optimizer_failure_hidden(adapter, monkeypatch):
    from core.portfolio import OptimizationResult
    monkeypatch.setattr("core.dashboard_adapter.max_sharpe_weights",
                        lambda *a, **k: OptimizationResult(None, False, "Iteration limit reached"))
    v = view(adapter)
    assert MAX_SHARPE not in v.weight_columns
    assert any(n == f"{MAX_SHARPE}: Optimierung fehlgeschlagen (Iteration limit reached), Typ ausgeblendet."
               for n in v.notes)


# --- Dash -------------------------------------------------------------------------------------

PORTFOLIO_OUTPUTS = ["portfolio_performances.figure", "portfolio_performance_table.data", "weight_table.data",
                     "weight_table.columns", "long_positions.data", "portfolio_notes.children"]


def test_portfolio_layout_and_callbacks(db, settings):
    from app import create_app

    app = create_app(settings)
    ids = component_ids(app.layout())
    assert {"weight_filter", "portfolio_constituents", "weights_container", "custom_weights_store",
            "portfolio_checklist", "portfolio_dropdown", "portfolio_performance_table", "weight_table",
            "long_positions", "portfolio_notes"} <= set(ids)
    assert getattr(ids["custom_weights_store"], "storage_type", "memory") == "memory"   # U4
    assert getattr(ids["custom_weights_history"], "storage_type", "memory") == "memory"   # N3
    assert ids["portfolio_checklist"].value == [MIN_VAR]
    assert ids["portfolio_checklist"].options == [MIN_VAR, MAX_SHARPE, CUSTOM]  # ohne `equal` (A-22)

    client = app.server.test_client()
    slider = [date_to_ts(ISO[0]), date_to_ts(LAST)]
    response = post_callback(client, PORTFOLIO_OUTPUTS, [
        {"id": "weight_filter", "property": "value", "value": "Optimal Weight"},
        {"id": "portfolio_constituents", "property": "value", "value": ["MSFT", "NFLX"]},
        {"id": "portfolio_slider", "property": "value", "value": slider},
        {"id": "portfolio_checklist", "property": "value", "value": [MIN_VAR, CUSTOM]},
        {"id": "portfolio_dropdown", "property": "value", "value": MIN_VAR},
        {"id": "custom_weights_store", "property": "data", "value": {"MSFT": 0.5, "NFLX": 0.5}}],
        ["portfolio_constituents.value"])
    assert response.status_code == 200
    result = response.get_json()["response"]
    names = [t["name"] for t in result["portfolio_performances"]["figure"]["data"]]
    assert names == [MIN_VAR, f"{MIN_VAR} (Forecast)", CUSTOM, f"{CUSTOM} (Forecast)",
                     "Benchmark (iShares Core MSCI World)"]
    assert [col["id"] for col in result["weight_table"]["columns"]] == ["Asset", MIN_VAR, CUSTOM]
    assert len(result["long_positions"]["data"]) == 2

    response = post_callback(client, PORTFOLIO_OUTPUTS, [
        {"id": "weight_filter", "property": "value", "value": "Optimal Weight"},
        {"id": "portfolio_constituents", "property": "value", "value": []},
        {"id": "portfolio_slider", "property": "value", "value": slider},
        {"id": "portfolio_checklist", "property": "value", "value": [MIN_VAR]},
        {"id": "portfolio_dropdown", "property": "value", "value": MIN_VAR},
        {"id": "custom_weights_store", "property": "data", "value": {}}],
        ["portfolio_constituents.value"])
    result = response.get_json()["response"]                                    # A-20
    assert result["portfolio_performance_table"]["data"] == [] and result["long_positions"]["data"] == []


def test_constituents_follow_global_selection(db, settings):
    from app import create_app

    client = create_app(settings).server.test_client()
    response = post_callback(client, ["portfolio_constituents.options", "portfolio_constituents.value"],
                             [{"id": "asset_selection", "property": "value", "value": ["NFLX", "MSFT", "AAPL"]}],
                             ["asset_selection.value"],
                             [{"id": "portfolio_constituents", "property": "options",
                               "value": [{"label": "Microsoft", "value": "MSFT"}, {"label": "Netflix", "value": "NFLX"}]},
                              {"id": "portfolio_constituents", "property": "value", "value": ["MSFT"]}])
    result = response.get_json()["response"]["portfolio_constituents"]
    assert result["options"] == [{"label": "Netflix", "value": "NFLX"}, {"label": "Microsoft", "value": "MSFT"},
                                 {"label": "Apple", "value": "AAPL"}]
    assert result["value"] == ["MSFT", "AAPL"]        # NFLX bleibt abgewählt, AAPL kommt hinzu


def test_custom_weights_redistributed_on_removal(db, settings):
    from app import create_app

    client = create_app(settings).server.test_client()
    ids = [{"type": "weight_input", "ticker": t} for t in ("MSFT", "NFLX", "AAPL")]
    outputs = ["custom_weights_store.data", "custom_weights_history.data", "weights_container.children"]
    stored = {"MSFT": 0.5, "NFLX": 0.2, "AAPL": 0.3}
    history = {"AAPL|MSFT|NFLX": stored}
    response = post_callback(
        client, outputs,
        [{"id": "portfolio_constituents", "property": "value", "value": ["MSFT", "NFLX"]},
         [{"id": i, "property": "value", "value": v} for i, v in zip(ids, (50, 20, 30))]],                     # Eingabe in Prozent (N5)
        ["portfolio_constituents.value"],
        [[{"id": i, "property": "id", "value": i} for i in ids],
         {"id": "custom_weights_store", "property": "data", "value": stored},
         {"id": "custom_weights_history", "property": "data", "value": history}])
    result = response.get_json()["response"]
    assert result["custom_weights_store"]["data"] == pytest.approx({"MSFT": 0.65, "NFLX": 0.35})
    assert result["custom_weights_history"]["data"]["MSFT|NFLX"] == pytest.approx({"MSFT": 0.65, "NFLX": 0.35})
    labels = [child["props"]["children"][0]["props"]["children"]
              for child in result["weights_container"]["children"]]
    assert labels == ["Microsoft weight:", "Netflix weight:"]

    # N3 (b): AAPL wieder hinzufügen → alter Stand vollständig wiederhergestellt
    ids = ids[:2]
    response = post_callback(
        client, outputs,
        [{"id": "portfolio_constituents", "property": "value", "value": ["MSFT", "NFLX", "AAPL"]},
         [{"id": i, "property": "value", "value": v} for i, v in zip(ids, (70, 30))]],
        ["portfolio_constituents.value"],
        [[{"id": i, "property": "id", "value": i} for i in ids],
         {"id": "custom_weights_store", "property": "data", "value": {"MSFT": 0.7, "NFLX": 0.3}},
         {"id": "custom_weights_history", "property": "data", "value": result["custom_weights_history"]["data"]}])
    result = response.get_json()["response"]
    assert result["custom_weights_store"]["data"] == stored


def test_validation_message_only_with_custom_selected(db, settings):
    from app import create_app

    client = create_app(settings).server.test_client()
    outputs = ["weights_validation_message.children", "weights_validation_message.style"]

    def message(shown, position):
        response = post_callback(client, outputs, [
            {"id": "custom_weights_store", "property": "data", "value": {"MSFT": 0.7, "NFLX": 0.7}},
            {"id": "portfolio_constituents", "property": "value", "value": ["MSFT", "NFLX"]},
            {"id": "portfolio_checklist", "property": "value", "value": shown},
            {"id": "portfolio_dropdown", "property": "value", "value": position}],
            ["portfolio_checklist.value"])
        return response.get_json()["response"]["weights_validation_message"]

    assert message([MIN_VAR], MIN_VAR)["style"] == {"display": "none"}
    assert message([MIN_VAR, CUSTOM], MIN_VAR)["children"].startswith("⚠️ Actual sum")
    assert message([MIN_VAR], CUSTOM)["children"].startswith("⚠️ Actual sum")
