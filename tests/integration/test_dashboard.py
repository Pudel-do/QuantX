"""I-Tests AP 12: Lese-Views (F-13.01), Dashboard-Adapter mit Cache und Datenstand (F-13.02,
F-12.16, F-01.07, F-12.02) und Aufbau des Dashboard-Gerüsts (F-12.01, F-12.03).

Test-DB mit drei Assets: MSFT (short_name), NFLX (nur long_name), IWDA.L (Benchmark).
"""

import dataclasses
import math

import pandas as pd
import pytest
from sqlalchemy import text

from core.dashboard_adapter import DashboardAdapter, local_datetime
from db.repositories.pipeline_runs import PipelineRunRepository

DATES = pd.bdate_range("2024-01-01", periods=10).strftime("%Y-%m-%d")


def insert_returns(engine, asset_id, values, dates=DATES):
    with engine.begin() as conn:
        conn.execute(text("DELETE FROM return_features WHERE asset_id = :a"), {"a": asset_id})
        conn.execute(text("INSERT INTO return_features (asset_id, date, daily_returns) VALUES (:a, :d, :r)"),
                     [{"a": asset_id, "d": d, "r": r} for d, r in zip(dates, values)])


def add_run(engine, pipeline, status, finished_at="2026-12-20 10:00:00"):
    with engine.begin() as conn:
        conn.execute(text("INSERT INTO pipeline_runs (pipeline, started_at, finished_at, status) "
                          "VALUES (:p, '2026-12-20 09:00:00', :f, :s)"),
                     {"p": pipeline, "f": finished_at, "s": status})


@pytest.fixture
def db(test_db):
    with test_db.begin() as conn:
        conn.execute(text(
            "INSERT INTO assets (asset_id, ticker, short_name, long_name, benchmark_flag, forecast_flag) VALUES "
            "(1, 'MSFT', 'Microsoft  Corporation', 'Microsoft Corporation Inc.', false, true), "
            "(2, 'NFLX', NULL, 'Netflix, Inc.', false, false), "
            "(3, 'IWDA.L', 'iShares Core MSCI World', NULL, true, false)"))
        conn.execute(text(
            "INSERT INTO price_features (asset_id, date, close, adj_close) VALUES "
            "(1, '2024-01-10', 100.0, 99.0), (1, '2024-01-11', 101.0, 100.0), (1, '2024-01-12', NULL, NULL), "
            "(3, '2024-01-11', 80.0, 80.0)"))
    insert_returns(test_db, 1, [0.01] * 10)
    insert_returns(test_db, 2, [-0.02] * 10)
    insert_returns(test_db, 3, [0.005] * 12, dates=pd.bdate_range("2023-12-25", periods=12).strftime("%Y-%m-%d"))
    add_run(test_db, "data", "success")
    return test_db


@pytest.fixture
def adapter(db, settings):
    return DashboardAdapter(settings)


def query(engine, sql):
    with engine.connect() as conn:
        return pd.read_sql(text(sql), conn)


# --- Views ------------------------------------------------------------------------------------

def test_v_returns_has_all_assets_without_filter(db):
    df = query(db, "SELECT * FROM v_returns")
    assert list(df.columns) == ["asset_id", "ticker", "benchmark_flag", "date", "daily_returns", "return_vola"]
    assert sorted(df["ticker"].unique()) == ["IWDA.L", "MSFT", "NFLX"]
    assert len(df) == 32


def test_v_latest_price_newest_row_with_close(db):
    df = query(db, "SELECT * FROM v_latest_price ORDER BY asset_id")
    assert df[["ticker", "price_date", "close"]].values.tolist() == [
        ["MSFT", "2024-01-11", 101.0], ["IWDA.L", "2024-01-11", 80.0]]  # NFLX ohne Kurs fehlt


# --- Adapter ----------------------------------------------------------------------------------

def test_labels_follow_display_name_field(db, settings):
    labels = DashboardAdapter(settings).assets()["label"].to_dict()
    assert labels == {"IWDA.L": "iShares Core MSCI World", "MSFT": "Microsoft Corporation",
                      "NFLX": "Netflix, Inc."}
    long = dataclasses.replace(settings, dashboard=dataclasses.replace(settings.dashboard,
                                                                       display_name_field="long_name"))
    labels = DashboardAdapter(long).assets()["label"].to_dict()
    assert labels["MSFT"] == "Microsoft Corporation Inc." and labels["IWDA.L"] == "iShares Core MSCI World"


def test_selectable_assets_exclude_benchmark(adapter):
    assert adapter.selectable_assets() == [{"label": "Microsoft Corporation", "value": "MSFT"},
                                           {"label": "Netflix, Inc.", "value": "NFLX"}]
    assert adapter.reconcile(None) == ["MSFT", "NFLX"]
    assert adapter.reconcile(["IWDA.L", "NFLX", "GONE"]) == ["NFLX"]


def test_returns_keyed_by_ticker_and_cut_to_period(adapter):
    rets = adapter.returns(["NFLX", "MSFT"], "2024-01-03", "2024-01-05")
    assert list(rets.columns) == ["NFLX", "MSFT"]
    assert list(rets.index.strftime("%Y-%m-%d")) == ["2024-01-03", "2024-01-04", "2024-01-05"]
    assert adapter.returns([], None, None).empty


def test_date_range_over_all_assets_including_benchmark(adapter):
    assert adapter.date_range() == ("2023-12-25", "2024-01-12")


def test_date_range_without_returns(test_db, settings):
    assert DashboardAdapter(settings).date_range() is None


def test_cache_switches_only_after_successful_run(db, adapter):
    assert adapter.returns(["MSFT"])["MSFT"].iloc[0] == pytest.approx(0.01)
    insert_returns(db, 1, [0.03] * 10)
    assert adapter.returns(["MSFT"])["MSFT"].iloc[0] == pytest.approx(0.01)  # Treffer
    add_run(db, "data", "running", finished_at=None)
    add_run(db, "forecast", "failed")
    assert adapter.returns(["MSFT"])["MSFT"].iloc[0] == pytest.approx(0.01)  # unverändert
    add_run(db, "forecast", "success")  # auch die Forecast-Pipeline schaltet um (Q19e)
    assert adapter.returns(["MSFT"])["MSFT"].iloc[0] == pytest.approx(0.03)


def test_data_status_per_pipeline(db, adapter):
    assert adapter.data_status() == {"data": local_datetime("2026-12-20 10:00:00"), "forecast": None}
    add_run(db, "forecast", "success", finished_at="2026-12-21 08:00:00")
    assert adapter.data_status() == {"data": local_datetime("2026-12-20 10:00:00"),
                                     "forecast": local_datetime("2026-12-21 08:00:00")}


def test_performance_rows_unrounded_with_labels(adapter, settings):
    c = settings.constants["dashboard"]
    rows = adapter.performance_rows(["MSFT"], None, None)
    assert rows[0][c["asset"]] == "Microsoft Corporation"
    assert rows[0][c["ann_mean_ret"]] == pytest.approx(0.01 * 252)
    assert rows[0][c["total_ret"]] == pytest.approx(math.exp(0.1) - 1)  # ungerundet, als Anteil


# --- Market-Sektion (AP 13) -------------------------------------------------------------------

MSFT_RETURNS = [0.01, -0.02, 0.015, 0.0, 0.03, -0.01, 0.005, -0.004, 0.02, -0.015]


def test_market_vola_uses_corrected_formula(db, adapter, settings):
    insert_returns(db, 1, MSFT_RETURNS)
    add_run(db, "data", "success")
    row = adapter.performance_rows(["MSFT"], None, None)[0]
    expected = pd.Series(MSFT_RETURNS).std(ddof=1) * math.sqrt(252)  # A-01: std · sqrt(252)
    assert row[settings.constants["dashboard"]["ann_vola"]] == pytest.approx(expected, rel=1e-12)


def test_market_excludes_benchmark(adapter, settings):
    rows = adapter.performance_rows(["IWDA.L", "MSFT", "NFLX"], None, None)
    assert [r[settings.constants["dashboard"]["asset"]] for r in rows] == ["Microsoft Corporation", "Netflix, Inc."]
    assert list(adapter.cumulative_returns(["IWDA.L", "MSFT"], None, None).columns) == ["MSFT"]
    assert list(adapter.correlation(["IWDA.L", "MSFT", "NFLX"], None, None).columns) == ["MSFT", "NFLX"]
    assert adapter.performance_rows(["IWDA.L"], None, None) == []


def test_market_missing_metric_is_none(adapter, settings):
    row = adapter.performance_rows(["MSFT"], "2024-01-03", "2024-01-03")[0]  # eine Beobachtung
    assert row[settings.constants["dashboard"]["ann_vola"]] is None
    assert row[settings.constants["dashboard"]["total_ret"]] == pytest.approx(math.exp(0.01) - 1)


def test_market_cumulative_returns_start_at_1000(adapter):
    cum = adapter.cumulative_returns(["MSFT"], "2024-01-02", "2024-01-03")
    assert cum["MSFT"].tolist() == pytest.approx([1000 * math.exp(0.01), 1000 * math.exp(0.02)])


# --- App --------------------------------------------------------------------------------------

def component_ids(component) -> dict:
    found = {}
    stack = [component]
    while stack:
        node = stack.pop()
        if isinstance(node, (list, tuple)):
            stack.extend(node)
            continue
        if getattr(node, "id", None):
            found[node.id] = node
        children = getattr(node, "children", None)
        if children is not None and not isinstance(children, str):
            stack.append(children)
    return found


def test_app_layout_with_selection_sliders_and_data_status(db, settings):
    from app import create_app

    app = create_app(settings)
    ids = component_ids(app.layout())
    assert {"asset_selection", "asset_selection_store", "data_status", "market_slider",
            "portfolio_slider", "technical_slider", "stock_performance_table"} <= set(ids)
    assert ids["asset_selection_store"].storage_type == "local"
    assert [o["value"] for o in ids["asset_selection"].options] == ["MSFT", "NFLX"]
    assert ids["data_status"].children == f"Datenstand: {local_datetime('2026-12-20 10:00:00')} · Forecast: –"
    sliders = [ids[s] for s in ("market_slider", "portfolio_slider", "technical_slider")]
    assert all((s.min, s.max) == (sliders[0].min, sliders[0].max) for s in sliders)


def test_layout_reflects_new_data_without_restart(db, settings):
    from app import create_app

    app = create_app(settings)
    first = component_ids(app.layout())["market_slider"].max
    insert_returns(db, 2, [0.0] * 12, dates=pd.bdate_range("2024-01-01", periods=12).strftime("%Y-%m-%d"))
    add_run(db, "data", "success")
    assert component_ids(app.layout())["market_slider"].max > first


def post_callback(client, outputs, inputs, changed, state=()):
    output = outputs[0] if len(outputs) == 1 else ".." + "...".join(outputs) + ".."
    split = [dict(zip(("id", "property"), o.split("."))) for o in outputs]
    response = client.post("/_dash-update-component", json={
        "output": output, "outputs": split[0] if len(split) == 1 else split,
        "inputs": list(inputs), "changedPropIds": list(changed), "state": list(state)})
    return response


def test_dash_serves_layout_and_runs_callbacks(db, settings):
    """Dash-Requests über den Flask-Testclient: Layout, Abhängigkeiten ohne Zyklusfehler,
    Market-Callback mit Auswahl und Regler, Abgleich der gespeicherten Auswahl."""
    from app import create_app
    from dashboard.components.sliders import date_to_ts

    app = create_app(settings)
    client = app.server.test_client()
    assert client.get("/_dash-layout").status_code == 200
    deps = client.get("/_dash-dependencies")
    # Auswahl, Market + Styling, Technical-Zeitraum; Portfolio (AP 14): Bestandteile, Custom Weights,
    # Validierung, Hauptcallback, Zeitraum, 3 × Styling; Technical (AP 15): Asset, Grafiken,
    # Fundamentaldaten, Stock-Infos; Backtesting (AP 15): Asset, Auswahllisten, Holdout, Out-of-Sample
    assert deps.status_code == 200 and len(deps.get_json()) == 20

    value = [date_to_ts("2024-01-01"), date_to_ts("2024-01-12")]
    response = post_callback(
        client, ["cum_returns.figure", "stock_performance_table.data", "corr_heatmap.figure", "market_period.children"],
        [{"id": "asset_selection", "property": "value", "value": ["MSFT", "IWDA.L", "NFLX"]},
         {"id": "market_slider", "property": "value", "value": value}],
        ["asset_selection.value"])
    assert response.status_code == 200
    result = response.get_json()["response"]
    rows = result["stock_performance_table"]["data"]
    assert [r[settings.constants["dashboard"]["asset"]] for r in rows] == ["Microsoft Corporation", "Netflix, Inc."]
    assert [t["name"] for t in result["cum_returns"]["figure"]["data"]] == ["Microsoft Corporation", "Netflix, Inc."]

    response = post_callback(
        client, ["asset_selection.value", "asset_selection_store.data"],
        [{"id": "asset_selection", "property": "value", "value": None},
         {"id": "asset_selection_store", "property": "modified_timestamp", "value": 1}],
        ["asset_selection_store.modified_timestamp"],
        [{"id": "asset_selection_store", "property": "data", "value": ["NFLX", "IWDA.L", "GONE"]}])
    assert response.get_json()["response"] == {"asset_selection": {"value": ["NFLX"]}}
