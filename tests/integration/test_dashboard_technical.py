"""I-Tests AP 15: Technical-Sektion über Adapter, Views und Dash-Callbacks (F-12.10–F-12.14;
Q20i, Q18d/A-07, Q10, Q11/A-02; V1–V6; Nachtrag W1–W4).

Test-DB: MSFT (300 Werktage, MA-Ergebnis 5/20), NFLX (ohne MA-Ergebnis, ohne Fundamentaldaten),
IWDA.L (Benchmark). Kurse als Zufallspfad mit festem Seed (15).
"""

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import text

from core.dashboard_adapter import DashboardAdapter
from core.metrics import annualized_return, cumulate_returns, total_return
from core.strategy import backtest
from dashboard.components.sliders import date_to_ts
from tests.integration.test_dashboard import add_run, component_ids, post_callback

DATES = pd.bdate_range("2023-01-02", periods=300)
ISO = DATES.strftime("%Y-%m-%d")
START, END = ISO[150], ISO[250]


def _prices(seed, n=300):
    rng = np.random.default_rng(seed)
    return 100 * np.exp(np.cumsum(rng.normal(0.0005, 0.01, n)))


def insert_asset_prices(engine, asset_id, close, with_sma=False):
    adj = close * 0.99
    frame = pd.DataFrame({"asset_id": asset_id, "date": ISO, "close": close, "adj_close": adj})
    if with_sma:
        frame["sma_opt_short"] = pd.Series(adj).rolling(5).mean()
        frame["sma_opt_long"] = pd.Series(adj).rolling(20).mean()
    frame = frame.astype(object).where(frame.notna(), None)
    returns = np.log(adj[1:] / adj[:-1])
    with engine.begin() as conn:
        columns = ", ".join(frame.columns)
        values = ", ".join(f":{c}" for c in frame.columns)
        conn.execute(text(f"INSERT INTO price_features ({columns}) VALUES ({values})"), frame.to_dict("records"))
        conn.execute(text("INSERT INTO return_features (asset_id, date, daily_returns) VALUES (:a, :d, :r)"),
                     [{"a": asset_id, "d": d, "r": r} for d, r in zip(ISO[1:], returns)])
    return pd.Series(adj, index=DATES)


@pytest.fixture
def db(test_db):
    with test_db.begin() as conn:
        conn.execute(text(
            "INSERT INTO assets (asset_id, ticker, short_name, long_name, benchmark_flag, forecast_flag) VALUES "
            "(1, 'MSFT', 'Microsoft', NULL, false, true), (2, 'NFLX', 'Netflix', NULL, false, false), "
            "(3, 'IWDA.L', 'iShares Core MSCI World', NULL, true, false)"))
    insert_asset_prices(test_db, 1, _prices(15), with_sma=True)
    insert_asset_prices(test_db, 2, _prices(16))
    insert_asset_prices(test_db, 3, _prices(17))
    with test_db.begin() as conn:
        conn.execute(text(
            "INSERT INTO ma_strategy (asset_id, sma_short_window, sma_long_window, market_return, strategy_return, "
            "outperformance, use_train, train_ratio, sample_start, sample_end, optimized_at) VALUES "
            "(1, 5, 20, 0.1, 0.223, 0.123, false, NULL, :s, :e, '2026-12-20 10:00:00')"),
            {"s": ISO[20], "e": ISO[-1]})
        conn.execute(text(
            "INSERT INTO fundamentals (asset_id, report_date, period, measure, value) VALUES "
            "(1, '2023-06-30', 'FY', 'revenue', 200.0), (1, '2024-06-30', 'FY', 'revenue', 250.0), "
            "(1, '2023-06-30', 'FY', 'ebitda', 80.0), (1, '2024-06-30', 'FY', 'ebitda', NULL), "
            "(1, '2024-03-31', 'Q3', 'revenue', 60.0)"))
        conn.execute(text(
            "INSERT INTO stock_infos (asset_id, as_of_date, measure, value) VALUES "
            "(1, '2026-12-19', 'trailingPE', 30.0), (1, '2026-12-20', 'trailingPE', 31.0), "
            "(1, '2026-12-20', 'forwardPE', 28.0), (2, '2026-12-18', 'trailingPE', 40.0), "
            "(3, '2026-12-20', 'trailingPE', 20.0)"))
    add_run(test_db, "data", "success")
    return test_db


@pytest.fixture
def adapter(db, settings):
    return DashboardAdapter(settings)


def full_history(db, asset_id, column="adj_close"):
    with db.connect() as conn:
        df = pd.read_sql(text(f"SELECT date, {column} FROM price_features WHERE asset_id = :a ORDER BY date"),
                         conn, params={"a": asset_id})
    return pd.Series(df[column].to_numpy(), index=pd.to_datetime(df["date"]))


def test_strategy_over_full_history_only_cut_to_period(adapter, db):
    """Q20i: Position und kumulierte Renditen über die gesamte Historie, im Dashboard nur
    zugeschnitten; die Kumulierung beginnt am Reglerstart mit dem aufgelaufenen Stand."""
    view = adapter.technical_view("MSFT", START, END)
    bt = backtest(full_history(db, 1), 5, 20)
    expected = pd.DataFrame({"position": bt["position"], "cum_returns": cumulate_returns(bt["returns"], start=1),
                             "cum_strategy": cumulate_returns(bt["strategy"], start=1)}).loc[START:END]
    pd.testing.assert_frame_equal(view.strategy, expected, check_freq=False, check_dtype=False)
    assert view.strategy.index[0] == pd.Timestamp(START) and view.strategy.index[-1] == pd.Timestamp(END)
    assert view.strategy["cum_returns"].iloc[0] != pytest.approx(1.0)
    assert view.windows == (5, 20) and view.outperformance == pytest.approx(0.123)
    assert view.strategy_return == pytest.approx(0.223) and view.market_return == pytest.approx(0.1)
    assert view.sample == (ISO[20], ISO[-1])
    assert not any(n.startswith("Strategie ab") for n in view.notes)   # Start vor dem Reglerzeitraum


def test_strategy_covers_quote_period_with_price_before_start(adapter, db):
    """Nachtrag W2/W3: gleiche Tage wie die Kursgrafik; vor dem Strategiestart „Market Returns“ =
    Kurs relativ zum Tag vor der ersten Strategierendite (dort genau 1), Position und Strategie
    leer; ab dem Start unverändert wie `main`."""
    view = adapter.technical_view("MSFT", ISO[0], ISO[-1])
    quotes = full_history(db, 1)
    assert list(view.strategy.index) == list(view.quotes.index) == list(quotes.index)
    bt = backtest(quotes, 5, 20)
    first = bt.index[0]
    assert view.strategy_start == first == pd.Timestamp(ISO[20])        # SMA 20 ab Tag 19 definiert
    before = view.strategy.loc[:ISO[19]]
    np.testing.assert_allclose(before["cum_returns"], quotes.loc[:ISO[19]] / quotes.loc[ISO[19]], rtol=0, atol=1e-12)
    assert before["cum_returns"].iloc[-1] == 1.0
    assert before["position"].isna().all() and before["cum_strategy"].isna().all()
    np.testing.assert_allclose(view.strategy.loc[first:, "cum_returns"], cumulate_returns(bt["returns"], start=1),
                               rtol=0, atol=0)
    assert any(n.startswith(f"Strategie ab {first:%d.%m.%Y} verfügbar (SMA 20") for n in view.notes)


def test_quotes_follow_quote_id_with_optimized_smas(adapter, db):
    view = adapter.technical_view("MSFT", START, END)
    assert list(view.quotes.columns) == ["quote", "sma1", "sma2"]
    expected = full_history(db, 1, "adj_close").loc[START:END]
    np.testing.assert_allclose(view.quotes["quote"], expected)
    np.testing.assert_allclose(view.quotes["sma1"], full_history(db, 1, "sma_opt_short").loc[START:END])


def test_title_returns_from_daily_returns_in_period(adapter, db):
    view = adapter.technical_view("MSFT", START, END)
    with db.connect() as conn:
        rets = pd.read_sql(text("SELECT daily_returns FROM return_features WHERE asset_id = 1 "
                                "AND date BETWEEN :s AND :e"), conn, params={"s": START, "e": END})["daily_returns"]
    assert view.total_return == pytest.approx(total_return(rets), abs=1e-12)
    assert view.annualized_return == pytest.approx(annualized_return(rets), abs=1e-12)


def test_histogram_follows_period(adapter):
    """Nachtrag W4 (ändert V4): Histogramm im Reglerzeitraum."""
    short = adapter.technical_view("MSFT", START, END).returns
    full = adapter.technical_view("MSFT", ISO[0], ISO[-1]).returns
    assert len(short) == 101 and len(full) == 299
    assert short.index[0] == pd.Timestamp(START) and short.index[-1] == pd.Timestamp(END)


def test_asset_without_ma_result_only_quote(adapter):
    view = adapter.technical_view("NFLX", START, END)
    assert view.windows is None and view.strategy.empty and not view.quotes.empty
    assert any("Keine MA-Optimierung für Netflix" in n for n in view.notes)


def test_unknown_or_missing_asset_gives_empty_view(adapter):
    assert adapter.technical_view(None, START, END).quotes.empty
    assert adapter.technical_view("GONE", START, END).quotes.empty


def test_fundamentals_fy_in_measure_order_null_omitted(adapter):
    table, notes = adapter.fundamentals_view("MSFT", ["ebitda", "revenue"])
    assert list(table.columns) == ["ebitda", "revenue"]
    assert list(table.index) == ["2023-06-30", "2024-06-30"]                      # Q3 nicht enthalten
    assert table.loc["2024-06-30", "revenue"] == 250.0 and pd.isna(table.loc["2024-06-30", "ebitda"])
    assert any("ebitda (2024-06-30)" in n for n in notes)


def test_fundamentals_empty_asset_gives_hint(adapter):
    table, notes = adapter.fundamentals_view("NFLX", ["revenue"])
    assert table.empty and notes == ["Keine Fundamentaldaten für Netflix."]
    table, notes = adapter.fundamentals_view("MSFT", [])
    assert table.empty and notes == []


def test_v_latest_stock_info_newest_value_per_asset_and_measure(db):
    with db.connect() as conn:
        df = pd.read_sql(text("SELECT ticker, measure, as_of_date, value FROM v_latest_stock_info "
                              "ORDER BY ticker, measure"), conn)
    assert df.values.tolist() == [["IWDA.L", "trailingPE", "2026-12-20", 20.0],
                                  ["MSFT", "forwardPE", "2026-12-20", 28.0],
                                  ["MSFT", "trailingPE", "2026-12-20", 31.0],
                                  ["NFLX", "trailingPE", "2026-12-18", 40.0]]


def test_stock_infos_for_selection_without_benchmark(adapter):
    data = adapter.stock_infos_view(["NFLX", "MSFT", "IWDA.L"], ["trailingPE", "forwardPE"])
    assert data.values.tolist() == [["Netflix", "trailingPE", 40.0, "2026-12-18"],
                                    ["Microsoft", "trailingPE", 31.0, "2026-12-20"],
                                    ["Microsoft", "forwardPE", 28.0, "2026-12-20"]]   # NFLX ohne forwardPE (A-02)
    assert adapter.stock_infos_view([], ["trailingPE"]).empty


def test_dash_technical_callbacks(db, settings):
    from app import create_app

    app = create_app(settings)
    ids = component_ids(app.layout())
    assert ids["checklist_fundamentals"].value == ["revenue"]
    assert ids["checklist_stock_infos"].value == ["trailingPE"]
    client = app.server.test_client()

    response = post_callback(
        client, ["tick_dropdown_analysis.options", "tick_dropdown_analysis.value"],
        [{"id": "asset_selection", "property": "value", "value": ["NFLX", "MSFT", "IWDA.L"]}],
        ["asset_selection.value"], [{"id": "tick_dropdown_analysis", "property": "value", "value": "MSFT"}])
    result = response.get_json()["response"]["tick_dropdown_analysis"]
    assert [o["value"] for o in result["options"]] == ["NFLX", "MSFT"] and result["value"] == "MSFT"

    slider = [date_to_ts(START), date_to_ts(END)]
    response = post_callback(
        client, ["quote_ma_line.figure", "ma_performance_line.figure", "return_hist.figure",
                 "technical_notes.children", "quote_kpis.children", "strategy_kpis.children"],
        [{"id": "tick_dropdown_analysis", "property": "value", "value": "MSFT"},
         {"id": "technical_slider", "property": "value", "value": slider}],
        ["tick_dropdown_analysis.value"])
    result = response.get_json()["response"]
    assert [t["name"] for t in result["quote_ma_line"]["figure"]["data"]] == ["Quote", "SMA 5 Days", "SMA 20 Days"]
    assert result["ma_performance_line"]["figure"]["layout"]["title"]["text"] == "Trading Strategy – Microsoft"
    assert result["quote_ma_line"]["figure"]["layout"]["title"]["text"] == "Optimal Moving Averages – Microsoft"
    assert result["technical_notes"]["children"] == []
    assert "+12.30%" in str(result["strategy_kpis"]["children"])
    assert "Optimierungszeitraum" in str(result["strategy_kpis"]["children"])
    assert "Annualized mean return" in str(result["quote_kpis"]["children"])

    response = post_callback(
        client, ["fundamentals_bar.figure", "fundamentals_notes.children"],
        [{"id": "tick_dropdown_analysis", "property": "value", "value": "NFLX"},
         {"id": "checklist_fundamentals", "property": "value", "value": ["revenue"]}],
        ["tick_dropdown_analysis.value"])
    assert response.status_code == 200
    notes = response.get_json()["response"]["fundamentals_notes"]["children"]
    assert notes[0]["props"]["children"] == "Keine Fundamentaldaten für Netflix."
