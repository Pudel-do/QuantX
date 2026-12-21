"""U-Tests AP 15: Hilfen der Sektionen Technical/Backtesting und ihre Figuren (F-12.09–F-12.14;
V1–V9; Nachtrag W1–W4)."""

import pandas as pd

from core.dashboard_adapter import ForecastBacktestView, HoldoutView, TechnicalView
from dashboard.figures import (forecast_backtest_figure, fundamentals_figure, holdout_figure, ma_strategy_figure,
                               quote_ma_figure, return_histogram, stock_infos_figure)
from dashboard.components.kpis import direction_marker, kpi_row, kpi_tile, signed_percent
from dashboard.sections.technical import asset_dropdown_update, quote_kpis, strategy_kpis

DATES = pd.bdate_range("2024-01-01", periods=5)


def test_asset_dropdown_keeps_current_asset_if_still_selected():
    labels = {"MSFT": "Microsoft", "NFLX": "Netflix"}
    options, value = asset_dropdown_update(["MSFT", "NFLX"], labels, "NFLX")
    assert options == [{"label": "Microsoft", "value": "MSFT"}, {"label": "Netflix", "value": "NFLX"}]
    assert value == "NFLX"


def test_asset_dropdown_falls_back_to_first_or_none():
    assert asset_dropdown_update(["MSFT", "NFLX"], {}, "GONE")[1] == "MSFT"
    assert asset_dropdown_update([], {}, "MSFT") == ([], None)
    assert asset_dropdown_update(None, {}, None) == ([], None)


def _technical_view(windows=(5, 20)):
    quotes = pd.DataFrame({"quote": [1.0, None, 3.0, 4.0, 5.0], "sma1": 1.0, "sma2": 2.0}, index=DATES)
    strategy = pd.DataFrame({"position": [None, None, -1, -1, 1], "cum_returns": [0.9, 0.95, 1.0, 1.02, 1.05],
                             "cum_strategy": [None, None, 1.0, 1.1, 1.2]}, index=DATES)
    return TechnicalView(quotes=quotes, windows=windows, total_return=0.1234, annualized_return=-0.05,
                         strategy=strategy if windows else pd.DataFrame(), strategy_start=DATES[2] if windows else None,
                         outperformance=0.123, strategy_return=0.223, market_return=0.1,
                         sample=("2020-10-02", "2024-01-05") if windows else None,
                         returns=pd.Series([0.01, -0.02, 0.0]))


def test_quote_figure_with_smas_title_without_metrics_and_dates():
    fig = quote_ma_figure(_technical_view(), "Microsoft")
    assert [t.name for t in fig.data] == ["Quote", "SMA 5 Days", "SMA 20 Days"]
    assert list(fig.data[0].y) == [1.0, 1.0, 3.0, 4.0, 5.0]           # Lücke nur in der Darstellung gefüllt
    assert fig.layout.title.text == "Optimal Moving Averages – Microsoft"   # W1: ohne Kennzahlen, ohne Datum
    assert list(fig.layout.xaxis.range) == [DATES[0], DATES[-1]]


def test_quote_figure_without_ma_result_shows_only_quote():
    fig = quote_ma_figure(_technical_view(windows=None), "Netflix")
    assert [t.name for t in fig.data] == ["Quote"]


def test_ma_strategy_figure_same_range_as_quote_figure_and_plain_title():
    view = _technical_view()
    fig = ma_strategy_figure(view, "Microsoft")
    assert [t.name for t in fig.data] == ["Market Returns", "Strategy Returns", "Trading Strategy"]
    assert fig.data[2].yaxis == "y2" and fig.data[2].line.dash == "dash"
    assert fig.layout.title.text == "Trading Strategy – Microsoft"                  # W1
    assert list(fig.layout.xaxis.range) == list(quote_ma_figure(view, "Microsoft").layout.xaxis.range)  # W2
    assert list(fig.data[0].x) == list(DATES) and fig.data[0].y[0] == 0.9          # W3: Kurs vor dem Start


def test_ma_strategy_figure_without_result_is_hint():
    fig = ma_strategy_figure(_technical_view(windows=None), "Netflix")
    assert not fig.data and "Keine MA-Strategie" in fig.layout.annotations[0].text


def _texts(component) -> list[str]:
    found, stack = [], [component]
    while stack:
        node = stack.pop()
        if isinstance(node, str):
            found.append(node)
        elif isinstance(node, (list, tuple)):
            stack.extend(reversed(node))
        elif getattr(node, "children", None) is not None:
            stack.append(node.children)
    return found


def test_quote_kpis_period_returns_with_sign_and_marker():
    texts = _texts(quote_kpis(_technical_view()))
    assert texts == ["Annualized mean return", "▼", "-5.00%", "Total return", "▲", "+12.34%"]
    assert quote_kpis(TechnicalView()) == []


def test_strategy_kpis_with_optimization_period_caption():
    texts = _texts(strategy_kpis(_technical_view()))
    assert texts == ["Outperformance", "▲", "+12.30%", "Strategy return", "▲", "+22.30%", "Market return", "▲",
                     "+10.00%", "Optimierungszeitraum 02.10.2020 – 05.01.2024 (unabhängig vom Regler)"]
    assert strategy_kpis(_technical_view(windows=None)) == []


def test_kpi_tile_missing_and_zero_values_without_marker():
    assert signed_percent(None) == "–" and signed_percent(0.0) == "+0.00%"
    assert direction_marker(None) == ("", None) and direction_marker(0.0) == ("", None)
    assert _texts(kpi_tile("Total return", None)) == ["Total return", "–"]
    assert kpi_row([]) == []


def test_histogram_uses_given_returns():
    fig = return_histogram(pd.Series([0.01, -0.02, 0.0]), "Microsoft")
    assert list(fig.data[0].x) == [0.01, -0.02, 0.0] and fig.layout.title.text == "Histogram for Microsoft returns"


def test_fundamentals_figure_grouped_bars_and_empty_hint():
    table = pd.DataFrame({"revenue": [1.0, 2.0], "ebitda": [0.5, 0.7]},
                         index=pd.Index(["2023-06-30", "2024-06-30"], name="report_date"))
    table.columns.name = "measure"
    fig = fundamentals_figure(table, "Microsoft")
    assert fig.layout.barmode == "group" and [t.name for t in fig.data] == ["revenue", "ebitda"]
    assert "Keine Fundamentaldaten" in fundamentals_figure(pd.DataFrame(), "X").layout.annotations[0].text


def test_stock_infos_figure_groups_by_measure_and_shows_date():
    data = pd.DataFrame({"label": ["Microsoft", "Netflix"], "measure": ["trailingPE", "trailingPE"],
                         "value": [30.0, 40.0], "as_of_date": ["2026-12-20", "2026-12-19"]})
    fig = stock_infos_figure(data)
    assert fig.layout.barmode == "group" and list(fig.data[0].x) == ["Microsoft", "Netflix"]
    assert "As of" in fig.data[0].hovertemplate
    assert "Keine Stock-Infos" in stock_infos_figure(data.iloc[0:0]).layout.annotations[0].text


def test_backtesting_figures_actual_and_forecast_lines():
    actual = pd.DataFrame({"Actual (adj_close)": [1.0, 2.0]}, index=DATES[:2])
    predicted = pd.DataFrame({"#1 default": [1.1, 1.9], "#2 tuned ★": [0.9, 2.1]}, index=DATES[:2])
    fig = holdout_figure(HoldoutView(actual=actual, predicted=predicted), "Microsoft")
    assert [t.name for t in fig.data] == ["Actual (adj_close)", "#1 default", "#2 tuned ★"]
    assert fig.layout.title.text == "Holdout: Actual vs. Forecast for Microsoft"
    fig = forecast_backtest_figure(ForecastBacktestView(actual=actual, forecasts=predicted), "Microsoft")
    assert fig.layout.title.text == "Out-of-Sample Prediction for Microsoft"
    assert "Keine Prognose" in holdout_figure(HoldoutView(), "X").layout.annotations[0].text
