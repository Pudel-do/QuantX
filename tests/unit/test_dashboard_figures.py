"""U-Tests AP 13: Figuren der Market-Sektion (F-12.04, F-12.06; T1)."""

import numpy as np
import pandas as pd

from dashboard.figures import correlation_heatmap, cumulative_returns_figure, portfolio_figure

CONST = {"asset": "Asset", "date": "Date"}


def test_cumulative_figure_fills_gaps_only_for_display():
    idx = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"])
    cum = pd.DataFrame({"A": [np.nan, 1010.0, np.nan, 1020.0], "B": [1001.0, 1002.0, 1003.0, 1004.0]}, index=idx)
    fig = cumulative_returns_figure(cum, "2024-01-02", "2024-01-05", CONST)
    traces = {t.name: list(t.y) for t in fig.data}
    assert np.isnan(traces["A"][0])  # vor dem ersten Wert bleibt die Lücke
    assert traces["A"][1:] == [1010.0, 1010.0, 1020.0]
    assert np.isnan(cum.loc[idx[2], "A"])  # Eingabe unverändert
    assert fig.layout.yaxis.title.text == "Cumulative Returns"
    assert fig.layout.legend.title.text == "Asset"


def test_empty_selection_gives_hint_figures():
    empty = pd.DataFrame(index=pd.DatetimeIndex([]))
    assert "Keine Daten" in cumulative_returns_figure(empty, "a", "b", CONST).layout.annotations[0].text
    assert "Keine Daten" in correlation_heatmap(pd.DataFrame()).layout.annotations[0].text


def test_portfolio_figure_solid_history_dashed_future_thin_benchmark():
    idx = pd.bdate_range("2024-01-01", periods=3)
    history = pd.DataFrame({"MIN": [1000.0, 1001.0, 1002.0], "MAX": [1000.0, 999.0, 1003.0]}, index=idx)
    future = pd.DataFrame({"MIN": [1002.0, 1004.0]}, index=[idx[-1], idx[-1] + pd.offsets.BDay()])
    bench = pd.Series([1000.0, 1000.5], index=idx[1:], name="Benchmark (World)")
    fig = portfolio_figure(history, future, bench, "2024-01-01", "2024-01-03", {"date": "Date"})
    names = [t.name for t in fig.data]
    assert names == ["MIN", "MIN (Forecast)", "MAX", "Benchmark (World)"]
    assert fig.data[1].line.dash == "dash" and fig.data[1].line.color == fig.data[0].line.color
    assert fig.data[3].line.width == 1


def test_portfolio_figure_empty():
    fig = portfolio_figure(pd.DataFrame(), pd.DataFrame(), None, "2024-01-01", "2024-01-03", {"date": "Date"})
    assert len(fig.data) == 0 and fig.layout.annotations
