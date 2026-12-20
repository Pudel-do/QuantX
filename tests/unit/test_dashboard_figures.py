"""U-Tests AP 13: Figuren der Market-Sektion (F-12.04, F-12.06; T1)."""

import numpy as np
import pandas as pd

from dashboard.figures import correlation_heatmap, cumulative_returns_figure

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
