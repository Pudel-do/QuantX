"""Figurenerzeugung aus DataFrames (E-04; AP 12).

Market-Sektion (F-12.04, F-12.06; AP 13): Lücken der kumulierten Renditen werden wie in `main`
nur für die Grafik vorwärts aufgefüllt (T1, `main:core/dashboard_adapter.py:583`); Beschriftung
wie `main`. Die Figuren der übrigen Sektionen folgen in AP 14/15. Spalten tragen bereits die
Beschriftung (Anzeigename), nicht den Ticker.
"""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from dashboard.visuals.annotations import build_plotly_annotation


def empty_figure(message: str = "Keine Daten für die Auswahl") -> go.Figure:
    fig = go.Figure()
    fig.update_layout(xaxis={"visible": False}, yaxis={"visible": False},
                      annotations=[{"text": message, "showarrow": False, "font": {"size": 14}}])
    return fig


def cumulative_returns_figure(cum_rets: pd.DataFrame, start: str, end: str, const_cols: dict) -> go.Figure:
    if cum_rets.empty or cum_rets.columns.empty:
        return empty_figure()
    shown = cum_rets.ffill()  # nur Darstellung (T1)
    fig = px.line(shown, x=shown.index, y=shown.columns,
                  labels={"value": "Cumulative Returns", "variable": const_cols["asset"]})
    fig.add_annotation(**build_plotly_annotation(start, end))
    fig.update_layout(title="Cumulative Stock Returns", hovermode="x unified", title_x=0.5)
    fig.update_xaxes(title_text=const_cols["date"], tickformat="%Y-%m-%d")
    fig.update_yaxes(tickformat=".2f")
    return fig


def correlation_heatmap(corr: pd.DataFrame) -> go.Figure:
    if corr.empty:
        return empty_figure()
    fig = px.imshow(corr.round(2), text_auto=True, aspect="auto", color_continuous_scale="RdBu_r")
    fig.update_layout(title="Return Correlation Heatmap", title_x=0.5)
    return fig
