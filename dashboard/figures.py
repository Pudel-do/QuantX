"""Figurenerzeugung aus DataFrames (E-04; AP 12).

Market-Sektion (F-12.04, F-12.06; AP 13): Lücken der kumulierten Renditen werden wie in `main`
nur für die Grafik vorwärts aufgefüllt (T1, `main:core/dashboard_adapter.py:583`); Beschriftung
wie `main`. Portfolio (F-12.08, AP 14): historisch durchgezogen, Zukunft gestrichelt in der Farbe
des Typs, Benchmark dünn. Die Figuren der Technical-Sektion folgen in AP 15. Spalten tragen bereits
die Beschriftung (Anzeigename), nicht den Ticker.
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


def portfolio_figure(history: pd.DataFrame, future: pd.DataFrame, benchmark: pd.Series | None,
                     start: str, end: str, const_cols: dict) -> go.Figure:
    """Kumulierte Portfoliorenditen je Typ wie `main:core/dashboard_adapter.py:997-1018`."""
    if history.empty or history.columns.empty:
        return empty_figure()
    colors = px.colors.qualitative.Plotly
    fig = go.Figure()
    for i, column in enumerate(history.columns):
        color = colors[i % len(colors)]
        fig.add_trace(go.Scatter(x=history.index, y=history[column], mode="lines", name=column,
                                 legendgroup=column, line={"color": color}))
        if column in future.columns:
            line = future[column].dropna()
            fig.add_trace(go.Scatter(x=line.index, y=line, mode="lines", name=f"{column} (Forecast)",
                                     legendgroup=column, line={"color": color, "dash": "dash"}))
    if benchmark is not None and not benchmark.empty:
        fig.add_trace(go.Scatter(x=benchmark.index, y=benchmark, mode="lines", name=benchmark.name,
                                 line={"width": 1, "color": "#7f8c8d"}))
    fig.add_annotation(**build_plotly_annotation(start, end))
    fig.update_layout(title="Portfolio Performance", hovermode="x unified", title_x=0.5,
                      yaxis_title="Cumulative Returns")
    fig.update_xaxes(title_text=const_cols["date"], tickformat="%Y-%m-%d")
    fig.update_yaxes(tickformat=".2f")
    return fig
