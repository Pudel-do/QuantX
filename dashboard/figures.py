"""Figurenerzeugung aus DataFrames (E-04; AP 12).

Market-Sektion (F-12.04, F-12.06; AP 13): Lücken der kumulierten Renditen werden wie in `main`
nur für die Grafik vorwärts aufgefüllt (T1, `main:core/dashboard_adapter.py:583`); Beschriftung
wie `main`. Portfolio (F-12.08, AP 14): historisch durchgezogen, Zukunft gestrichelt in der Farbe
des Typs, Benchmark dünn. Technical und Backtesting (AP 15) wie `main`, mit Hinweisfiguren bei
fehlenden Daten. Spalten tragen bereits die Beschriftung (Anzeigename), nicht den Ticker.

Thread-Sicherheit (Befund der Abnahme Phase 8, 2026-12-22): Der Dash-Server führt Callbacks
parallel in Threads aus. plotly express liest die prozessweit geteilte Standardvorlage und legt
deren Unterobjekte (z. B. `template.data.bar`) beim ersten Zugriff ohne Sperre an
(`plotly.basedatatypes.BasePlotlyType.__getitem__`). Zwei gleichzeitige erste Aufrufe überschreiben
sich gegenseitig die Liste → `ValueError: Invalid value`. Alle Aufrufe von plotly express laufen
deshalb über `_px` unter einer Sperre; `go.Figure` liest die Vorlage nur über eine Kopie.
"""

import threading

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from dashboard.visuals.annotations import build_plotly_annotation

_PX_LOCK = threading.Lock()


def _px(chart, *args, **kwargs) -> go.Figure:
    """Ruft eine Funktion von plotly express unter der Sperre auf (siehe Modul-Docstring)."""
    with _PX_LOCK:
        return chart(*args, **kwargs)


def empty_figure(message: str = "Keine Daten für die Auswahl") -> go.Figure:
    fig = go.Figure()
    fig.update_layout(xaxis={"visible": False}, yaxis={"visible": False},
                      annotations=[{"text": message, "showarrow": False, "font": {"size": 14}}])
    return fig


def cumulative_returns_figure(cum_rets: pd.DataFrame, start: str, end: str, const_cols: dict) -> go.Figure:
    if cum_rets.empty or cum_rets.columns.empty:
        return empty_figure()
    shown = cum_rets.ffill()  # nur Darstellung (T1)
    fig = _px(px.line, shown, x=shown.index, y=shown.columns,
              labels={"value": "Cumulative Returns", "variable": const_cols["asset"]})
    fig.add_annotation(**build_plotly_annotation(start, end))
    fig.update_layout(title="Cumulative Stock Returns", hovermode="x unified", title_x=0.5)
    fig.update_xaxes(title_text=const_cols["date"], tickformat="%Y-%m-%d")
    fig.update_yaxes(tickformat=".2f")
    return fig


def correlation_heatmap(corr: pd.DataFrame) -> go.Figure:
    if corr.empty:
        return empty_figure()
    fig = _px(px.imshow, corr.round(2), text_auto=True, aspect="auto", color_continuous_scale="RdBu_r")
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


# --- Technical (F-12.10–F-12.14; AP 15) ------------------------------------------------------

LEGEND_TOP_LEFT = {"x": 0, "y": 1, "xanchor": "left", "yanchor": "top"}


def _period_range(view) -> list | None:
    """Gemeinsamer x-Bereich der Kurs- und Strategiegrafik: Kurstage im Reglerzeitraum (W2)."""
    index = view.quotes.index
    return [index[0], index[-1]] if len(index) else None


def quote_ma_figure(view, label: str) -> go.Figure:
    """Kurs mit optimierten SMAs wie `main:core/dashboard_adapter.py:398-450`; Titel ohne Kennzahlen
    und Datum (Kennzahlenleiste und Zeitraumbox in der Sektion, Nachtrag W1)."""
    quotes = view.quotes
    if quotes.empty:
        return empty_figure()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=quotes.index, y=quotes["quote"].ffill(), mode="lines", name="Quote",
                             line={"color": "blue"}))
    if view.windows is not None:
        for column, window, color in (("sma1", view.windows[0], "green"), ("sma2", view.windows[1], "red")):
            fig.add_trace(go.Scatter(x=quotes.index, y=quotes[column], mode="lines",
                                     name=f"SMA {window} Days", opacity=0.75,
                                     line={"color": color, "width": 1}))
    fig.update_layout(title=f"Optimal Moving Averages – {label}", xaxis_title="Date", yaxis_title="Values",
                      legend=LEGEND_TOP_LEFT, title_x=0.5)
    fig.update_xaxes(range=_period_range(view))
    return fig


def ma_strategy_figure(view, label: str) -> go.Figure:
    """Markt- gegen Strategierendite und Position wie `main:core/dashboard_adapter.py:451-481`.
    Gleicher Zeitraum wie die Kursgrafik (W2): vor dem Strategiestart zeigt „Market Returns“ den
    Kurs relativ zum Strategiestart (W3). Titel ohne Kennzahlen und Datum (W1)."""
    data = view.strategy
    if data.empty or data["cum_returns"].isna().all():
        return empty_figure("Keine MA-Strategie für dieses Asset")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=data.index, y=data["cum_returns"], mode="lines", name="Market Returns",
                             opacity=0.5))
    fig.add_trace(go.Scatter(x=data.index, y=data["cum_strategy"], mode="lines", name="Strategy Returns"))
    fig.add_trace(go.Scatter(x=data.index, y=data["position"], mode="lines", name="Trading Strategy",
                             line={"dash": "dash"}, yaxis="y2"))
    fig.update_layout(
        title=f"Trading Strategy – {label}", title_x=0.5,
        xaxis={"title": "Date", "range": _period_range(view)},
        yaxis={"title": "Cumulative Returns", "side": "right"},
        yaxis2={"title": "Trading Strategy", "overlaying": "y", "side": "left", "showgrid": False},
        legend=LEGEND_TOP_LEFT)
    return fig


def return_histogram(returns: pd.Series, label: str) -> go.Figure:
    """Tagesrenditen im Reglerzeitraum (F-12.12; Nachtrag W4, ändert V4)."""
    if returns.empty:
        return empty_figure()
    fig = go.Figure(go.Histogram(x=returns, name=label))
    fig.update_layout(title=f"Histogram for {label} returns", title_x=0.5)
    return fig


def fundamentals_figure(table: pd.DataFrame, label: str) -> go.Figure:
    """Gruppierte Balken je Berichtsdatum und Kennzahl in EUR (F-12.13, V5)."""
    if table.empty or table.columns.empty:
        return empty_figure("Keine Fundamentaldaten")
    fig = _px(px.bar, table, barmode="group", labels={"value": "EUR", "report_date": "Report Date",
                                                      "measure": "Measure"})
    fig.update_layout(title=f"Fundamentals for {label} (EUR)", title_x=0.5)
    fig.update_xaxes(type="category")
    return fig


def stock_infos_figure(data: pd.DataFrame) -> go.Figure:
    """Gruppierte Balken je Kennzahl über die Assets, Stichtag im Hover (F-12.14, V6)."""
    if data.empty:
        return empty_figure("Keine Stock-Infos für die Auswahl")
    fig = _px(px.bar, data, x="label", y="value", color="measure", barmode="group",
              hover_data={"as_of_date": True},
              labels={"label": "Asset", "value": "Value", "measure": "Measure", "as_of_date": "As of"})
    fig.update_layout(title="Stock Infos", title_x=0.5)
    return fig


# --- Backtesting (F-12.09, F-08.04, F-08.05; AP 15) ------------------------------------------

def _actual_vs_forecast(actual: pd.DataFrame, predicted: pd.DataFrame, title: str) -> go.Figure:
    if predicted.empty or predicted.columns.empty:
        return empty_figure("Keine Prognose ausgewählt")
    fig = go.Figure()
    for column in actual.columns:
        line = actual[column].dropna()
        fig.add_trace(go.Scatter(x=line.index, y=line, mode="lines", name=column,
                                 line={"color": "black", "width": 2}))
    for column in predicted.columns:
        line = predicted[column].dropna()
        fig.add_trace(go.Scatter(x=line.index, y=line, mode="lines", name=column))
    fig.update_layout(title=title, title_x=0.5, xaxis_title="Date", yaxis_title="Value",
                      hovermode="closest")
    return fig


def holdout_figure(view, label: str) -> go.Figure:
    """Ist gegen Holdout-Prognose je gewählter Bewertungsversion (F-08.04, V8)."""
    return _actual_vs_forecast(view.actual, view.predicted, f"Holdout: Actual vs. Forecast for {label}")


def forecast_backtest_figure(view, label: str) -> go.Figure:
    """Ist-Kurs gegen `future`-Prognosen je Lauf wie `main` „Out-of-Sample Prediction“ (V9)."""
    return _actual_vs_forecast(view.actual, view.forecasts, f"Out-of-Sample Prediction for {label}")
