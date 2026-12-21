"""Technical-Sektion (F-12.10–F-12.14; AP 15, Entscheidungen V1–V6).

Bedienelemente und ids wie `main:core/dashboard_adapter.py:281-342` (`tick_dropdown_analysis`,
`quote_ma_line`, `ma_performance_line`, `return_hist`, `checklist_fundamentals`, `fundamentals_bar`,
`checklist_stock_infos`, `stock_infos_bar`); der Regler heißt seit AP 12 `technical_slider`.
- Asset-Auswahl aus der globalen Auswahl ohne Benchmark (V1): ein gewähltes Asset bleibt gewählt,
  solange es in der Auswahl steht, sonst das erste.
- Kursgrafik, MA-Strategie und Histogramm über `DashboardAdapter.technical_view` (V2–V4),
  Fundamentaldaten des gewählten Assets (V5), Stock-Infos über alle Assets der Auswahl (V6).
- Hinweise unter den Grafiken (z. B. Asset ohne MA-Ergebnis, ohne Fundamentaldaten).
- Nachtrag W1–W4: Kennzahlen nicht mehr im Titel, sondern als Kennzahlenleiste über der Kurs- bzw.
  Strategiegrafik (Strategie mit Optimierungszeitraum, Q20i); beide Grafiken mit gleichem
  Zeitraum; Histogramm im Reglerzeitraum.
"""

import pandas as pd
from dash import Input, Output, State, dcc, html

from dashboard.components.kpis import kpi_row
from dashboard.components.sliders import build_range_slider, register_period_display, slider_dates
from dashboard.figures import (fundamentals_figure, ma_strategy_figure, quote_ma_figure, return_histogram,
                               stock_infos_figure)
from dashboard.sections.header import SELECTION_ID

SLIDER_ID = "technical_slider"
DROPDOWN_ID = "tick_dropdown_analysis"
NOTE_STYLE = {"color": "#5d6d7e", "fontStyle": "italic", "margin": "2px 0"}


def asset_dropdown_update(tickers, labels: dict, current) -> tuple[list[dict], str | None]:
    """Optionen = Auswahl mit Anzeigenamen; Wert = bisheriges Asset, falls noch enthalten, sonst
    das erste (V1, V7)."""
    tickers = list(dict.fromkeys(tickers or []))
    options = [{"label": labels.get(t, t), "value": t} for t in tickers]
    if current in tickers:
        return options, current
    return options, (tickers[0] if tickers else None)


def quote_kpis(view) -> list:
    """Kennzahlenleiste über der Kursgrafik: Renditen im Reglerzeitraum (W1)."""
    if view.quotes.empty:
        return []
    return kpi_row([("Annualized mean return", view.annualized_return), ("Total return", view.total_return)])


def strategy_kpis(view) -> list:
    """Kennzahlenleiste über der Strategiegrafik: Werte aus `ma_strategy` für den
    Optimierungszeitraum, als Unterzeile beschriftet (W1, Q20i)."""
    if view.windows is None:
        return []
    caption = None
    if view.sample:
        first, last = (pd.Timestamp(d).strftime("%d.%m.%Y") for d in view.sample)
        caption = f"Optimierungszeitraum {first} – {last} (unabhängig vom Regler)"
    return kpi_row([("Outperformance", view.outperformance), ("Strategy return", view.strategy_return),
                    ("Market return", view.market_return)], caption)


def notes_block(notes) -> list:
    return [html.P(n, style=NOTE_STYLE) for n in notes or []]


def layout(adapter) -> html.Div:
    fundamentals = adapter.fundamental_measures
    infos = adapter.stock_info_measures
    return html.Div([
        html.H2("Technical Stock Analysis"),
        html.H3("Select stock for individual analysis"),
        dcc.Dropdown(id=DROPDOWN_ID, options=[], value=None, clearable=False),
        html.P(),
        build_range_slider(SLIDER_ID, adapter.date_range()),
        html.Div(id="technical_period", style={"marginBottom": "6px"}),
        html.Div(id="quote_kpis"),
        dcc.Graph(id="quote_ma_line"),
        html.Div(id="strategy_kpis"),
        dcc.Graph(id="ma_performance_line"),
        html.Div(id="technical_notes"),
        dcc.Graph(id="return_hist"),
        html.H3("Fundamentals"),
        dcc.Checklist(id="checklist_fundamentals", options=[{"label": m, "value": m} for m in fundamentals],
                      value=fundamentals[:1], inline=True),
        dcc.Graph(id="fundamentals_bar"),
        html.Div(id="fundamentals_notes"),
        html.H3("Stock Infos"),
        dcc.Checklist(id="checklist_stock_infos", options=[{"label": m, "value": m} for m in infos],
                      value=infos[:1], inline=True),
        dcc.Graph(id="stock_infos_bar"),
    ])


def register(app, adapter) -> None:
    @app.callback(Output(DROPDOWN_ID, "options"), Output(DROPDOWN_ID, "value"),
                  Input(SELECTION_ID, "value"), State(DROPDOWN_ID, "value"))
    def _update_assets(selection, current):
        tickers = adapter.market_tickers(selection)
        return asset_dropdown_update(tickers, adapter.labels(tickers), current)

    @app.callback(Output("quote_ma_line", "figure"), Output("ma_performance_line", "figure"),
                  Output("return_hist", "figure"), Output("technical_notes", "children"),
                  Output("quote_kpis", "children"), Output("strategy_kpis", "children"),
                  Input(DROPDOWN_ID, "value"), Input(SLIDER_ID, "value"))
    def _update_charts(ticker, slider):
        start, end = slider_dates(slider)
        view = adapter.technical_view(ticker, start, end)
        label = adapter.labels([ticker])[ticker] if ticker else ""
        return (quote_ma_figure(view, label), ma_strategy_figure(view, label),
                return_histogram(view.returns, label), notes_block(view.notes),
                quote_kpis(view), strategy_kpis(view))

    @app.callback(Output("fundamentals_bar", "figure"), Output("fundamentals_notes", "children"),
                  Input(DROPDOWN_ID, "value"), Input("checklist_fundamentals", "value"))
    def _update_fundamentals(ticker, measures):
        table, notes = adapter.fundamentals_view(ticker, measures)
        label = adapter.labels([ticker])[ticker] if ticker else ""
        return fundamentals_figure(table, label), notes_block(notes)

    @app.callback(Output("stock_infos_bar", "figure"),
                  Input(SELECTION_ID, "value"), Input("checklist_stock_infos", "value"))
    def _update_stock_infos(selection, measures):
        return stock_infos_figure(adapter.stock_infos_view(selection, measures))

    register_period_display(app, SLIDER_ID, "technical_period")
