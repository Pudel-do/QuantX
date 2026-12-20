"""Market-Sektion (F-12.04–F-12.06; AP 12 Gerüst, AP 13 vollständig).

Assets der globalen Auswahl ohne Benchmark (T3), Zeitraum über den Market-Regler; kumulierte
Renditen, Performance-Tabelle und Korrelationsmatrix über `core.metrics` (im Adapter), Figuren
in `dashboard/figures.py`. Ersetzt `dashboard/callbacks.py`.
"""

from dash import Input, Output, dcc, html

from dashboard.components.sliders import build_range_slider, slider_dates
from dashboard.components.tables import build_table
from dashboard.figures import correlation_heatmap, cumulative_returns_figure
from dashboard.sections.header import SELECTION_ID
from dashboard.styles.table_styles import TABLE_CONFIG, register_table_styling, resolve_columns
from dashboard.visuals.annotations import build_dash_annotation

SLIDER_ID = "market_slider"
TABLE_ID = "stock_performance_table"  # wie main (T2)
SPACER = {"margin": "40px 0"}


def _specs(adapter):
    return resolve_columns(TABLE_CONFIG[TABLE_ID], adapter.constants)


def layout(adapter) -> html.Div:
    return html.Div([
        html.H2("Market Analysis"),
        build_range_slider(SLIDER_ID, adapter.date_range()),
        dcc.Graph(id="cum_returns"),
        html.Div(id="market_period", style={"marginBottom": "6px"}),
        html.P(" ", style=SPACER),
        build_table(TABLE_ID, adapter.const_cols["asset"], _specs(adapter)),
        html.P(" ", style=SPACER),
        html.H3("Correlation Matrix"),
        dcc.Graph(id="corr_heatmap"),
    ])


def register(app, adapter) -> None:
    @app.callback(Output("cum_returns", "figure"), Output(TABLE_ID, "data"),
                  Output("corr_heatmap", "figure"), Output("market_period", "children"),
                  Input(SELECTION_ID, "value"), Input(SLIDER_ID, "value"))
    def _update_market(selection, slider):
        start, end = slider_dates(slider)
        tickers = selection or []
        labels = adapter.labels(tickers)
        cum_rets = adapter.cumulative_returns(tickers, start, end).rename(columns=labels)
        corr = adapter.correlation(tickers, start, end).rename(index=labels, columns=labels)
        return (cumulative_returns_figure(cum_rets, start, end, adapter.const_cols),
                adapter.performance_rows(tickers, start, end),
                correlation_heatmap(corr),
                build_dash_annotation(start, end))

    register_table_styling(app, TABLE_ID, _specs(adapter))
