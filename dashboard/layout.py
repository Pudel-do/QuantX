"""Layout des Dashboards (F-12.01, F-12.02; AP 12).

`create_layout` wird bei jedem Laden der Seite aufgerufen (Layout als Funktion): Auswahlliste,
Datenstand und Wertebereich der Regler entsprechen damit nach einem neuen Pipeline-Lauf dem
aktuellen Stand, ohne Neustart (Q9, Q20f).
"""

from dash import html

from dashboard.sections import header, market, placeholders, portfolio


def create_layout(adapter) -> html.Div:
    divider = [html.P(" ", style={"margin": "60px 0"})]
    return html.Div([
        header.layout(adapter),
        *divider, market.layout(adapter), html.Hr(),
        *divider, portfolio.layout(adapter), html.Hr(),
        *divider, placeholders.layout(adapter, "technical"), html.Hr(),
        *divider, placeholders.layout(adapter, "backtesting"), html.Hr(),
    ], style={"padding": "0 24px"})


def register_callbacks(app, adapter) -> None:
    header.register(app, adapter)
    market.register(app, adapter)
    portfolio.register(app, adapter)
    placeholders.register(app)
