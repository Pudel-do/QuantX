"""Portfolio-Sektion (F-12.07, F-12.08, F-11.04, F-11.05; AP 14).

Bedienelemente und ids wie `main:core/dashboard_adapter.py:187-251`; Rechnung im Portfolio-Modul
über den Adapter (`DashboardAdapter.portfolio_view`), Figur in `dashboard/figures.py`.
- `portfolio_constituents` bietet nur die Assets der globalen Auswahl an (F-12.07); neu gewählte
  Assets kommen als Bestandteil hinzu, abgewählte Bestandteile bleiben abgewählt.
- Custom Weights im Speicher der Seite (`dcc.Store` ohne `storage_type`, U4), Umverteilung über
  `core.portfolio.next_custom_weights`; Eingaben mit Anzeigenamen, neue Bestandteile mit 0.
  Nachtrag: Eingabe mit bis zu 3 Nachkommastellen (N2); gültige Stände je Zusammensetzung im
  Speicher `custom_weights_history`, beim Wiederhinzufügen vollständig wiederhergestellt (N3);
  Validierungsmeldung nur bei gewähltem CUSTOM WEIGHTS in Typ-Checkliste oder Long Positions (N4).
  Nachtrag N5: Eingabe und Meldung in Prozent (40 statt 0,4); gespeichert und gerechnet wird weiter
  mit Anteilen, Umrechnung nur hier. 3 Nachkommastellen beim Anteil (N2) = 1 Stelle in Prozent.
- Ohne Bestandteile leere Ausgaben für alle Elemente (A-20).
"""

from dash import ALL, Input, Output, State, ctx, dcc, html, no_update

from core.portfolio import WEIGHT_DECIMALS, check_custom_weights, next_custom_weights
from dashboard.components.sliders import (build_range_slider, is_at_data_edge, register_period_display,
                                          slider_dates)
from dashboard.components.tables import build_table, table_columns
from dashboard.figures import portfolio_figure
from dashboard.sections.header import SELECTION_ID
from dashboard.styles.table_styles import TABLE_CONFIG, register_table_styling, resolve_columns

SLIDER_ID = "portfolio_slider"
CONSTITUENTS_ID = "portfolio_constituents"
STORE_ID = "custom_weights_store"
HISTORY_ID = "custom_weights_history"  # gültige Stände je Zusammensetzung (N3)
INPUT_TYPE = "weight_input"
PERFORMANCE_TABLE = "portfolio_performance_table"  # T2
WEIGHT_TABLE = "weight_table"
POSITION_TABLE = "long_positions"
SPACER = {"margin": "40px 0"}
NOTE_STYLE = {"color": "#5d6d7e", "fontStyle": "italic", "margin": "2px 0"}
PERCENT_DECIMALS = WEIGHT_DECIMALS - 2  # 0,001 als Anteil = 0,1 % (N5)


def _specs(adapter, table_id):
    return resolve_columns(TABLE_CONFIG[table_id], adapter.constants)


def constituents_update(selection, options, value) -> tuple[list[dict], list[str]]:
    """Optionen = globale Auswahl; Wert = bisherige Bestandteile in der Auswahl plus neu
    hinzugekommene Assets (beim ersten Aufruf alle)."""
    selection = list(dict.fromkeys(selection or []))
    known = {o["value"] for o in options or []}
    kept = set(value or [])
    return selection, [t for t in selection if t in kept or t not in known]


def to_percent(weight) -> float:
    """Anteil → Prozentwert der Anzeige (0,4 → 40.0), gerundet auf `PERCENT_DECIMALS` (N5)."""
    return round(float(weight) * 100, PERCENT_DECIMALS)


def from_percent(value):
    """Eingabe in Prozent → Anteil (40 → 0,4); leere oder ungültige Eingaben unverändert, sie
    behandelt `next_custom_weights` (als 0)."""
    try:
        return float(value) / 100 if value is not None else None
    except (TypeError, ValueError):
        return value


def weight_inputs(weights: dict, labels: dict) -> list:
    """Eingabefelder der Custom Weights wie `main` (debounce), in Prozent 0–100 mit höchstens einer
    Nachkommastelle (N2, N5)."""
    return [html.Div([
        html.Label(f"{labels.get(t, t)} weight:"),
        dcc.Input(id={"type": INPUT_TYPE, "ticker": t}, type="number", min=0, max=100,
                  step=10 ** -PERCENT_DECIMALS, value=to_percent(w), debounce=True,
                  style={"width": "110px", "marginLeft": "6px"}),
        html.Span("%", style={"marginLeft": "4px"}),
    ], style={"marginBottom": "6px", "display": "flex", "alignItems": "center"})
        for t, w in weights.items()]


def validation_message(weights: dict, constituents, custom_selected: bool = True) -> tuple[str, dict]:
    """Validierungsanzeige der Custom Weights mit den Texten aus `main`; nur wenn CUSTOM WEIGHTS
    gewählt ist (N4)."""
    if not constituents or not custom_selected:
        return "", {"display": "none"}
    check = check_custom_weights(weights, constituents)
    if check.valid:
        return "✔️ Valid Custom Weights", {"color": "green", "fontWeight": "bold"}
    if check.state == "empty":
        return "⚠️ No Custom Weights given", {"color": "red", "fontWeight": "bold"}
    return (f"⚠️ Actual sum of Custom Weights: {check.total:.1%} \n Delta: {check.deviation:+.1%}",
            {"color": "red", "fontWeight": "bold"})


def layout(adapter) -> html.Div:
    c, types = adapter.const_cols, list(adapter.port_keys.values())
    return html.Div([
        html.H2("Portfolio Analysis"),
        html.H3("Select weight category, portfolio constituents and custom weights"),
        dcc.Dropdown(id="weight_filter", options=[c["opt_weight"], c["act_weight"]],
                     value=c["opt_weight"], clearable=False),
        html.P(),
        dcc.Checklist(id=CONSTITUENTS_ID, options=[], value=[], inline=True),
        html.P(),
        html.Div(id="weights_container"),
        html.Div(id="weights_validation_message"),
        dcc.Store(id=STORE_ID, data={}),  # Speicher der Seite (U4)
        dcc.Store(id=HISTORY_ID, data={}),
        html.P(),
        html.H3("Select portfolio type"),
        dcc.Checklist(id="portfolio_checklist", options=types, value=types[:1], inline=True),
        html.P(),
        build_range_slider(SLIDER_ID, adapter.date_range()),
        html.Div(id="portfolio_period", style={"marginBottom": "6px"}),
        dcc.Graph(id="portfolio_performances"),
        html.Div(id="portfolio_notes"),
        html.P(),
        html.H3("Portfolio performance"),
        build_table(PERFORMANCE_TABLE, c["asset"], _specs(adapter, PERFORMANCE_TABLE)),
        html.P(" ", style=SPACER),
        html.H3("Weight store for selected portfolios"),
        build_table(WEIGHT_TABLE, c["asset"], _specs(adapter, WEIGHT_TABLE)),
        html.P(" ", style=SPACER),
        html.H3("Long Positions"),
        dcc.Dropdown(id="portfolio_dropdown", options=types, value=types[0], clearable=False),
        html.P(),
        build_table(POSITION_TABLE, c["asset"], _specs(adapter, POSITION_TABLE)),
    ])


def register(app, adapter) -> None:
    weight_specs = _specs(adapter, WEIGHT_TABLE)

    @app.callback(Output(CONSTITUENTS_ID, "options"), Output(CONSTITUENTS_ID, "value"),
                  Input(SELECTION_ID, "value"),
                  State(CONSTITUENTS_ID, "options"), State(CONSTITUENTS_ID, "value"))
    def _update_constituents(selection, options, value):
        tickers, chosen = constituents_update(selection, options, value)
        labels = adapter.labels(tickers)
        return [{"label": labels[t], "value": t} for t in tickers], chosen

    @app.callback(Output(STORE_ID, "data"), Output(HISTORY_ID, "data"), Output("weights_container", "children"),
                  Input(CONSTITUENTS_ID, "value"),
                  Input({"type": INPUT_TYPE, "ticker": ALL}, "value"),
                  State({"type": INPUT_TYPE, "ticker": ALL}, "id"),
                  State(STORE_ID, "data"), State(HISTORY_ID, "data"))
    def _update_custom_weights(constituents, values, ids, stored, history):
        inputs = {i["ticker"]: from_percent(v) for i, v in zip(ids or [], values or [])}
        weights, history = next_custom_weights(stored, history, inputs, constituents)
        if ctx.triggered_id in (None, CONSTITUENTS_ID):
            return weights, history, weight_inputs(weights, adapter.labels(weights))
        return weights, history, no_update

    custom_key = adapter.port_keys["custom"]

    @app.callback(Output("weights_validation_message", "children"),
                  Output("weights_validation_message", "style"),
                  Input(STORE_ID, "data"), Input(CONSTITUENTS_ID, "value"),
                  Input("portfolio_checklist", "value"), Input("portfolio_dropdown", "value"))
    def _validate_custom_weights(weights, constituents, shown_types, position_type):
        selected = custom_key in (shown_types or []) or position_type == custom_key
        return validation_message(weights, constituents, selected)

    @app.callback(Output("portfolio_performances", "figure"), Output(PERFORMANCE_TABLE, "data"),
                  Output(WEIGHT_TABLE, "data"), Output(WEIGHT_TABLE, "columns"),
                  Output(POSITION_TABLE, "data"), Output("portfolio_notes", "children"),
                  Input("weight_filter", "value"), Input(CONSTITUENTS_ID, "value"),
                  Input(SLIDER_ID, "value"), Input("portfolio_checklist", "value"),
                  Input("portfolio_dropdown", "value"), Input(STORE_ID, "data"))
    def _update_portfolio(weight_kind, constituents, slider, shown_types, position_type, custom):
        start, end = slider_dates(slider)
        view = adapter.portfolio_view(constituents, start, end, weight_kind, shown_types, custom,
                                      position_type, is_at_data_edge(slider, adapter.date_range()))
        shown = set(view.weight_columns)
        columns = table_columns(adapter.const_cols["asset"], [s for s in weight_specs if s.label in shown])
        notes = [html.P(n, style=NOTE_STYLE) for n in view.notes]
        return (portfolio_figure(view.history, view.future, view.benchmark, start, end, adapter.const_cols),
                view.performance_rows, view.weight_rows, columns, view.position_rows, notes)

    register_period_display(app, SLIDER_ID, "portfolio_period")
    for table_id in (PERFORMANCE_TABLE, WEIGHT_TABLE, POSITION_TABLE):
        register_table_styling(app, table_id, _specs(adapter, table_id))
