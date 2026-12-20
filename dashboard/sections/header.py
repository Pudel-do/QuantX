"""Kopf des Dashboards (F-12.02, F-12.16; Q17f, Q17g, Q9a; AP 12).

- Datenstand: Datum und Uhrzeit (hh:mm, Ortszeit) des letzten erfolgreichen Laufs je Pipeline
  (O1, Nachtrag N1).
- Globale Asset-Auswahl: Mehrfachauswahl mit Anzeigenamen, Wert = Ticker; Eingang aller
  Sektionen. Gespeichert im Browser (`dcc.Store`, `storage_type="local"`); beim Laden mit den
  vorhandenen Assets abgeglichen. Ohne gespeicherte Auswahl: alle Assets außer der Benchmark.
"""

from dash import Input, Output, State, ctx, dcc, html, no_update

SELECTION_ID = "asset_selection"
SELECTION_STORE_ID = "asset_selection_store"  # Änderung der id verwirft gespeicherte Auswahlen (Q17g)
DATA_STATUS_ID = "data_status"


def data_status_text(status: dict) -> str:
    return (f"Datenstand: {status.get('data') or '–'} · "
            f"Forecast: {status.get('forecast') or '–'}")


def layout(adapter) -> html.Div:
    return html.Div([
        html.H1("📊 Financial Dashboard", style={"textAlign": "center"}),
        html.Div(data_status_text(adapter.data_status()), id=DATA_STATUS_ID,
                 style={"textAlign": "center", "fontSize": "13px", "color": "#5d6d7e"}),
        html.Div([
            html.Label("Assets", htmlFor=SELECTION_ID, style={"fontWeight": "bold"}),
            dcc.Dropdown(id=SELECTION_ID, options=adapter.selectable_assets(), multi=True,
                         placeholder="Assets auswählen"),
        ], style={"margin": "24px 0"}),
        dcc.Store(id=SELECTION_STORE_ID, storage_type="local"),
    ])


def selection_update(trigger, value, stored, reconcile):
    """Abgleich zwischen Auswahlfeld und gespeicherter Auswahl; liefert (Auswahlwert, Speicherwert).

    - Änderung im Auswahlfeld → speichern.
    - Laden der Seite bzw. des Speichers → gespeicherte Auswahl abgeglichen anzeigen.
    """
    if trigger == SELECTION_ID:
        return no_update, list(value or [])
    selection = reconcile(stored)
    return (no_update if selection == value else selection), no_update


def register(app, adapter) -> None:
    @app.callback(Output(SELECTION_ID, "value"), Output(SELECTION_STORE_ID, "data"),
                  Input(SELECTION_ID, "value"), Input(SELECTION_STORE_ID, "modified_timestamp"),
                  State(SELECTION_STORE_ID, "data"))
    def _sync_selection(value, _modified, stored):
        return selection_update(ctx.triggered_id, value, stored, adapter.reconcile)
