"""Backtesting-Sektion (F-12.09, F-08.04, F-08.05; AP 15, Entscheidungen V7–V11).

Ids wie `main:core/dashboard_adapter.py:253-279` (`tick_dropdown_models`, `checklist_models`,
`quote_backtest_line`, `validation_table`); wie `main` ohne Zeitraumregler.
- Asset-Auswahl (V7): globale Auswahl ohne Benchmark, nur Assets mit Bewertungsversionen oder
  Prognosen (Q7b, Q17f).
- Holdout (V8, Q5c-Nachtrag): Mehrfachauswahl aller Bewertungsversionen des Assets (aktives Modell
  ★, vorbelegt); Grafik Ist gegen Prognose und `validation_table` je gewählter Version, Parameter
  der Konfiguration als Tooltip der Spalte „Model“, ohne automatisches Ausblenden
  (`tooltip_duration=None`; Nachtrag B1 nach Phase 8).
- Out-of-Sample (V9, A-14, A-21): Mehrfachauswahl der Prognoseläufe (jeweils vom damals aktiven
  Modell), vorbelegt mit dem neuesten Lauf mit Ist-Kursen; Grafik und `forecast_backtest_table`
  mit RMSE/MAE/MAPE je Lauf (bei Bedarf berechnet, Q7c) und Horizont (Q19i). Der Lauf, den die
  Portfolio-Sektion verwendet, ist in Auswahl und Legende mit `PORTFOLIO_MARK` gekennzeichnet.
"""

from dash import Input, Output, State, dcc, html

from core.dashboard_adapter import PORTFOLIO_MARK
from dashboard.components.tables import build_table
from dashboard.figures import forecast_backtest_figure, holdout_figure
from dashboard.sections.header import SELECTION_ID
from dashboard.sections.technical import asset_dropdown_update, notes_block
from dashboard.styles.table_styles import TABLE_CONFIG, resolve_columns

DROPDOWN_ID = "tick_dropdown_models"
MODELS_ID = "checklist_models"
RUNS_ID = "forecast_runs"
VALIDATION_TABLE = "validation_table"
BACKTEST_TABLE = "forecast_backtest_table"
NOTE_STYLE = {"color": "#5d6d7e", "fontStyle": "italic", "margin": "2px 0"}


def _specs(adapter, table_id):
    return resolve_columns(TABLE_CONFIG[table_id], adapter.constants)


def layout(adapter) -> html.Div:
    c = adapter.const_cols
    return html.Div([
        html.H2("Backtesting of Forecast Models"),
        html.H3("Select stock for forecast performance"),
        dcc.Dropdown(id=DROPDOWN_ID, options=[], value=None, clearable=False),
        html.Div(id="backtesting_notes"),
        html.H3("Holdout: Actual vs. Forecast"),
        dcc.Dropdown(id=MODELS_ID, options=[], value=[], multi=True, placeholder="Modelle auswählen"),
        html.P("★ = Modell, das dem aktiven Prognosemodell zugrunde liegt; Metadaten und Parameter im "
               "Tooltip der Spalte „Model“ (bleibt stehen, solange der Cursor auf der Zelle ist).",
               style=NOTE_STYLE),
        dcc.Graph(id="holdout_line"),
        build_table(VALIDATION_TABLE, c["model"], _specs(adapter, VALIDATION_TABLE), tooltip_duration=None),
        html.H3("Out-of-Sample Forecasts"),
        dcc.Dropdown(id=RUNS_ID, options=[], value=[], multi=True, placeholder="Prognoseläufe auswählen"),
        html.P(f"{PORTFOLIO_MARK} = Lauf, den die Portfolio-Sektion für die zukünftige Portfoliorendite "
               "verwendet (neueste Prognose des Assets).", style=NOTE_STYLE),
        dcc.Graph(id="quote_backtest_line"),
        build_table(BACKTEST_TABLE, c["forecast_date"], _specs(adapter, BACKTEST_TABLE)),
        html.Div(id="forecast_backtest_notes"),
    ])


def register(app, adapter) -> None:
    @app.callback(Output(DROPDOWN_ID, "options"), Output(DROPDOWN_ID, "value"),
                  Output("backtesting_notes", "children"),
                  Input(SELECTION_ID, "value"), State(DROPDOWN_ID, "value"))
    def _update_assets(selection, current):
        tickers = adapter.backtest_tickers(selection)
        options, value = asset_dropdown_update(tickers, adapter.labels(tickers), current)
        notes = [] if tickers else ["Keine Assets mit Prognosemodellen in der Auswahl."]
        return options, value, notes_block(notes)

    @app.callback(Output(MODELS_ID, "options"), Output(MODELS_ID, "value"),
                  Output(RUNS_ID, "options"), Output(RUNS_ID, "value"),
                  Input(DROPDOWN_ID, "value"))
    def _update_choices(ticker):
        models, model_default = adapter.model_options(ticker)
        runs, run_default = adapter.forecast_run_options(ticker)
        return models, model_default, runs, run_default

    @app.callback(Output("holdout_line", "figure"), Output(VALIDATION_TABLE, "data"),
                  Output(VALIDATION_TABLE, "tooltip_data"),
                  Input(DROPDOWN_ID, "value"), Input(MODELS_ID, "value"))
    def _update_holdout(ticker, version_ids):
        view = adapter.holdout_view(ticker, version_ids)
        label = adapter.labels([ticker])[ticker] if ticker else ""
        return holdout_figure(view, label), view.rows, view.tooltips

    @app.callback(Output("quote_backtest_line", "figure"), Output(BACKTEST_TABLE, "data"),
                  Output("forecast_backtest_notes", "children"),
                  Input(DROPDOWN_ID, "value"), Input(RUNS_ID, "value"))
    def _update_forecast_backtest(ticker, runs):
        view = adapter.forecast_backtest_view(ticker, runs)
        label = adapter.labels([ticker])[ticker] if ticker else ""
        return forecast_backtest_figure(view, label), view.rows, notes_block(view.notes)
