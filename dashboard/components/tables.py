"""Tabellenfabrik (F-12.15, Q20e; AP 12): statisches Grundstyling aller Dashboard-Tabellen wie
`main:core/dashboard_adapter.py:1199-1257`, Zahlenformat über die Spaltendefinition (S6).

Gerechnet wird ungerundet; gerundet wird nur in der Anzeige. Renditen erscheinen in Prozent mit
Vorzeichen, Volatilität in Prozent, Kennzahlen wie Sharpe und Korrelation als Zahl.
Spalten mit relativer Farbskala erhalten einen Hinweis im Tooltip der Kopfzeile (S2).
Fehlende Werte erscheinen als „–“ (T4, AP 13).
"""

from dash import dash_table
from dash.dash_table.Format import Format, Scheme, Sign

from dashboard.styles.table_styles import RELATIVE_HINT, RELATIVE_SCALES, ColumnSpec, base_styles

MISSING = "–"
FORMATS = {
    "percent_signed": Format(precision=2, scheme=Scheme.percentage, sign=Sign.positive, nully=MISSING),
    "percent": Format(precision=2, scheme=Scheme.percentage, nully=MISSING),
    "percent_1": Format(precision=1, scheme=Scheme.percentage, nully=MISSING),  # Gewichte (N6)
    "number": Format(precision=2, scheme=Scheme.fixed, nully=MISSING),
    "integer": Format(precision=0, scheme=Scheme.fixed, nully=MISSING),
}
TEXT = "text"  # Textspalte ohne Zahlenformat (z. B. Kursdatum, AP 14)


def table_columns(asset_label: str, specs: list[ColumnSpec]) -> list[dict]:
    columns = [{"id": asset_label, "name": asset_label, "type": "text"}]
    columns += [{"id": s.label, "name": s.label, "type": "text"} if s.fmt == TEXT else
                {"id": s.label, "name": s.label, "type": "numeric", "format": FORMATS[s.fmt]}
                for s in specs]
    return columns


def build_table(table_id: str, asset_label: str, specs: list[ColumnSpec],
                page_size: int = 10, tooltip_duration: int | None = 2000) -> dash_table.DataTable:
    """Einheitlich gestylte DataTable; die dynamische Färbung kommt aus dem Styling-Callback.

    `tooltip_duration`: Anzeigedauer der Tooltips in ms (Standard der DataTable 2000); `None` lässt
    den Tooltip stehen, solange der Cursor auf der Zelle ist.
    """
    return dash_table.DataTable(
        id=table_id,
        columns=table_columns(asset_label, specs),
        data=[],
        page_size=page_size,
        tooltip_duration=tooltip_duration,
        tooltip_header={s.label: RELATIVE_HINT for s in specs if s.style in RELATIVE_SCALES},
        style_header={"fontWeight": "bold", "backgroundColor": "#f2f4f8",
                      "borderBottom": "2px solid #b0b0b0", "textAlign": "center", "fontSize": "14px"},
        style_cell={"padding": "8px", "fontSize": "13px", "fontFamily": "Segoe UI, Arial",
                    "border": "1px solid #e1e1e1", "textAlign": "right", "whiteSpace": "normal",
                    "height": "auto"},
        style_cell_conditional=[{"if": {"column_id": asset_label}, "textAlign": "left",
                                 "fontWeight": "bold"}],
        style_data_conditional=base_styles(),
    )
