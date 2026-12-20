"""Zeitraumregler (F-12.03, Q20f; AP 12).

Drei Regler (Market, Portfolio, Technical) entstehen über `build_range_slider`. Werte sind
Unix-Zeitstempel in Sekunden; die Umrechnung erfolgt in beide Richtungen in UTC, unabhängig
von der Zeitzone des Servers (kein `datetime.fromtimestamp`, Befund 9.7).
Der Wertebereich kommt aus dem Dashboard-Cache (frühestes bis spätestes Datum in
`return_features` über alle Assets); die Vorbelegung ist der volle Bereich.
"""

import pandas as pd
from dash import Input, Output, dcc

from dashboard.visuals.annotations import build_dash_annotation

DAY_SECONDS = 24 * 60 * 60


def date_to_ts(day) -> int:
    """Datum (ISO-Text, date oder Timestamp) → Zeitstempel um 00:00 UTC."""
    ts = pd.Timestamp(day)
    ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
    return int(ts.normalize().timestamp())


def ts_to_date(ts) -> str:
    """Zeitstempel → ISO-Datum in UTC."""
    return pd.Timestamp(int(ts), unit="s", tz="UTC").strftime("%Y-%m-%d")


def slider_dates(value) -> tuple[str, str]:
    """Reglerwert [Start, Ende] → (Start, Ende) als ISO-Datum."""
    start, end = value
    return ts_to_date(start), ts_to_date(end)


def slider_config(date_range) -> dict:
    """Eigenschaften des Reglers für einen Datumsbereich (min, max) mit Jahresmarken; ohne
    Daten (`date_range` None) ein gesperrter Regler."""
    if date_range is None:
        return {"min": 0, "max": DAY_SECONDS, "value": [0, DAY_SECONDS], "step": DAY_SECONDS,
                "marks": {}, "disabled": True}
    first, last = date_range
    lo, hi = date_to_ts(first), date_to_ts(last)
    marks = {}
    for year in range(pd.Timestamp(first).year, pd.Timestamp(last).year + 1):
        mark = date_to_ts(f"{year}-01-01")
        if lo <= mark <= hi:
            marks[mark] = str(year)
    return {"min": lo, "max": hi, "value": [lo, hi], "step": DAY_SECONDS, "marks": marks,
            "disabled": False}


def build_range_slider(slider_id: str, date_range) -> dcc.RangeSlider:
    """Gemeinsame Erzeugung der Zeitraumregler aller Sektionen."""
    return dcc.RangeSlider(id=slider_id, allowCross=False, **slider_config(date_range))


def is_at_data_edge(value, date_range) -> bool:
    """„Reglerende am Datenrand“ (Q20c): oberer Reglerwert = Maximum des Bereichs."""
    return date_range is not None and int(value[1]) >= date_to_ts(date_range[1])


def register_period_display(app, slider_id: str, output_id: str) -> None:
    """Textanzeige des gewählten Zeitraums einer Sektion (Q20f)."""
    @app.callback(Output(output_id, "children"), Input(slider_id, "value"))
    def _show_period(value):
        return build_dash_annotation(*slider_dates(value))
