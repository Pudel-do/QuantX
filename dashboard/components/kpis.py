"""Kennzahlenleiste aus Kacheln (Nachtrag W1 zu AP 15).

Kachel: Beschriftung (Satzschreibweise, ohne Doppelpunkt), Wert halbfett in der Textfarbe mit
Vorzeichen; die Richtung zusätzlich als ▲/▼ in Grün/Rot, damit sie nicht allein über die Farbe
erkennbar ist. Fehlender Wert → „–“ ohne Markierung. Optik wie die Zeitraumbox
(`dashboard/visuals/annotations.py`).
"""

from dash import html

MISSING = "–"
LABEL_COLOR = "#5d6d7e"
TEXT_COLOR = "#1c2833"
UP_COLOR = "#27ae60"
DOWN_COLOR = "#c0392b"
TILE_STYLE = {"padding": "8px 12px", "backgroundColor": "rgba(255,255,255,0.6)",
              "border": "1px solid rgba(0,0,0,0.15)", "borderRadius": "4px", "minWidth": "170px"}
ROW_STYLE = {"display": "flex", "gap": "12px", "flexWrap": "wrap", "margin": "8px 0"}
CAPTION_STYLE = {"color": LABEL_COLOR, "fontSize": "12px", "margin": "0 0 4px 0"}


def signed_percent(value) -> str:
    """Anteil → Prozent mit Vorzeichen und zwei Nachkommastellen (0,1234 → „+12.34%“)."""
    return MISSING if value is None else f"{value * 100:+.2f}%"


def direction_marker(value) -> tuple[str, str | None]:
    """▲ grün für positive, ▼ rot für negative Werte; 0 und fehlende Werte ohne Markierung."""
    if value is None or value == 0:
        return "", None
    return ("▲", UP_COLOR) if value > 0 else ("▼", DOWN_COLOR)


def kpi_tile(label: str, value) -> html.Div:
    marker, color = direction_marker(value)
    value_children = ([html.Span(marker, style={"color": color, "fontSize": "13px", "marginRight": "6px"})]
                      if marker else []) + [signed_percent(value)]
    return html.Div([
        html.Div(label, style={"color": LABEL_COLOR, "fontSize": "12px"}),
        html.Div(value_children, style={"color": TEXT_COLOR, "fontSize": "20px", "fontWeight": 600}),
    ], style=TILE_STYLE)


def kpi_row(items, caption: str | None = None) -> list:
    """Kacheln für (Beschriftung, Wert)-Paare in einer Zeile, optional mit Unterzeile."""
    if not items:
        return []
    children = [html.Div([kpi_tile(label, value) for label, value in items], style=ROW_STYLE)]
    if caption:
        children.append(html.P(caption, style=CAPTION_STYLE))
    return children
