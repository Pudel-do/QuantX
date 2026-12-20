"""Gerüst der Sektionen Portfolio, Technical und Backtesting (AP 12, O3).

Portfolio und Technical haben bereits ihren Regler (F-12.03, Q20f) mit Zeitraumanzeige; die
Inhalte folgen in AP 14 (Portfolio) und AP 15 (Technical, Backtesting). Backtesting hat wie
`main` keinen Regler.
"""

from dash import html

from dashboard.components.sliders import build_range_slider, register_period_display

NOTE_STYLE = {"color": "#5d6d7e", "fontStyle": "italic"}

# Sektion → (Überschrift, Regler-id oder None, Arbeitspaket des Inhalts)
SECTIONS = {
    "portfolio": ("Portfolio Analysis", "portfolio_slider", "AP 14"),
    "technical": ("Technical Analysis", "technical_slider", "AP 15"),
    "backtesting": ("Backtesting", None, "AP 15"),
}


def layout(adapter, section: str) -> html.Div:
    title, slider_id, work_package = SECTIONS[section]
    children = [html.H2(title)]
    if slider_id:
        children += [build_range_slider(slider_id, adapter.date_range()),
                     html.Div(id=f"{section}_period", style={"marginBottom": "6px"})]
    children.append(html.P(f"Inhalt folgt in {work_package}.", style=NOTE_STYLE))
    return html.Div(children)


def register(app) -> None:
    for section, (_, slider_id, _) in SECTIONS.items():
        if slider_id:
            register_period_display(app, slider_id, f"{section}_period")
