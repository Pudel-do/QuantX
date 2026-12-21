"""Tabellen-Styling (F-12.15, Q20e; AP 12).

Stilarten aus `main` (`main:core/dashboard_adapter.py:1259-1441`) mit den Verbesserungen S1–S7:
- `diverging`: 7 rote und 7 grüne Stufen relativ zum größten Betrag der Tabelle (S2), Stufen als
  halboffene Intervalle, 0 und Werte nahe 0 neutral (S1).
- `volatility`: 7 Stufen von grün nach orange zwischen Minimum und Maximum der Tabelle.
- `abs_scale`: eine Farbe nach Betrag auf fester Skala 0–1, z. B. Korrelation (S3).
- `heatbar`: Balken proportional zum Gewicht, absolute Skala 0–100 % (S4).
Gefärbte Zellen in normaler Schriftstärke (S5); Zahlenformat über die Spaltendefinition der
Tabellenfabrik (S6, `dashboard/components/tables.py`); Rot/Grün bleibt, Vorzeichen aus S6 (S7).

Konfiguration je Tabelle: Spaltenschlüssel aus `constant.json["dashboard"]` → (Format, Stilart);
`PORT_KEYS` steht für alle Gewichtsspalten aus `constant.json["port_keys"]`. Keine fest
verdrahteten Spaltennamen; unbekannte Schlüssel werden ignoriert. Ein Styling-Callback je
Tabelle über `register_table_styling`; die Ausgabe enthält Grundstyles und dynamische Styles.
"""

import logging
from dataclasses import dataclass

import pandas as pd
from dash import Input, Output

log = logging.getLogger(__name__)

PORT_KEYS = "@port_keys"
STEPS = 7
NEAR_ZERO = 1e-9  # Beträge bis hierhin gelten als 0 (neutral, S1)
TEXT_COLOR = "#1c2833"
RED = ["#fdecea", "#f9c5c0", "#f19c99", "#ea7a73", "#e05d55", "#d64541", "#c0392b"]
GREEN = ["#eafaf1", "#d4f4e2", "#b8eccc", "#8fd9a8", "#5cc98a", "#2eb872", "#27ae60"]
VOLATILITY = ["#eafaf1", "#d4f4e2", "#b8eccc", "#f9f3cf", "#fde2b8", "#f5b183", "#e67e22"]
NEUTRAL = ["#f0f4f8", "#dce6f0", "#c5d6e8", "#a9c3dd", "#8aaed1", "#6b97c3", "#4f81b4"]
HEATBAR_COLOR = "#d6e9f8"
RELATIVE_SCALES = ("diverging", "volatility")
RELATIVE_HINT = "Farbskala relativ zu den Werten der Tabelle"

# Spaltenschlüssel → (Format, Stilart); Backtesting-Tabellen seit AP 15 (V11).
# Tabellen-ids wie main; die Portfolio-Tabelle heißt `portfolio_performance_table` (T2, AP 14 U6).
TABLE_CONFIG = {
    "stock_performance_table": {
        "total_ret": ("percent_signed", "diverging"),
        "ann_mean_ret": ("percent_signed", "diverging"),
        "ann_vola": ("percent", "volatility"),
    },
    "portfolio_performance_table": {
        "total_ret": ("percent_signed", "diverging"),
        "ann_mean_ret": ("percent_signed", "diverging"),
        "ann_vola": ("percent", "volatility"),
        "sharpe_ratio": ("number", "diverging"),
        "bench_corr": ("number", "abs_scale"),
    },
    "weight_table": {
        PORT_KEYS: ("percent_1", "heatbar"),  # Gewichte mit einer Nachkommastelle (N6)
    },
    "long_positions": {
        "opt_weight": ("percent_1", "heatbar"),
        "act_weight": ("percent_1", "heatbar"),
        "long_pos": ("integer", None),
        "amount": ("number", None),
        "price": ("number", None),
        "price_date": ("text", None),
    },
    # Backtesting (AP 15, V11): nur Formate, keine Farbskala (wie `main`: `validation_table` statisch)
    "validation_table": {
        "origin": ("text", None),
        "active": ("text", None),
        "trained_at": ("text", None),
        "data_end": ("text", None),
        "horizon": ("integer", None),
        "eval_window": ("text", None),
        "n_obs": ("integer", None),
        "rmse": ("number", None),
        "mae": ("number", None),
        "mape": ("percent", None),
    },
    "forecast_backtest_table": {
        "config": ("text", None),
        "origin": ("text", None),
        "horizon": ("integer", None),
        "n_obs": ("integer", None),
        "rmse": ("number", None),
        "mae": ("number", None),
        "mape": ("percent", None),
    },
}


@dataclass(frozen=True)
class ColumnSpec:
    label: str
    fmt: str
    style: str | None


def resolve_columns(table_config: dict, constants: dict) -> list[ColumnSpec]:
    """Konfiguration einer Tabelle → Spalten mit Anzeigenamen aus `constant.json`."""
    names = constants.get("dashboard", {})
    specs = []
    for key, (fmt, style) in table_config.items():
        if key == PORT_KEYS:
            specs += [ColumnSpec(label, fmt, style) for label in constants.get("port_keys", {}).values()]
        elif key in names:
            specs.append(ColumnSpec(names[key], fmt, style))
        else:
            log.debug(f"Tabellen-Styling: Spaltenschlüssel {key!r} unbekannt, ignoriert")
    return specs


def _numeric(values) -> pd.Series:
    return pd.to_numeric(pd.Series(values, dtype=object), errors="coerce")


def _num(x: float) -> str:
    """Grenze in Festkomma (keine wissenschaftliche Schreibweise in `filter_query`)."""
    return f"{float(x):.12f}"


def _style(column: str, query: str, color: str) -> dict:
    return {"if": {"filter_query": query, "column_id": column}, "backgroundColor": color,
            "color": TEXT_COLOR, "fontWeight": "normal"}


def _magnitude_steps(column: str, edges: list[float], colors: list[str]) -> list[dict]:
    """Stufen nach Betrag: positiv (a, b], negativ [-b, -a); die oberste Stufe ist nach außen
    offen. Jede Grenze wird als ein Text für beide Nachbarstufen verwendet, daher liegt jeder Wert
    mit Betrag > `edges[0]` in genau einer Stufe."""
    c = "{" + column + "}"
    bounds = [_num(e) for e in edges]
    styles = []
    for i, color in enumerate(colors):
        a, b = bounds[i], bounds[i + 1]
        last = i == len(colors) - 1
        positive = f"{c} > {a}" + ("" if last else f" && {c} <= {b}")
        negative = f"{c} < -{a}" + ("" if last else f" && {c} >= -{b}")
        styles.append((positive, negative, color))
    return styles


def diverging_styles(values, column: str, steps: int = STEPS) -> list[dict]:
    """S1/S2: 7 grüne und 7 rote Stufen relativ zum größten Betrag der Tabelle; |Wert| ≤
    `NEAR_ZERO` bleibt neutral. Jeder andere Wert liegt in genau einer Stufe."""
    series = _numeric(values).dropna()
    max_abs = series.abs().max() if not series.empty else 0.0
    if max_abs <= NEAR_ZERO:
        return []
    edges = [max(max_abs * i / steps, NEAR_ZERO) for i in range(steps + 1)]
    styles = []
    for i, (positive, negative, _) in enumerate(_magnitude_steps(column, edges, GREEN[:steps])):
        styles += [_style(column, positive, GREEN[i]), _style(column, negative, RED[i])]
    return styles


def volatility_styles(values, column: str, steps: int = STEPS) -> list[dict]:
    """Stufen [a, b) zwischen Minimum und Maximum der Tabelle; unterste und oberste Stufe nach
    außen offen, damit Minimum und Maximum sicher erfasst sind."""
    series = _numeric(values).dropna()
    if series.empty or series.max() - series.min() < 1e-12:
        return []
    lo, hi = series.min(), series.max()
    bounds = [_num(lo + (hi - lo) * i / steps) for i in range(steps + 1)]
    c = "{" + column + "}"
    styles = []
    for i in range(steps):
        conditions = []
        if i > 0:
            conditions.append(f"{c} >= {bounds[i]}")
        if i < steps - 1:
            conditions.append(f"{c} < {bounds[i + 1]}")
        styles.append(_style(column, " && ".join(conditions), VOLATILITY[i]))
    return styles


def abs_scale_styles(values, column: str, steps: int = STEPS) -> list[dict]:
    """S3: eine Farbe nach Betrag auf fester Skala 0–1 (Korrelation); Betrag ≤ `NEAR_ZERO` neutral.
    Je Stufe ein Eintrag für positive und einer für negative Werte (gleiche Farbe)."""
    edges = [max(i / steps, NEAR_ZERO) for i in range(steps + 1)]
    styles = []
    for positive, negative, color in _magnitude_steps(column, edges, NEUTRAL[:steps]):
        styles += [_style(column, positive, color), _style(column, negative, color)]
    return styles


def heatbar_styles(values, column: str) -> list[dict]:
    """S4: Balkenlänge = Gewicht in Prozent (0–100 %, begrenzt); 0, negative und fehlende Werte
    ohne Balken. Zeilenbezug über `row_index` der sichtbaren Seite."""
    styles = []
    for i, value in enumerate(_numeric(values)):
        if pd.isna(value) or value <= 0:
            continue
        pct = min(float(value), 1.0) * 100
        styles.append({"if": {"row_index": i, "column_id": column},
                       "background": f"linear-gradient(90deg, {HEATBAR_COLOR} {pct:.1f}%, transparent {pct:.1f}%)",
                       "paddingBottom": 2, "paddingTop": 2})
    return styles


STYLE_FUNCTIONS = {
    "diverging": diverging_styles,
    "volatility": volatility_styles,
    "abs_scale": abs_scale_styles,
    "heatbar": heatbar_styles,
}


def base_styles() -> list[dict]:
    """Grundstyles aller Tabellen (Zebra, Hover wie `main`); bleiben bei dynamischer Färbung erhalten."""
    return [
        {"if": {"row_index": "odd"}, "backgroundColor": "#fafafa"},
        {"if": {"state": "active"}, "backgroundColor": "#e6f2ff", "border": "1px solid #3399ff"},
    ]


def build_styles(rows, specs: list[ColumnSpec]) -> list[dict]:
    """Grundstyles plus dynamische Styles für die angezeigten Zeilen."""
    styles = base_styles()
    if not rows:
        return styles
    df = pd.DataFrame(rows)
    for spec in specs:
        if spec.style is None or spec.label not in df.columns:
            continue
        styles += STYLE_FUNCTIONS[spec.style](df[spec.label].tolist(), spec.label)
    return styles


def register_table_styling(app, table_id: str, specs: list[ColumnSpec]) -> None:
    """Ein Styling-Callback je Tabelle (Q20e), registriert in den Callbacks der Sektion."""
    @app.callback(Output(table_id, "style_data_conditional"),
                  Input(table_id, "derived_viewport_data"))
    def _style_table(rows):
        return build_styles(rows, specs)
