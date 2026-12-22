"""U-Tests AP 12: Tabellen-Styling (F-12.15, Q20e, S1–S7) und Tabellenfabrik.

Die Bedingungen (`filter_query`) werden mit einem kleinen Auswerter geprüft: Jeder Wert muss in
höchstens bzw. genau einer Stufe liegen.
"""

import re

import pytest

from dashboard.components.tables import FORMATS, TEXT, build_table
from dashboard.styles.table_styles import (GREEN, NEAR_ZERO, NEUTRAL, PORT_KEYS, RED, RELATIVE_HINT,
                                           TABLE_CONFIG, ColumnSpec, _num, abs_scale_styles, base_styles,
                                           build_styles, diverging_styles, heatbar_styles,
                                           resolve_columns, volatility_styles)

COND = re.compile(r"\{[^}]+\}\s*(<=|>=|<|>)\s*(-?[0-9.eE+-]+)")
OPS = {"<": float.__lt__, "<=": float.__le__, ">": float.__gt__, ">=": float.__ge__}


def matches(query: str, value: float) -> bool:
    for group in query.split("||"):
        conditions = COND.findall(group)
        if all(OPS[op](float(value), float(num)) for op, num in conditions):
            return True
    return False


def colors_for(styles, value):
    return [s["backgroundColor"] for s in styles if matches(s["if"]["filter_query"], value)]


# --- Konfiguration ----------------------------------------------------------------------------

def test_resolve_columns_uses_labels_port_keys_and_ignores_unknown(constants):
    specs = resolve_columns({"total_ret": ("percent_signed", "diverging"), "unknown": ("number", None),
                             PORT_KEYS: ("percent", "heatbar")}, constants)
    assert specs[0] == ColumnSpec(constants["dashboard"]["total_ret"], "percent_signed", "diverging")
    assert [s.label for s in specs[1:]] == list(constants["port_keys"].values())
    assert all(s.style == "heatbar" for s in specs[1:])


def test_market_table_config_resolves_completely(constants):
    specs = resolve_columns(TABLE_CONFIG["stock_performance_table"], constants)
    assert len(specs) == len(TABLE_CONFIG["stock_performance_table"])
    assert all(s.fmt in FORMATS for s in specs)


@pytest.mark.parametrize("table_id", ["portfolio_performance_table", "long_positions"])
def test_portfolio_table_configs_resolve_completely(constants, table_id):
    """AP 14 U6: alle Spaltenschlüssel stehen in `constant.json["dashboard"]` (U2)."""
    specs = resolve_columns(TABLE_CONFIG[table_id], constants)
    assert len(specs) == len(TABLE_CONFIG[table_id])
    assert all(s.fmt in FORMATS or s.fmt == TEXT for s in specs)


def test_portfolio_table_styles(constants):
    c = constants["dashboard"]
    perf = {s.label: s for s in resolve_columns(TABLE_CONFIG["portfolio_performance_table"], constants)}
    assert (perf[c["sharpe_ratio"]].fmt, perf[c["sharpe_ratio"]].style) == ("number", "diverging")
    assert (perf[c["bench_corr"]].fmt, perf[c["bench_corr"]].style) == ("number", "abs_scale")
    weights = resolve_columns(TABLE_CONFIG["weight_table"], constants)
    assert [s.label for s in weights] == list(constants["port_keys"].values())
    assert "EQUAL WEIGHTS" not in constants["port_keys"].values()                 # Q20a
    positions = {s.label: s for s in resolve_columns(TABLE_CONFIG["long_positions"], constants)}
    assert positions[c["act_weight"]].style == "heatbar" and positions[c["long_pos"]].fmt == "integer"
    # N6: alle Gewichte in Gewichtstabelle und Long Positions mit einer Nachkommastelle
    assert all(s.fmt == "percent_1" for s in weights)
    assert positions[c["opt_weight"]].fmt == positions[c["act_weight"]].fmt == "percent_1"


def test_table_factory_text_column():
    table = build_table("t", "Asset", [ColumnSpec("D", TEXT, None), ColumnSpec("N", "integer", None)])
    columns = {c["id"]: c for c in table.columns}
    assert columns["D"] == {"id": "D", "name": "D", "type": "text"}
    assert columns["N"]["format"].to_plotly_json()["specifier"] == ".0f"


# --- divergierend (S1, S2, S5) ----------------------------------------------------------------

VALUES = [-0.30, -0.12, -1e-12, 0.0, 0.05, 0.1, 0.25]


def test_diverging_zero_and_near_zero_are_neutral():
    styles = diverging_styles(VALUES, "c")
    assert colors_for(styles, 0.0) == []
    assert colors_for(styles, NEAR_ZERO / 2) == colors_for(styles, -NEAR_ZERO / 2) == []


def test_diverging_each_value_in_exactly_one_step():
    styles = diverging_styles(VALUES, "c")
    max_abs = 0.30
    # Grenzen so, wie sie in der Bedingung stehen (Festkomma, 12 Nachkommastellen)
    edges = [float(_num(max_abs * i / 7)) for i in range(1, 8)]
    for value in [v for v in VALUES if abs(v) > NEAR_ZERO] + edges + [-e for e in edges]:
        assert len(colors_for(styles, value)) == 1, value
    assert colors_for(styles, 0.30) == [GREEN[-1]] and colors_for(styles, -0.30) == [RED[-1]]
    assert colors_for(styles, 5.0) == [GREEN[-1]]  # oberste Stufe nach außen offen
    assert colors_for(styles, edges[0]) == [GREEN[0]]  # Randwert gehört zur unteren Stufe
    assert colors_for(styles, -edges[0]) == [RED[0]]
    assert all("e-" not in s["if"]["filter_query"] for s in styles)  # keine wissenschaftliche Schreibweise


def test_diverging_scale_is_relative_and_cells_not_bold():
    styles = diverging_styles([0.01, 0.02], "c")
    assert colors_for(styles, 0.02) == [GREEN[-1]]
    assert all(s["fontWeight"] == "normal" for s in styles)
    assert diverging_styles([0.0, 0.0], "c") == [] and diverging_styles([None], "c") == []


# --- Volatilität ------------------------------------------------------------------------------

def test_volatility_min_and_max_each_in_one_step():
    styles = volatility_styles([0.1, 0.2, 0.45], "v")
    for value in (0.1, 0.15, 0.2, 0.45):
        assert len(colors_for(styles, value)) == 1
    assert colors_for(styles, 0.1) != colors_for(styles, 0.45)
    assert volatility_styles([0.2, 0.2], "v") == []


# --- Korrelation (S3) -------------------------------------------------------------------------

def test_abs_scale_one_color_by_magnitude():
    styles = abs_scale_styles([0.5], "k")
    assert colors_for(styles, 0.0) == []
    assert colors_for(styles, 0.6) == colors_for(styles, -0.6)
    assert colors_for(styles, 1.0) == [NEUTRAL[-1]] and colors_for(styles, -1.0) == [NEUTRAL[-1]]
    assert {s["backgroundColor"] for s in styles} <= set(NEUTRAL)


# --- Heatbar (S4) -----------------------------------------------------------------------------

def test_heatbar_proportional_to_weight():
    styles = heatbar_styles([0.25, 0.0, None, -0.1, 1.5], "w")
    assert [s["if"]["row_index"] for s in styles] == [0, 4]
    assert "25.0%" in styles[0]["background"] and "100.0%" in styles[1]["background"]


# --- Zusammenbau ------------------------------------------------------------------------------

def test_build_styles_keeps_base_styles():
    specs = [ColumnSpec("R", "percent_signed", "diverging"), ColumnSpec("Missing", "percent", "volatility")]
    assert build_styles([], specs) == base_styles()
    styles = build_styles([{"R": 0.1}, {"R": -0.2}], specs)
    assert styles[:2] == base_styles() and len(styles) > 2
    assert all(s["if"].get("column_id") in (None, "R") for s in styles)


def test_table_factory_formats_and_relative_hint():
    specs = [ColumnSpec("R", "percent_signed", "diverging"), ColumnSpec("S", "number", None)]
    table = build_table("t", "Asset", specs)
    columns = {c["id"]: c for c in table.columns}
    assert columns["Asset"]["type"] == "text"
    assert columns["R"]["format"] == FORMATS["percent_signed"]
    assert table.tooltip_header == {"R": RELATIVE_HINT}
    assert table.style_data_conditional == base_styles()


@pytest.mark.parametrize("fmt, specifier", [("percent_signed", "+.2%"), ("percent", ".2%"), ("percent_1", ".1%"), ("number", ".2f")])
def test_formats_show_percent_with_sign_and_numbers(fmt, specifier):
    assert FORMATS[fmt].to_plotly_json()["specifier"] == specifier


def test_formats_show_dash_for_missing_values():
    assert all(f.to_plotly_json()["nully"] == "–" for f in FORMATS.values())


def test_tooltip_duration_default_and_persistent():
    """Standard der DataTable 2000 ms; `None` lässt den Tooltip stehen (Holdout-Tabelle)."""
    specs = [ColumnSpec("S", "number", None)]
    assert build_table("t", "Asset", specs).tooltip_duration == 2000
    assert build_table("t", "Asset", specs, tooltip_duration=None).tooltip_duration is None
