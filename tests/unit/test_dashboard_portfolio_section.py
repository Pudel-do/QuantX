"""U-Tests AP 14: reine Funktionen der Portfolio-Sektion (F-12.07, F-11.05; U4)."""

import pytest

from dashboard.sections.portfolio import (constituents_update, from_percent, to_percent, validation_message,
                                          weight_inputs)


def test_constituents_first_call_takes_whole_selection():
    assert constituents_update(["A", "B"], [], []) == (["A", "B"], ["A", "B"])
    assert constituents_update(None, None, None) == ([], [])


def test_constituents_keep_deselected_and_add_new():
    options = [{"label": "A", "value": "A"}, {"label": "B", "value": "B"}]
    assert constituents_update(["A", "B", "C"], options, ["A"]) == (["A", "B", "C"], ["A", "C"])
    assert constituents_update(["B"], options, ["A", "B"]) == (["B"], ["B"])     # nur aus der Auswahl


def test_validation_messages_like_main():
    assert validation_message({"A": 0.5, "B": 0.5}, ["A", "B"])[0] == "✔️ Valid Custom Weights"
    assert validation_message({}, ["A"])[0] == "⚠️ No Custom Weights given"
    text, style = validation_message({"A": 0.7, "B": 0.5}, ["A", "B"])
    assert text == "⚠️ Actual sum of Custom Weights: 120.0% \n Delta: -20.0%" and style["color"] == "red"
    assert validation_message({"A": 0.25, "B": 0.5}, ["A", "B"])[0] == \
        "⚠️ Actual sum of Custom Weights: 75.0% \n Delta: +25.0%"
    assert validation_message({"A": 1.0}, []) == ("", {"display": "none"})


def test_validation_message_only_with_custom_selected():
    """N4: ohne gewähltes CUSTOM WEIGHTS keine Meldung."""
    assert validation_message({"A": 0.7}, ["A"], custom_selected=False) == ("", {"display": "none"})
    assert validation_message({"A": 0.7}, ["A"], custom_selected=True)[1]["color"] == "red"


def test_percent_conversion():
    """N5: Anzeige in Prozent, gespeichert als Anteil."""
    assert to_percent(0.4) == 40.0 and to_percent(0.3) == 30.0 and to_percent(1 / 6) == 16.7
    assert from_percent(40) == 0.4 and from_percent(12.5) == 0.125 and from_percent(None) is None
    assert from_percent("x") == "x"


def test_weight_inputs_in_percent_with_one_decimal():
    inputs = weight_inputs({"A": 1 / 3, "B": 0.0}, {"A": "Alpha"})
    label, field, unit = inputs[0].children
    assert label.children == "Alpha weight:" and field.id == {"type": "weight_input", "ticker": "A"}
    assert field.value == 33.3 and (field.min, field.max) == (0, 100) and unit.children == "%"
    assert field.step == pytest.approx(0.1) and field.debounce is True
    assert inputs[1].children[0].children == "B weight:" and inputs[1].children[1].value == 0.0
