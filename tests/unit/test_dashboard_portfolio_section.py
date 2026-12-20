"""U-Tests AP 14: reine Funktionen der Portfolio-Sektion (F-12.07, F-11.05; U4)."""

from dashboard.sections.portfolio import constituents_update, validation_message, weight_inputs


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
    assert text == "⚠️ Actual sum of Custom Weights: 1.20 \n Delta: -0.20" and style["color"] == "red"
    assert validation_message({"A": 1.0}, []) == ("", {"display": "none"})


def test_weight_inputs_with_display_names_and_rounding():
    inputs = weight_inputs({"A": 1 / 3, "B": 0.0}, {"A": "Alpha"})
    label, field = inputs[0].children
    assert label.children == "Alpha weight:" and field.id == {"type": "weight_input", "ticker": "A"}
    assert field.value == 0.3333 and field.debounce is True
    assert inputs[1].children[0].children == "B weight:" and inputs[1].children[1].value == 0.0
