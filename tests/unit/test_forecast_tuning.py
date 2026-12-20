"""U-Tests AP 11b: Suchraum des Tunings, Abbildung auf Konfigurationen, Auswahl der Assets
(F-07.07; Q19c, Q19e; N1, N2). Ohne Training und ohne Keras-Tuner-Suche."""

import copy

import pytest

from core.model_configs import make_definition
from pipeline.forecast.tuning import (SEARCH_KEYS, SearchSpaceError, corner_values,
                                      definition_from_values, max_sequence_length, sample_values,
                                      tuned_name, tuning_base, validate_search_space)
from run_forecast_pipeline import build_parser, refit_tickers


@pytest.fixture
def space(settings):
    return copy.deepcopy(settings.forecast.tuning_search_space)


@pytest.fixture
def base(settings):
    return tuning_base(settings)


def test_template_search_space_is_valid(space, base):
    validate_search_space(space, base)
    assert set(space) == set(SEARCH_KEYS)
    assert max_sequence_length(space) == 90


def test_base_is_defaults_with_global_target(settings, base):
    assert base["target_column"] == settings.data.quote_id
    assert {k: v for k, v in base.items() if k != "target_column"} == settings.forecast.defaults


@pytest.mark.parametrize("change, message", [
    (lambda s: s.pop("units"), "units: fehlt"),
    (lambda s: s.update(extra={"type": "choice", "values": [1]}), "extra: unbekannter Schlüssel"),
    (lambda s: s.update(units={"type": "range", "min": 1, "max": 2}), "units: type"),
    (lambda s: s.update(units={"type": "int", "min": 64, "max": 32}), "min größer als max"),
    (lambda s: s.update(units={"type": "int", "min": 32.5, "max": 64}), "min muss vom Typ int"),
    (lambda s: s.update(learning_rate={"type": "float", "min": 0.0, "max": 0.1, "sampling": "log"}),
     "braucht min > 0"),
    (lambda s: s.update(batch_size={"type": "choice", "values": []}), "nicht leere Liste"),
    (lambda s: s.update(units={"type": "int", "min": 1, "max": 4, "foo": 1}), "unbekannte Angaben foo"),
    (lambda s: s.update(units={"type": "int", "min": 1, "max": 4, "step": 0}), "step muss größer 0"),
])
def test_invalid_structure_is_rejected(space, base, change, message):
    change(space)
    with pytest.raises(SearchSpaceError) as exc:
        validate_search_space(space, base)
    assert any(message in e for e in exc.value.errors)


@pytest.mark.parametrize("key, spec, message", [
    ("dense_activation", {"type": "choice", "values": ["linear", "magic"]}, "dense_activation"),
    ("optimizer", {"type": "choice", "values": ["adam", "foo"]}, "optimizer"),
    ("units", {"type": "int", "min": 0, "max": 32}, "neurons"),
    ("dropout_rate", {"type": "float", "min": 0.0, "max": 1.0}, "drop_rates"),
    ("seq_length", {"type": "int", "min": 0, "max": 10}, "sequence_length"),
])
def test_invalid_values_are_rejected_by_config_rules(space, base, key, spec, message):
    space[key] = spec
    with pytest.raises(SearchSpaceError) as exc:
        validate_search_space(space, base)
    assert any(message in e for e in exc.value.errors)


def test_definition_from_values_builds_valid_config(base):
    values = {"seq_length": 30, "batch_size": 64, "num_layers": 2, "units_1": 128, "units_2": 32,
              "dropout_rate_1": 0.1, "dropout_rate_2": 0.0, "recurrent_dropout_rate_1": 0.2,
              "recurrent_dropout_rate_2": 0.1, "dense_activation": "relu", "optimizer": "nadam",
              "learning_rate": 0.002, "units_3": 999}  # inaktiver Wert einer früheren Schicht
    d = make_definition("tuned_X", definition_from_values(base, values), origin="tuned")
    assert d.origin == "tuned"
    assert d["sequence_length"] == 30 and d["batch_size"] == 64 and d["n_layers"] == 2
    assert d["neurons"] == [128, 32]
    assert d["drop_rates"] == [0.1, 0.0] and d["drop_rates_recurrent"] == [0.2, 0.1]
    assert (d["dense_activation"], d["optimizer"], d["learning_rate"]) == ("relu", "nadam", 0.002)
    # Grundlage unverändert übernommen (N1)
    for key in ("features", "scaler", "data_start", "train_ratio", "patience", "epochs", "seed"):
        assert d[key] == make_definition("x", base)[key]


def test_sample_values_registers_one_entry_per_layer(space):
    keras_tuner = pytest.importorskip("keras_tuner")
    hp = keras_tuner.HyperParameters()
    space["num_layers"] = {"type": "choice", "values": [3]}
    values = sample_values(hp, space)
    assert values["num_layers"] == 3
    for key in ("units", "dropout_rate", "recurrent_dropout_rate"):
        assert [f"{key}_{i}" in values for i in (1, 2, 3)] == [True] * 3
        assert f"{key}_4" not in values
    assert corner_values(space["units"])[0] <= values["units_1"] <= corner_values(space["units"])[1]


def test_tuned_name_is_unique_per_ticker():
    assert tuned_name("MSFT").startswith("tuned_MSFT_")


def test_refit_tickers_union_with_tuned_assets():
    assert refit_tickers(None, ["MSFT"]) is None  # ohne --ticker: alle Assets
    assert refit_tickers(["NFLX"], ["MSFT"]) == ["NFLX", "MSFT"]
    assert refit_tickers(["MSFT"], ["MSFT"]) == ["MSFT"]


def test_parser_accepts_tune():
    args = build_parser().parse_args(["--tune", "MSFT", "NFLX", "--ticker", "AAPL"])
    assert args.tune == ["MSFT", "NFLX"] and args.ticker == ["AAPL"]
    assert build_parser().parse_args([]).tune is None


def test_parser_accepts_tune_all_exclusive_with_tune(capsys):
    args = build_parser().parse_args(["--tune-all"])
    assert args.tune_all is True and args.tune is None
    assert build_parser().parse_args([]).tune_all is False
    with pytest.raises(SystemExit):
        build_parser().parse_args(["--tune-all", "--tune", "MSFT"])


def test_run_forecast_pipeline_rejects_tune_and_tune_all(settings):
    from run_forecast_pipeline import run_forecast_pipeline
    with pytest.raises(ValueError):
        run_forecast_pipeline(settings, tune=["MSFT"], tune_all=True)
