"""U-Tests AP 10: Modellkonfigurationen (F-09.01; Q19c, Q19g, Q19h, A-17, Entscheidungen L2, L5)."""

import copy
import logging

import pytest

from config.settings import SettingsError, build_settings
from core.model_configs import (
    ConfigError,
    build_configs,
    fingerprint,
    make_definition,
    normalize,
)

TARGET = "adj_close"


def settings_with(template_params, constants, configs=None, **defaults):
    params = copy.deepcopy(template_params)
    params["forecast"]["defaults"].update(defaults)
    if configs is not None:
        params["forecast"]["configs"] = configs
    return build_settings(params, constants)


def full_definition(template_params, **changes):
    raw = {**template_params["forecast"]["defaults"], "target_column": TARGET, **changes}
    return raw


def test_defaults_merged_and_overridden(template_params, constants):
    s = settings_with(template_params, constants,
                      configs=[{"name": "default"}, {"name": "short", "sequence_length": 10, "seed": 7}])
    configs = build_configs(s, TARGET)
    assert [c.name for c in configs] == ["default", "short"]
    defaults = template_params["forecast"]["defaults"]
    assert configs[0]["sequence_length"] == defaults["sequence_length"]
    assert configs[1]["sequence_length"] == 10
    assert configs[1]["seed"] == 7
    assert configs[1]["neurons"] == defaults["neurons"]  # nicht überschrieben → Standardwert
    assert all(c.target_column == TARGET and c.origin == "parameter" for c in configs)


def test_template_defaults_are_valid_and_seed_is_42(settings):
    """L3: Standard-Seed 42 aus der Vorlage."""
    (config,) = build_configs(settings, TARGET)
    assert config["seed"] == 42
    assert config.columns == ["rsi", "atr", "obv", "macd", TARGET]


def test_fingerprint_stable_and_type_normalized(template_params):
    a = make_definition("x", full_definition(template_params))
    b = make_definition("x", full_definition(template_params))
    assert a.fingerprint == b.fingerprint
    # 0 und 0.0 im Dropout ergeben dieselbe Definition (L2)
    c = make_definition("x", full_definition(template_params, drop_rates=[0.2, 0.2, 0.1, 0.0]))
    assert c.fingerprint == a.fingerprint
    assert c.definition["drop_rates"][-1] == 0.0 and isinstance(c.definition["drop_rates"][-1], float)


def test_fingerprint_changes_with_definition_and_target(template_params):
    base = make_definition("x", full_definition(template_params))
    assert make_definition("x", full_definition(template_params, seed=1)).fingerprint != base.fingerprint
    assert make_definition("x", full_definition(template_params, features=["atr", "rsi", "obv", "macd"])
                           ).fingerprint != base.fingerprint  # Reihenfolge maßgeblich
    assert make_definition("x", full_definition(template_params, target_column="close")
                           ).fingerprint != base.fingerprint


def test_fingerprint_independent_of_name(template_params):
    assert (make_definition("a", full_definition(template_params)).fingerprint
            == make_definition("b", full_definition(template_params)).fingerprint)


def test_fingerprint_is_sha256_of_sorted_json(template_params):
    d = normalize(full_definition(template_params))
    assert len(fingerprint(d)) == 64
    assert fingerprint(dict(reversed(list(d.items())))) == fingerprint(d)


@pytest.mark.parametrize("changes, message", [
    ({"neurons": [100, 75]}, "neurons: 2 Einträge"),
    ({"drop_rates": [0.2, 0.2, 0.1]}, "drop_rates: 3 Einträge"),
    ({"drop_rates_recurrent": [0.2, 0.2, 0.1, 1.0]}, "drop_rates_recurrent: Werte müssen in [0, 1)"),
    ({"scaler": "RobustScaler"}, "scaler"),
    ({"optimizer": "lbfgs"}, "optimizer"),
    ({"dense_activation": "magic"}, "dense_activation"),
    ({"model_type": "ArimaModel"}, "model_type"),
    ({"train_ratio": 1.0}, "train_ratio"),
    ({"learning_rate": 0.0}, "learning_rate"),
    ({"features": []}, "features darf nicht leer"),
    ({"features": ["rsi", "rsi"]}, "doppelte"),
    ({"features": ["rsi", TARGET]}, "Zielspalte"),
])
def test_invalid_definition_rejected(template_params, changes, message):
    with pytest.raises(ConfigError, match=message.replace("[", r"\[").replace("(", r"\(").replace(")", r"\)")):
        make_definition("x", full_definition(template_params, **changes))


def test_unknown_feature_column_rejected(template_params):
    allowed = ["rsi", "atr", "obv", "macd", TARGET]
    make_definition("x", full_definition(template_params), allowed_columns=allowed)
    with pytest.raises(ConfigError, match="unbekannte Spalten der Modelldaten: foo"):
        make_definition("x", full_definition(template_params, features=["rsi", "foo"]), allowed_columns=allowed)


def test_invalid_config_is_skipped_and_logged(template_params, constants, caplog):
    s = settings_with(template_params, constants,
                      configs=[{"name": "default"}, {"name": "broken", "neurons": [10]}])
    with caplog.at_level(logging.ERROR):
        configs = build_configs(s, TARGET)
    assert [c.name for c in configs] == ["default"]
    assert "Model config 'broken' rejected" in caplog.text


def test_prediction_days_per_config_rejected(template_params, constants):
    """Q19h: `prediction_days` nur global (Prüfung in `config/settings.py`)."""
    with pytest.raises(SettingsError, match="prediction_days"):
        settings_with(template_params, constants, configs=[{"name": "x", "prediction_days": 30}])
