"""U-Tests der Konfigurationsprüfung (F-X.05, F-X.06, Q20g): eine Prüfregel je Test."""

import dataclasses
import json
import shutil
from datetime import date

import pytest

from config.settings import (
    CONFIG_DIR,
    CONSTANT_FILE,
    FX_FILE,
    SettingsError,
    build_settings,
    load_settings,
    validate_constants,
    validate_parameters,
)


def errors_for(params):
    return validate_parameters(params)


def assert_single_error(params, *fragments):
    errors = errors_for(params)
    assert len(errors) == 1, errors
    for fragment in fragments:
        assert fragment in errors[0], errors[0]


# --- Vorlage ---------------------------------------------------------------

def test_template_passes_validation(template_params, constants):
    assert validate_parameters(template_params) == []
    assert validate_constants(constants) == []


def test_template_builds_settings(settings):
    assert settings.universe.ticker == ("NFLX", "MSFT")
    assert settings.data.base_start == date(2020, 1, 1)
    assert settings.data.quote_id == "adj_close"
    assert settings.indicators.ma_short == 40
    assert settings.forecast.prediction_days == 90
    assert settings.forecast.configs[0]["name"] == "default"
    assert "dashboard" in settings.constants


def test_settings_are_immutable(settings):
    with pytest.raises(dataclasses.FrozenInstanceError):
        settings.universe.ticker = ("X",)
    assert isinstance(settings.universe.ticker, tuple)


def test_grid_values_match_main_ranges(settings):
    # main: range(20, 61, 4) und range(180, 281, 10) (DataAnalysis.py:133-134)
    assert settings.ma_strategy.sma1_grid.values() == tuple(range(20, 61, 4))
    assert settings.ma_strategy.sma2_grid.values() == tuple(range(180, 281, 10))


# --- Pflichtschlüssel, unbekannte Schlüssel, Typen ---------------------------

def test_missing_required_key(template_params):
    del template_params["indicators"]["rsi_window"]
    assert_single_error(template_params, "indicators.rsi_window", "Pflichtschlüssel fehlt")


def test_missing_section(template_params):
    del template_params["dashboard"]
    assert_single_error(template_params, "dashboard", "Pflichtschlüssel fehlt")


@pytest.mark.parametrize("old_key", ["env", "base_end", "get_data", "sma_short", "refit_epochs"])
def test_removed_legacy_keys_are_unknown(template_params, old_key):
    template_params[old_key] = 1
    assert_single_error(template_params, old_key, "unbekannter Schlüssel")


def test_unknown_nested_key(template_params):
    template_params["data"]["base_end"] = "2026-01-01"
    assert_single_error(template_params, "data.base_end", "unbekannter Schlüssel")


def test_wrong_type(template_params):
    template_params["indicators"]["ma_long"] = "120"
    assert_single_error(template_params, "indicators.ma_long", "erwartet int")


def test_bool_is_not_int(template_params):
    template_params["indicators"]["ma_short"] = True
    assert_single_error(template_params, "indicators.ma_short", "erwartet int")


def test_int_is_accepted_as_float(template_params):
    template_params["portfolio"]["risk_free_rate"] = 0
    assert errors_for(template_params) == []


def test_wrong_list_item_type(template_params):
    template_params["universe"]["ticker"] = ["MSFT", 5]
    assert_single_error(template_params, "universe.ticker[1]", "erwartet str")


def test_invalid_date(template_params):
    template_params["data"]["base_start"] = "01.01.2020"
    assert_single_error(template_params, "data.base_start", "kein gültiges Datum")


def test_wrong_type_in_model_defaults(template_params):
    template_params["forecast"]["defaults"]["neurons"] = [100, "75"]
    assert_single_error(template_params, "forecast.defaults.neurons[1]")


def test_tuning_search_space_must_be_object(template_params):
    template_params["forecast"]["tuning_search_space"] = []
    assert_single_error(template_params, "forecast.tuning_search_space", "erwartet object")


def test_multiple_errors_reported_together(template_params, constants):
    del template_params["universe"]["benchmark_tick"]
    template_params["env"] = "dev"
    template_params["indicators"]["atr_window"] = 1.5
    template_params["dashboard"]["display_name_field"] = "name"
    errors = errors_for(template_params)
    assert len(errors) == 4, errors
    with pytest.raises(SettingsError) as exc:
        build_settings(template_params, constants)
    assert len(exc.value.errors) == 4
    assert "4 Fehler" in str(exc.value)


# --- Regeln über mehrere Werte ------------------------------------------------

def test_config_data_start_before_base_start(template_params):
    template_params["forecast"]["configs"] = [{"name": "early", "data_start": "2019-12-31"}]
    assert_single_error(template_params, "forecast.configs[0]", "data_start 2019-12-31")


def test_default_data_start_before_base_start(template_params):
    template_params["forecast"]["defaults"]["data_start"] = "2019-01-01"
    errors = errors_for(template_params)
    # Standardwert und die Konfiguration, die ihn erbt
    assert len(errors) == 2, errors
    assert all("2019-01-01" in e for e in errors)


def test_config_data_start_override_may_fix_default(template_params):
    template_params["forecast"]["configs"] = [{"name": "late", "data_start": "2022-01-01"}]
    assert errors_for(template_params) == []


def test_prediction_days_only_global(template_params):
    template_params["forecast"]["configs"] = [{"name": "x", "prediction_days": 30}]
    assert_single_error(template_params, "configs[0].prediction_days", "nur global")


def test_config_names_unique(template_params):
    template_params["forecast"]["configs"] = [{"name": "a"}, {"name": "a", "epochs": 10}]
    assert_single_error(template_params, "'a'", "nicht eindeutig")


def test_config_requires_name(template_params):
    template_params["forecast"]["configs"] = [{"epochs": 10}]
    assert_single_error(template_params, "configs[0].name", "Pflichtschlüssel fehlt")


def test_config_unknown_override(template_params):
    template_params["forecast"]["configs"] = [{"name": "a", "epoch": 10}]
    assert_single_error(template_params, "configs[0].epoch", "unbekannter Schlüssel")


def test_config_override_type(template_params):
    template_params["forecast"]["configs"] = [{"name": "a", "epochs": "10"}]
    assert_single_error(template_params, "configs[0].epochs", "erwartet int")


def test_forecast_ticker_subset_of_ticker(template_params):
    template_params["universe"]["forecast_ticker"] = ["AAPL"]
    assert_single_error(template_params, "'AAPL'", "nicht in universe.ticker")


def test_forecast_ticker_benchmark_not_allowed(template_params):
    template_params["universe"]["forecast_ticker"] = ["IWDA.L"]
    assert_single_error(template_params, "Benchmark", "nicht zulässig")


def test_grid_start_after_stop(template_params):
    template_params["ma_strategy"]["sma1_grid"] = {"start": 60, "stop": 20, "step": 4}
    assert_single_error(template_params, "sma1_grid", "kleiner oder gleich stop")


def test_grid_step_positive(template_params):
    template_params["ma_strategy"]["sma2_grid"]["step"] = 0
    assert_single_error(template_params, "sma2_grid.step", "größer als 0")


def test_grid_short_below_long(template_params):
    template_params["ma_strategy"]["sma1_grid"] = {"start": 20, "stop": 200, "step": 20}
    assert_single_error(template_params, "größtes kurzes Fenster (200)", "(180)")


def test_display_name_field_allowed_values(template_params):
    template_params["dashboard"]["display_name_field"] = "name"
    assert_single_error(template_params, "display_name_field", "nicht zulässig")


def test_quote_id_allowed_values(template_params):
    template_params["data"]["quote_id"] = "ADJUSTED_CLOSE"
    assert_single_error(template_params, "data.quote_id", "nicht zulässig")


# --- constant.json -----------------------------------------------------------

@pytest.mark.parametrize("section", ["datamodel", "columns"])
def test_removed_constant_sections_are_unknown(constants, section):
    constants[section] = {}
    errors = validate_constants(constants)
    assert len(errors) == 1 and section in errors[0] and "unbekannter Schlüssel" in errors[0]


def test_missing_constant_section(constants):
    del constants["port_keys"]
    errors = validate_constants(constants)
    assert len(errors) == 1 and "port_keys" in errors[0]


# --- Laden aus Dateien ----------------------------------------------------------

@pytest.fixture
def config_dir(tmp_path):
    shutil.copy(CONFIG_DIR / CONSTANT_FILE, tmp_path / CONSTANT_FILE)
    shutil.copy(CONFIG_DIR / FX_FILE, tmp_path / FX_FILE)
    return tmp_path


def test_load_settings_missing_parameter_file(config_dir):
    with pytest.raises(SettingsError) as exc:
        load_settings(config_dir)
    assert "parameter.example.json" in str(exc.value)
    assert not (config_dir / "parameter.json").exists()  # kein automatisches Kopieren


def test_load_settings_invalid_json(config_dir):
    (config_dir / "parameter.json").write_text("{ kein json", encoding="utf-8")
    with pytest.raises(SettingsError) as exc:
        load_settings(config_dir)
    assert "kein gültiges JSON" in str(exc.value)


def test_load_settings_valid(config_dir, template_params):
    (config_dir / "parameter.json").write_text(json.dumps(template_params), encoding="utf-8")
    assert load_settings(config_dir).dashboard.display_name_field == "short_name"


def test_load_settings_missing_fx_file(config_dir, template_params):
    (config_dir / "parameter.json").write_text(json.dumps(template_params), encoding="utf-8")
    (config_dir / FX_FILE).unlink()
    with pytest.raises(SettingsError) as exc:
        load_settings(config_dir)
    assert "exchange_rates.json fehlt" in str(exc.value)


def test_load_settings_reads_fx_config(config_dir, template_params):
    (config_dir / "parameter.json").write_text(json.dumps(template_params), encoding="utf-8")
    (config_dir / FX_FILE).write_text(
        json.dumps({"base_currency": "EUR", "currency_ticker": {"CHF": "CHF_TEST=X"}}), encoding="utf-8")
    assert load_settings(config_dir).fx.currency_ticker == {"CHF": "CHF_TEST=X"}
