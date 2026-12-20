"""Schritt „Tuning“ der Forecast-Pipeline (F-07.07; Q19c, Q19e, Q19g; AP 11b, Entscheidung N1).

Nur auf ausdrücklichen Aufruf (`run_forecast_pipeline.py --tune T…`), nur für Assets mit
`forecast_flag = true`:
- Grundlage sind die Standardwerte `forecast.defaults` (Features, Scaler, `data_start`,
  `train_ratio`, `patience`, `epochs`, `seed`) und die globale Zielspalte.
- Gesucht werden die Schlüssel aus `forecast.tuning_search_space` (Hyperband wie `main`:
  Ziel `val_loss`, `max_epochs` = `defaults.epochs`, `factor` = 3, EarlyStopping mit `patience`).
- Je Versuch: Aufteilung wie das Training (Holdout = letzte `prediction_days + sequence_length`
  Zeilen bleibt unberührt), Scaler nur auf Train (A-16), Netz über `OneStepLSTM.build_model`
  (derselbe Aufbau wie im Training, Q19c/Q19e).
- Ergebnis: nur die beste Kombination als neue Konfiguration `origin = 'tuned'` mit
  Tuning-Metadaten; die vorherige getunte Konfiguration des Assets wird inaktiv. Die
  Versuchsdateien des Tuners liegen in einem temporären Ordner und werden verworfen.
Fehler je Asset werden protokolliert, der Lauf läuft weiter (Q17e).
"""

import json
import logging
import tempfile
import warnings
from datetime import datetime, timezone
from typing import Any

from core.base_model import has_min_history, min_history_rows
from core.model_configs import ConfigError, make_definition
from db.repositories.assets import AssetRepository
from db.repositories.model_configs import ModelConfigRepository
from db.repositories.pipeline_runs import utc_now
from db.repositories.prices import PriceRepository

log = logging.getLogger(__name__)

HYPERBAND_FACTOR = 3  # wie main

# Harmlose Meldung von keras_tuner/Keras 3 beim Fortsetzen eines Versuchs: `build_from_config`
# scheitert am bereits gebauten Netz (gespeicherte Form als Liste, Netz mit Tupel), die Gewichte
# werden danach trotzdem vollständig geladen. Nur diese Meldung wird während der Suche ausgeblendet.
_BUILD_CONFIG_WARNING = r"Model '.*' had a build config, but the model cannot be built automatically"

# Schlüssel des Suchraums (Namen wie main) → Bedeutung in der Konfiguration
SEARCH_KEYS = ("seq_length", "batch_size", "num_layers", "units", "dropout_rate",
               "recurrent_dropout_rate", "dense_activation", "optimizer", "learning_rate")
PER_LAYER_KEYS = ("units", "dropout_rate", "recurrent_dropout_rate")
SPEC_TYPES = ("int", "float", "choice")
SAMPLINGS = ("linear", "log")


class SearchSpaceError(ValueError):
    """Ungültiger Suchraum in `forecast.tuning_search_space`."""

    def __init__(self, errors: list[str]):
        self.errors = errors
        super().__init__("; ".join(errors))


# --- Suchraum (ohne Keras) ------------------------------------------------------------------

def _spec_errors(key: str, spec: Any) -> list[str]:
    if not isinstance(spec, dict):
        return [f"{key}: Objekt erwartet"]
    kind = spec.get("type")
    if kind not in SPEC_TYPES:
        return [f"{key}: type muss einer von {', '.join(SPEC_TYPES)} sein"]
    if kind == "choice":
        allowed = {"type", "values"}
        values = spec.get("values")
        errors = [] if isinstance(values, list) and values else [f"{key}: values muss eine nicht leere Liste sein"]
    else:
        allowed = {"type", "min", "max", "step", "sampling"}
        number = int if kind == "int" else (int, float)
        errors = []
        for bound in ("min", "max"):
            value = spec.get(bound)
            if isinstance(value, bool) or not isinstance(value, number):
                errors.append(f"{key}: {bound} muss vom Typ {kind} sein")
        if not errors and spec["min"] > spec["max"]:
            errors.append(f"{key}: min größer als max")
        step = spec.get("step")
        if step is not None and (isinstance(step, bool) or not isinstance(step, number) or step <= 0):
            errors.append(f"{key}: step muss größer 0 sein")
        sampling = spec.get("sampling", "linear")
        if sampling not in SAMPLINGS:
            errors.append(f"{key}: sampling muss einer von {', '.join(SAMPLINGS)} sein")
        elif sampling == "log" and not errors and spec["min"] <= 0:
            errors.append(f"{key}: sampling 'log' braucht min > 0")
        if sampling == "log" and step is not None:
            errors.append(f"{key}: step und sampling 'log' schließen sich aus")
    unknown = sorted(set(spec) - allowed)
    if unknown:
        errors.append(f"{key}: unbekannte Angaben {', '.join(unknown)}")
    return errors


def corner_values(spec: dict) -> list:
    """Randwerte eines Suchraumeintrags: min und max bzw. alle Auswahlwerte."""
    return list(spec["values"]) if spec["type"] == "choice" else [spec["min"], spec["max"]]


def definition_from_values(base: dict, values: dict) -> dict:
    """Vollständige Definition aus den Standardwerten und einer Kombination des Suchraums
    (Namen wie main: `units_<i>`, `dropout_rate_<i>`, `recurrent_dropout_rate_<i>` je Schicht)."""
    n = int(values["num_layers"])
    return {**base,
            "sequence_length": values["seq_length"], "batch_size": values["batch_size"],
            "n_layers": n,
            "neurons": [values[f"units_{i + 1}"] for i in range(n)],
            "drop_rates": [values[f"dropout_rate_{i + 1}"] for i in range(n)],
            "drop_rates_recurrent": [values[f"recurrent_dropout_rate_{i + 1}"] for i in range(n)],
            "dense_activation": values["dense_activation"], "optimizer": values["optimizer"],
            "learning_rate": values["learning_rate"]}


def _values_with(space: dict, key: str, value) -> dict:
    """Kombination aus den ersten Randwerten, `key` auf `value` gesetzt (für die Prüfung)."""
    flat = {k: corner_values(space[k])[0] for k in SEARCH_KEYS}
    flat[key] = value
    n = int(flat["num_layers"]) if isinstance(flat["num_layers"], (int, float)) else 1
    values = {k: flat[k] for k in SEARCH_KEYS if k not in PER_LAYER_KEYS}
    for k in PER_LAYER_KEYS:
        values.update({f"{k}_{i + 1}": flat[k] for i in range(max(n, 1))})
    return values


def validate_search_space(space: dict, base: dict) -> None:
    """Prüft Aufbau und Werte des Suchraums; `SearchSpaceError` mit allen Fehlern.

    Werte werden über die Prüfregeln der Modellkonfigurationen geprüft: jeder Randwert eines
    Eintrags muss mit den übrigen Randwerten eine gültige Definition ergeben."""
    if not isinstance(space, dict):
        raise SearchSpaceError(["tuning_search_space muss ein Objekt sein"])
    errors = [f"{k}: fehlt" for k in SEARCH_KEYS if k not in space]
    errors += [f"{k}: unbekannter Schlüssel" for k in sorted(set(space) - set(SEARCH_KEYS))]
    for key in SEARCH_KEYS:
        if key in space:
            errors += _spec_errors(key, space[key])
    if errors:
        raise SearchSpaceError(errors)
    for key in SEARCH_KEYS:
        for value in corner_values(space[key]):
            try:
                make_definition("tuning_check", definition_from_values(base, _values_with(space, key, value)))
            except ConfigError as exc:
                errors.append(f"{key} = {value!r}: {exc}")
            except (TypeError, ValueError) as exc:
                errors.append(f"{key} = {value!r}: ungültiger Wert ({exc})")
    if errors:
        raise SearchSpaceError(errors)


def tuning_base(settings) -> dict:
    """Grundlage des Tunings: Standardwerte plus globale Zielspalte (N1)."""
    return {**settings.forecast.defaults, "target_column": settings.data.quote_id}


def max_sequence_length(space: dict) -> int:
    return int(max(corner_values(space["seq_length"])))


# --- Keras-Teil -------------------------------------------------------------------------------

def _register(hp, name: str, spec: dict):
    if spec["type"] == "choice":
        return hp.Choice(name, list(spec["values"]))
    method = hp.Int if spec["type"] == "int" else hp.Float
    return method(name, min_value=spec["min"], max_value=spec["max"], step=spec.get("step"),
                  sampling=spec.get("sampling", "linear"))


def sample_values(hp, space: dict) -> dict:
    """Registriert die Hyperparameter (je Schicht wie main) und liefert die Werte des Versuchs."""
    values = {key: _register(hp, key, space[key]) for key in SEARCH_KEYS if key not in PER_LAYER_KEYS}
    for i in range(int(values["num_layers"])):
        for key in PER_LAYER_KEYS:
            values[f"{key}_{i + 1}"] = _register(hp, f"{key}_{i + 1}", space[key])
    return values


def make_hypermodel(base: dict, space: dict, frame, prediction_days: int, allowed_columns):
    """Hypermodel: `build` über `OneStepLSTM.build_model`, `fit` mit Aufteilung und Skalierung
    je Versuch (Sequenzlänge und Batchgröße sind Teil des Suchraums)."""
    import keras_tuner as kt

    from core.models import OneStepLSTM, create_sequences

    def trial_model(hp) -> OneStepLSTM:
        definition = make_definition("tuning_trial", definition_from_values(base, sample_values(hp, space)),
                                     allowed_columns, origin="tuned")
        return OneStepLSTM(definition, prediction_days)

    class LSTMHyperModel(kt.HyperModel):
        def build(self, hp):
            model = trial_model(hp).build_model()
            # Optimizer-Variablen sofort anlegen: Hyperband setzt Versuche aus einem Checkpoint
            # fort; ohne gebaute Variablen verwirft Keras den gespeicherten Optimizer-Zustand
            # („Skipping variable loading for optimizer …“) und der Versuch läuft kalt weiter.
            model.optimizer.build(model.trainable_variables)
            return model

        def fit(self, hp, model, *args, **kwargs):
            lstm = trial_model(hp)
            s = lstm.config["sequence_length"]
            parts = lstm.split(frame)  # Holdout bleibt unberührt
            lstm.fit_scalers(parts.train)
            x_train, y_train = create_sequences(lstm.transform(parts.train), s)
            x_val, y_val = create_sequences(lstm.transform(parts.val), s)
            kwargs.pop("validation_data", None)
            return model.fit(x_train, y_train, batch_size=lstm.config["batch_size"],
                             validation_data=(x_val, y_val), shuffle=True, **kwargs)

    return LSTMHyperModel()


def search(base: dict, space: dict, frame, prediction_days: int, allowed_columns) -> tuple[dict, float, int]:
    """Hyperband-Suche (wie main); liefert die besten Werte, deren `val_loss` und die Zahl
    abgeschlossener Versuche. Seed der Grundlage vor der Suche (Q19g)."""
    import keras
    import keras_tuner as kt

    seed = int(base["seed"])
    keras.utils.set_random_seed(seed)
    hypermodel = make_hypermodel(base, space, frame, prediction_days, allowed_columns)
    with tempfile.TemporaryDirectory(prefix="quantx_tuning_", ignore_cleanup_errors=True) as tmp:
        tuner = kt.Hyperband(hypermodel, objective="val_loss", max_epochs=int(base["epochs"]),
                             factor=HYPERBAND_FACTOR, seed=seed, directory=tmp,
                             project_name="tuning", overwrite=True)
        early_stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=int(base["patience"]),
                                                   restore_best_weights=True)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=_BUILD_CONFIG_WARNING, category=UserWarning)
            tuner.search(epochs=int(base["epochs"]), callbacks=[early_stop], verbose=0)
        best = tuner.oracle.get_best_trials(num_trials=1)
        if not best or best[0].score is None:
            raise RuntimeError("Tuning ohne abgeschlossenen Versuch")
        completed = sum(1 for t in tuner.oracle.trials.values() if t.status == "COMPLETED")
        return dict(best[0].hyperparameters.values), float(best[0].score), completed


def tuned_name(ticker: str) -> str:
    return f"tuned_{ticker}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}"


# --- Schritt ----------------------------------------------------------------------------------

def tune_asset(settings, ticker: str, asset_id: int, prices=None, configs=None) -> int | None:
    """Tuning für ein Asset; liefert die neue `config_id` oder None (zu kurze Historie)."""
    prices = prices or PriceRepository()
    configs = configs or ModelConfigRepository()
    space = settings.forecast.tuning_search_space
    base = tuning_base(settings)
    prediction_days = settings.forecast.prediction_days
    allowed = prices.model_data_columns()
    columns = list(base["features"]) + [base["target_column"]]
    raw = prices.read_model_data(asset_id, columns, base["data_start"])
    frame = raw[columns].dropna()
    if len(frame) < len(raw):
        log.info(f"{ticker} [tuning]: {len(raw) - len(frame)} rows with missing values dropped")

    longest = max_sequence_length(space)
    if not has_min_history(len(frame), longest, base["train_ratio"], prediction_days):
        needed = min_history_rows(longest, base["train_ratio"], prediction_days)
        log.warning(f"{ticker} [tuning]: {len(frame)} rows, at least {needed} needed for "
                    f"seq_length {longest}, tuning skipped")
        return None

    log.info(f"{ticker} [tuning]: Hyperband search started ({len(frame)} rows, max_epochs "
             f"{base['epochs']}, factor {HYPERBAND_FACTOR})")
    values, val_loss, trials = search(base, space, frame, prediction_days, allowed)
    definition = make_definition(tuned_name(ticker), definition_from_values(base, values), allowed,
                                 origin="tuned")
    config_id = configs.insert_tuned(asset_id, definition, {
        "tuned_at": utc_now(),
        "tuning_data_end": frame.index[-1].strftime("%Y-%m-%d"),
        "tuning_search_space": json.dumps(space, sort_keys=True, separators=(",", ":")),
        "tuning_best_val_loss": val_loss,
        "tuning_trials": trials,
    })
    log.info(f"{ticker} [tuning]: config {definition.name!r} (config {config_id}) created, best "
             f"val_loss {val_loss:.6f} after {trials} trials")
    return config_id


def run(settings, tickers=None) -> list[str]:
    """Tuning für die genannten Assets mit `forecast_flag` (`tickers=None`: alle Assets mit
    `forecast_flag`, Option `--tune-all`); liefert die erfolgreich getunten Ticker."""
    validate_search_space(settings.forecast.tuning_search_space, tuning_base(settings))
    assets = AssetRepository().get_forecast_ticker_ids()
    if tickers is None:
        tickers = list(assets)
        if not tickers:
            log.warning("No assets with forecast_flag, nothing to tune")
    tuned = []
    for ticker in dict.fromkeys(t.upper().strip() for t in tickers):
        if ticker not in assets:
            log.warning(f"Ticker {ticker} has no forecast_flag or is unknown, tuning skipped")
            continue
        try:
            if tune_asset(settings, ticker, assets[ticker]) is not None:
                tuned.append(ticker)
        except Exception:
            log.exception(f"Tuning failed for {ticker}, asset skipped")
    return tuned
