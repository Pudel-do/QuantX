"""Modellkonfigurationen ohne DB (F-09.01; Q5, Q5d, Q19c, Q19g, Q19h; AP 10).

- `build_configs`: Standardwerte (`forecast.defaults`) und benannte Konfigurationen
  (`forecast.configs`) zusammenführen, normalisieren, prüfen und mit Fingerabdruck versehen.
  Eine fehlerhafte Konfiguration wird abgelehnt und protokolliert, die übrigen bleiben
  (Q19c, A-17: keine stillen Ersatzwerte).
- Fingerabdruck (L2): SHA-256 über das normalisierte JSON der vollständigen Definition
  einschließlich Zielspalte; ohne `name` und `prediction_days` (Q19i).
- Typprüfung der Schlüssel erfolgt bereits in `config/settings.py`; hier stehen die
  modellspezifischen Regeln (Listenlängen, Wertebereiche, erlaubte Namen).
"""

import hashlib
import json
import logging
from dataclasses import dataclass, field
from typing import Any, Iterable

log = logging.getLogger(__name__)

MODEL_TYPES = ("OneStepLSTM",)
SCALERS = ("StandardScaler", "MinMaxScaler")
OPTIMIZERS = ("adam", "adamw", "adamax", "nadam", "rmsprop", "sgd", "adagrad")
ACTIVATIONS = ("linear", "relu", "tanh", "sigmoid", "elu", "selu", "softplus", "softsign",
               "swish", "gelu")

INT_KEYS = ("sequence_length", "n_layers", "epochs", "patience", "batch_size", "seed")
FLOAT_KEYS = ("train_ratio", "learning_rate")
STR_KEYS = ("model_type", "data_start", "scaler", "dense_activation", "optimizer")
INT_LIST_KEYS = ("neurons",)
FLOAT_LIST_KEYS = ("drop_rates", "drop_rates_recurrent")
DEFINITION_KEYS = (INT_KEYS + FLOAT_KEYS + STR_KEYS + INT_LIST_KEYS + FLOAT_LIST_KEYS
                   + ("features", "target_column"))


class ConfigError(ValueError):
    """Ungültige Modellkonfiguration (Q19c)."""


@dataclass(frozen=True)
class ConfigDefinition:
    """Unveränderliche Modellkonfiguration (Q5): Name, normalisierte Definition, Fingerabdruck."""
    name: str
    definition: dict[str, Any] = field(hash=False)
    fingerprint: str
    origin: str = "parameter"

    def __getitem__(self, key):
        return self.definition[key]

    @property
    def features(self) -> list[str]:
        return list(self.definition["features"])

    @property
    def target_column(self) -> str:
        return self.definition["target_column"]

    @property
    def columns(self) -> list[str]:
        """Spaltenfolge der Modelldaten: Features (Reihenfolge der Konfiguration), dann Ziel (L5)."""
        return self.features + [self.target_column]


def normalize(definition: dict[str, Any]) -> dict[str, Any]:
    """Vereinheitlicht Typen (z. B. Dropout `0` → `0.0`), damit gleiche Inhalte denselben
    Fingerabdruck ergeben (L2). Unbekannte Schlüssel werden abgelehnt."""
    unknown = sorted(set(definition) - set(DEFINITION_KEYS))
    if unknown:
        raise ConfigError(f"unbekannte Schlüssel: {', '.join(unknown)}")
    missing = sorted(set(DEFINITION_KEYS) - set(definition))
    if missing:
        raise ConfigError(f"fehlende Schlüssel: {', '.join(missing)}")
    try:
        out: dict[str, Any] = {}
        out.update({k: int(definition[k]) for k in INT_KEYS})
        out.update({k: float(definition[k]) for k in FLOAT_KEYS})
        out.update({k: str(definition[k]) for k in STR_KEYS})
        out.update({k: [int(v) for v in definition[k]] for k in INT_LIST_KEYS})
        out.update({k: [float(v) for v in definition[k]] for k in FLOAT_LIST_KEYS})
        out["features"] = [str(f) for f in definition["features"]]
        out["target_column"] = str(definition["target_column"])
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"ungültiger Wert: {exc}") from exc
    return out


def validate(definition: dict[str, Any], allowed_columns: Iterable[str] | None = None) -> list[str]:
    """Modellspezifische Prüfregeln (Q19c); liefert alle Fehler (leer = gültig)."""
    d, errors = definition, []
    if d["model_type"] not in MODEL_TYPES:
        errors.append(f"model_type {d['model_type']!r} nicht unterstützt ({', '.join(MODEL_TYPES)})")
    if d["scaler"] not in SCALERS:
        errors.append(f"scaler {d['scaler']!r} nicht unterstützt ({', '.join(SCALERS)})")
    if d["optimizer"] not in OPTIMIZERS:
        errors.append(f"optimizer {d['optimizer']!r} nicht unterstützt ({', '.join(OPTIMIZERS)})")
    if d["dense_activation"] not in ACTIVATIONS:
        errors.append(f"dense_activation {d['dense_activation']!r} nicht unterstützt")
    if d["n_layers"] < 1:
        errors.append("n_layers muss mindestens 1 sein")
    for key in ("neurons", "drop_rates", "drop_rates_recurrent"):
        if len(d[key]) != d["n_layers"]:
            errors.append(f"{key}: {len(d[key])} Einträge, erwartet n_layers = {d['n_layers']}")
    if any(n < 1 for n in d["neurons"]):
        errors.append("neurons: jeder Wert muss mindestens 1 sein")
    for key in ("drop_rates", "drop_rates_recurrent"):
        if any(not 0.0 <= r < 1.0 for r in d[key]):
            errors.append(f"{key}: Werte müssen in [0, 1) liegen")
    for key in ("sequence_length", "epochs", "batch_size"):
        if d[key] < 1:
            errors.append(f"{key} muss mindestens 1 sein")
    if d["patience"] < 0:
        errors.append("patience darf nicht negativ sein")
    if not 0.0 < d["train_ratio"] < 1.0:
        errors.append("train_ratio muss in (0, 1) liegen")
    if d["learning_rate"] <= 0.0:
        errors.append("learning_rate muss größer 0 sein")
    features = d["features"]
    if not features:
        errors.append("features darf nicht leer sein")
    if len(set(features)) != len(features):
        errors.append("features enthält doppelte Namen")
    if d["target_column"] in features:
        errors.append(f"features: Zielspalte {d['target_column']!r} ist immer enthalten und kein Feature")
    if allowed_columns is not None:
        allowed = set(allowed_columns)
        unknown = [c for c in features + [d["target_column"]] if c not in allowed]
        if unknown:
            errors.append(f"unbekannte Spalten der Modelldaten: {', '.join(unknown)}")
    return errors


def fingerprint(definition: dict[str, Any]) -> str:
    """SHA-256 über das normalisierte JSON (sortierte Schlüssel, kompakt; L2)."""
    payload = json.dumps(definition, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def make_definition(name: str, raw: dict[str, Any], allowed_columns=None,
                    origin: str = "parameter") -> ConfigDefinition:
    """Normalisiert und prüft eine vollständige Definition; `ConfigError` bei Fehlern."""
    definition = normalize(raw)
    errors = validate(definition, allowed_columns)
    if errors:
        raise ConfigError("; ".join(errors))
    return ConfigDefinition(name=name, definition=definition,
                            fingerprint=fingerprint(definition), origin=origin)


def build_configs(settings, target_column: str, allowed_columns=None) -> list[ConfigDefinition]:
    """Standardkonfigurationen aus `parameter.json` (Q19h): je Eintrag in `forecast.configs`
    die Standardwerte, überschrieben durch die Abweichungen des Eintrags, dazu die globale
    Zielspalte (Kurs nach `quote_id`, Q1/Q3b). Ungültige Einträge werden protokolliert und
    ausgelassen."""
    defaults = dict(settings.forecast.defaults)
    result = []
    for entry in settings.forecast.configs:
        name = entry["name"]
        raw = {**defaults, **{k: v for k, v in entry.items() if k != "name"},
               "target_column": target_column}
        try:
            result.append(make_definition(name, raw, allowed_columns))
        except ConfigError as exc:
            log.error(f"Model config {name!r} rejected: {exc}")
    return result


def from_stored(name: str, definition_json: str, origin: str) -> ConfigDefinition:
    """Konfiguration aus `model_configs.definition` (gespeichertes, normalisiertes JSON)."""
    definition = normalize(json.loads(definition_json))
    return ConfigDefinition(name=name, definition=definition,
                            fingerprint=fingerprint(definition), origin=origin)
