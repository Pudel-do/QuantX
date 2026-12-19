"""Zentrales Laden und Prüfen der Konfiguration (F-X.05, F-X.06, Q20g).

`parameter.json` (lokal, gitignored), `constant.json` und `exchange_rates.json`
(beide versioniert) werden einmal geladen, mit der Standardbibliothek geprüft und als unveränderliches
`Settings`-Objekt an die Einstiegspunkte übergeben. Alle gefundenen Fehler
werden gesammelt und gemeinsam gemeldet (`SettingsError`), bevor ein
Einstiegspunkt etwas schreibt.

Prüfungen gegen die Datenbank (z. B. Feature-Spalten) gehören nicht hierher,
sondern zum jeweiligen Pipeline-Schritt. Modellspezifische Regeln
(z. B. Länge von `neurons` = `n_layers`) prüft das Modul der
Modellkonfigurationen (AP 10), den Aufbau von `tuning_search_space` das
Tuning (AP 11).
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = PROJECT_ROOT / "config"
PARAMETER_FILE = "parameter.json"
TEMPLATE_FILE = "parameter.example.json"
CONSTANT_FILE = "constant.json"
FX_FILE = "exchange_rates.json"

QUOTE_IDS = ("adj_close", "close")
DISPLAY_NAME_FIELDS = ("short_name", "long_name")


class SettingsError(Exception):
    """Konfiguration fehlt oder ist ungültig; `errors` enthält alle Befunde."""

    def __init__(self, errors: list[str]):
        self.errors = list(errors)
        lines = "\n".join(f"  - {e}" for e in self.errors)
        super().__init__(f"Ungültige Konfiguration ({len(self.errors)} Fehler):\n{lines}")


# ---------------------------------------------------------------------------
# Settings-Objekt
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class UniverseSettings:
    ticker: tuple[str, ...]
    benchmark_tick: str
    forecast_ticker: tuple[str, ...]


@dataclass(frozen=True)
class DataSettings:
    base_start: date
    quote_id: str
    stock_infos: tuple[str, ...]


@dataclass(frozen=True)
class IndicatorSettings:
    ma_short: int
    ma_long: int
    rsi_window: int
    macd_fast: int
    macd_slow: int
    atr_window: int
    vol_window: int


@dataclass(frozen=True)
class GridSettings:
    """Fenster-Raster der MA-Optimierung; `stop` ist inklusive (wie `main`: range(20, 61, 4))."""
    start: int
    stop: int
    step: int

    def values(self) -> tuple[int, ...]:
        return tuple(range(self.start, self.stop + 1, self.step))


@dataclass(frozen=True)
class MaStrategySettings:
    use_ma_training: bool
    ma_train_ratio: float
    sma1_grid: GridSettings
    sma2_grid: GridSettings


@dataclass(frozen=True)
class PortfolioSettings:
    investment: float
    risk_free_rate: float


@dataclass(frozen=True)
class DashboardSettings:
    display_name_field: str


@dataclass(frozen=True)
class ForecastSettings:
    prediction_days: int
    model_files_keep: int
    defaults: dict[str, Any]
    configs: tuple[dict[str, Any], ...]
    tuning_search_space: dict[str, Any]


@dataclass(frozen=True)
class FxSettings:
    """Basiswährung und Ausnahmen zur FX-Ticker-Regel `<Währung><Basis>=X` (Q18h, AP 06)."""
    base_currency: str
    currency_ticker: dict[str, str]


@dataclass(frozen=True)
class Settings:
    universe: UniverseSettings
    data: DataSettings
    indicators: IndicatorSettings
    ma_strategy: MaStrategySettings
    portfolio: PortfolioSettings
    dashboard: DashboardSettings
    forecast: ForecastSettings
    constants: dict[str, Any]
    fx: FxSettings


# ---------------------------------------------------------------------------
# Typprüfung
# ---------------------------------------------------------------------------
# Typangaben: "int", "float" (int oder float), "bool", "str", "date"
# (ISO-String), "object" (beliebiges JSON-Objekt), ("list", <Typ>) oder ein
# dict = verschachtelter Abschnitt mit genau diesen Schlüsseln.

_GRID = {"start": "int", "stop": "int", "step": "int"}

MODEL_DEFAULTS_SPEC: dict[str, Any] = {
    "model_type": "str",
    "data_start": "date",
    "features": ("list", "str"),
    "sequence_length": "int",
    "train_ratio": "float",
    "scaler": "str",
    "n_layers": "int",
    "neurons": ("list", "int"),
    "drop_rates": ("list", "float"),
    "drop_rates_recurrent": ("list", "float"),
    "dense_activation": "str",
    "optimizer": "str",
    "learning_rate": "float",
    "epochs": "int",
    "patience": "int",
    "batch_size": "int",
    "seed": "int",
}

PARAMETER_SPEC: dict[str, Any] = {
    "universe": {
        "ticker": ("list", "str"),
        "benchmark_tick": "str",
        "forecast_ticker": ("list", "str"),
    },
    "data": {
        "base_start": "date",
        "quote_id": "str",
        "stock_infos": ("list", "str"),
    },
    "indicators": {
        "ma_short": "int",
        "ma_long": "int",
        "rsi_window": "int",
        "macd_fast": "int",
        "macd_slow": "int",
        "atr_window": "int",
        "vol_window": "int",
    },
    "ma_strategy": {
        "use_ma_training": "bool",
        "ma_train_ratio": "float",
        "sma1_grid": _GRID,
        "sma2_grid": _GRID,
    },
    "portfolio": {
        "investment": "float",
        "risk_free_rate": "float",
    },
    "dashboard": {
        "display_name_field": "str",
    },
    "forecast": {
        "prediction_days": "int",
        "model_files_keep": "int",
        "defaults": MODEL_DEFAULTS_SPEC,
        "configs": ("list", "object"),
        "tuning_search_space": "object",
    },
}

CONSTANT_SPEC: dict[str, Any] = {
    "dashboard": "object",
    # FMP-Endpunkte in Abrufreihenfolge (bei doppelter Kennzahl gewinnt die erste
    # Quelle, wie `main`) und die gespeicherten Kennzahlen (Q10c, AP 05)
    "fundamentals": {
        "income": "str",
        "balance_sheet": "str",
        "cashflow": "str",
        "measures": ("list", "str"),
    },
    "port_keys": "object",
}

# `exchange_rates.json`: Basiswährung und Ausnahmen Währung → Yahoo-Ticker (Q18h)
FX_SPEC: dict[str, Any] = {
    "base_currency": "str",
    "currency_ticker": "object",
}


def _type_ok(value: Any, kind: str) -> bool:
    if kind == "int":
        return isinstance(value, int) and not isinstance(value, bool)
    if kind == "float":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if kind == "bool":
        return isinstance(value, bool)
    if kind in ("str", "date"):
        return isinstance(value, str)
    if kind == "object":
        return isinstance(value, dict)
    raise ValueError(f"Unbekannte Typangabe: {kind}")


def _check(value: Any, spec: Any, path: str, errors: list[str]) -> None:
    if isinstance(spec, dict):
        if not isinstance(value, dict):
            errors.append(f"{path}: erwartet Objekt, gefunden {type(value).__name__}")
            return
        _check_keys(value, spec, path, errors)
        return
    if isinstance(spec, tuple):
        _, item_kind = spec
        if not isinstance(value, list):
            errors.append(f"{path}: erwartet Liste, gefunden {type(value).__name__}")
            return
        for i, item in enumerate(value):
            _check(item, item_kind, f"{path}[{i}]", errors)
        return
    if not _type_ok(value, spec):
        errors.append(f"{path}: erwartet {spec}, gefunden {type(value).__name__} ({value!r})")
        return
    if spec == "date":
        try:
            date.fromisoformat(value)
        except ValueError:
            errors.append(f"{path}: kein gültiges Datum im Format JJJJ-MM-TT ({value!r})")


def _check_keys(data: dict, spec: dict, path: str, errors: list[str]) -> None:
    prefix = f"{path}." if path else ""
    for key in spec:
        if key not in data:
            errors.append(f"{prefix}{key}: Pflichtschlüssel fehlt")
    for key in data:
        if key not in spec:
            errors.append(f"{prefix}{key}: unbekannter Schlüssel")
    for key, sub_spec in spec.items():
        if key in data:
            _check(data[key], sub_spec, f"{prefix}{key}", errors)


def _is_date(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    try:
        date.fromisoformat(value)
        return True
    except ValueError:
        return False


def _is_int(value: Any) -> bool:
    return _type_ok(value, "int")


# ---------------------------------------------------------------------------
# Regeln über mehrere Werte (Q20g)
# ---------------------------------------------------------------------------

def _check_configs(forecast: dict, base_start: Any, errors: list[str]) -> None:
    configs = forecast.get("configs")
    defaults = forecast.get("defaults")
    if not isinstance(configs, list) or not isinstance(defaults, dict):
        return

    names: list[str] = []
    for i, cfg in enumerate(configs):
        path = f"forecast.configs[{i}]"
        if not isinstance(cfg, dict):
            continue  # Typfehler bereits gemeldet
        if "name" not in cfg:
            errors.append(f"{path}.name: Pflichtschlüssel fehlt")
        elif not isinstance(cfg["name"], str) or not cfg["name"].strip():
            errors.append(f"{path}.name: erwartet nicht leeren Text")
        else:
            names.append(cfg["name"])
        for key, value in cfg.items():
            if key == "name":
                continue
            if key == "prediction_days":
                errors.append(f"{path}.prediction_days: nur global unter forecast.prediction_days zulässig")
            elif key not in MODEL_DEFAULTS_SPEC:
                errors.append(f"{path}.{key}: unbekannter Schlüssel")
            else:
                _check(value, MODEL_DEFAULTS_SPEC[key], f"{path}.{key}", errors)

        data_start = cfg.get("data_start", defaults.get("data_start"))
        if _is_date(data_start) and _is_date(base_start) and data_start < base_start:
            errors.append(
                f"{path}: data_start {data_start} liegt vor data.base_start {base_start}"
            )

    duplicates = sorted({n for n in names if names.count(n) > 1})
    for name in duplicates:
        errors.append(f"forecast.configs: Konfigurationsname {name!r} ist nicht eindeutig")


def _check_grid(grid: Any, path: str, errors: list[str]) -> bool:
    if not isinstance(grid, dict) or not all(_is_int(grid.get(k)) for k in _GRID):
        return False
    ok = True
    if grid["step"] <= 0:
        errors.append(f"{path}.step: muss größer als 0 sein")
        ok = False
    if grid["start"] <= 0:
        errors.append(f"{path}.start: muss größer als 0 sein")
        ok = False
    if grid["start"] > grid["stop"]:
        errors.append(f"{path}: start ({grid['start']}) muss kleiner oder gleich stop ({grid['stop']}) sein")
        ok = False
    return ok


def _check_rules(params: dict, errors: list[str]) -> None:
    universe = params.get("universe") if isinstance(params.get("universe"), dict) else {}
    data = params.get("data") if isinstance(params.get("data"), dict) else {}
    ma = params.get("ma_strategy") if isinstance(params.get("ma_strategy"), dict) else {}
    dashboard = params.get("dashboard") if isinstance(params.get("dashboard"), dict) else {}
    forecast = params.get("forecast") if isinstance(params.get("forecast"), dict) else {}

    # Prognose-Ticker ⊆ ticker, Benchmark nicht zulässig
    tickers = universe.get("ticker")
    forecast_tickers = universe.get("forecast_ticker")
    bench = universe.get("benchmark_tick")
    if isinstance(tickers, list) and isinstance(forecast_tickers, list):
        for t in forecast_tickers:
            if t == bench:
                errors.append(f"universe.forecast_ticker: Benchmark {t!r} ist nicht zulässig")
            elif t not in tickers:
                errors.append(f"universe.forecast_ticker: {t!r} ist nicht in universe.ticker enthalten")

    # zulässige Werte
    quote_id = data.get("quote_id")
    if isinstance(quote_id, str) and quote_id not in QUOTE_IDS:
        errors.append(f"data.quote_id: {quote_id!r} nicht zulässig, erlaubt: {', '.join(QUOTE_IDS)}")
    field = dashboard.get("display_name_field")
    if isinstance(field, str) and field not in DISPLAY_NAME_FIELDS:
        errors.append(
            f"dashboard.display_name_field: {field!r} nicht zulässig, erlaubt: {', '.join(DISPLAY_NAME_FIELDS)}"
        )

    # MA-Grids aufsteigend, kurz < lang
    ok1 = _check_grid(ma.get("sma1_grid"), "ma_strategy.sma1_grid", errors)
    ok2 = _check_grid(ma.get("sma2_grid"), "ma_strategy.sma2_grid", errors)
    if ok1 and ok2:
        g1, g2 = ma["sma1_grid"], ma["sma2_grid"]
        max_short = max(range(g1["start"], g1["stop"] + 1, g1["step"]))
        if max_short >= g2["start"]:
            errors.append(
                "ma_strategy: größtes kurzes Fenster "
                f"({max_short}) muss kleiner als das kleinste lange Fenster ({g2['start']}) sein"
            )

    # Modellkonfigurationen
    defaults = forecast.get("defaults")
    if isinstance(defaults, dict):
        ds, bs = defaults.get("data_start"), data.get("base_start")
        if _is_date(ds) and _is_date(bs) and ds < bs:
            errors.append(f"forecast.defaults.data_start {ds} liegt vor data.base_start {bs}")
    _check_configs(forecast, data.get("base_start"), errors)


# ---------------------------------------------------------------------------
# Öffentliche Schnittstelle
# ---------------------------------------------------------------------------

def validate_parameters(params: Any) -> list[str]:
    """Prüft den Inhalt von `parameter.json`; liefert alle Fehler (leer = gültig)."""
    errors: list[str] = []
    if not isinstance(params, dict):
        return [f"parameter.json: erwartet Objekt, gefunden {type(params).__name__}"]
    _check_keys(params, PARAMETER_SPEC, "", errors)
    _check_rules(params, errors)
    return errors


def validate_constants(constants: Any) -> list[str]:
    """Prüft den Inhalt von `constant.json`; liefert alle Fehler (leer = gültig)."""
    errors: list[str] = []
    if not isinstance(constants, dict):
        return [f"constant.json: erwartet Objekt, gefunden {type(constants).__name__}"]
    _check_keys(constants, CONSTANT_SPEC, "constant.json", errors)
    fundamentals = constants.get("fundamentals")
    measures = fundamentals.get("measures") if isinstance(fundamentals, dict) else None
    if isinstance(measures, list):
        if not measures:
            errors.append("constant.json.fundamentals.measures: Liste darf nicht leer sein")
        elif len(set(map(str, measures))) != len(measures):
            errors.append("constant.json.fundamentals.measures: Kennzahlen doppelt")
    return errors


def validate_fx_config(fx_config: Any) -> list[str]:
    """Prüft den Inhalt von `exchange_rates.json`; liefert alle Fehler (leer = gültig)."""
    errors: list[str] = []
    if not isinstance(fx_config, dict):
        return [f"{FX_FILE}: erwartet Objekt, gefunden {type(fx_config).__name__}"]
    _check_keys(fx_config, FX_SPEC, FX_FILE, errors)
    base = fx_config.get("base_currency")
    if isinstance(base, str) and not base.strip():
        errors.append(f"{FX_FILE}.base_currency: darf nicht leer sein")
    mapping = fx_config.get("currency_ticker")
    if isinstance(mapping, dict):
        for currency, ticker in mapping.items():
            if not isinstance(ticker, str) or not ticker.strip():
                errors.append(f"{FX_FILE}.currency_ticker.{currency}: erwartet nicht leeren Ticker ({ticker!r})")
            if currency == base:
                errors.append(f"{FX_FILE}.currency_ticker.{currency}: Basiswährung braucht keinen Ticker")
    return errors


def _read_versioned_fx_config() -> Any:
    with (CONFIG_DIR / FX_FILE).open(encoding="utf-8") as fh:
        return json.load(fh)


def build_settings(params: dict, constants: dict, fx_config: dict | None = None) -> Settings:
    """Erzeugt das Settings-Objekt aus geprüften Rohdaten; prüft vorher selbst.

    `fx_config` = Inhalt von `exchange_rates.json`; ohne Angabe die versionierte
    Datei unter `config/`.
    """
    if fx_config is None:
        fx_config = _read_versioned_fx_config()
    errors = (
        validate_parameters(params) + validate_constants(constants) + validate_fx_config(fx_config)
    )
    if errors:
        raise SettingsError(errors)

    p = copy.deepcopy(params)
    u, d, i, m = p["universe"], p["data"], p["indicators"], p["ma_strategy"]
    f = p["forecast"]
    return Settings(
        universe=UniverseSettings(
            ticker=tuple(u["ticker"]),
            benchmark_tick=u["benchmark_tick"],
            forecast_ticker=tuple(u["forecast_ticker"]),
        ),
        data=DataSettings(
            base_start=date.fromisoformat(d["base_start"]),
            quote_id=d["quote_id"],
            stock_infos=tuple(d["stock_infos"]),
        ),
        indicators=IndicatorSettings(**i),
        ma_strategy=MaStrategySettings(
            use_ma_training=m["use_ma_training"],
            ma_train_ratio=float(m["ma_train_ratio"]),
            sma1_grid=GridSettings(**m["sma1_grid"]),
            sma2_grid=GridSettings(**m["sma2_grid"]),
        ),
        portfolio=PortfolioSettings(
            investment=float(p["portfolio"]["investment"]),
            risk_free_rate=float(p["portfolio"]["risk_free_rate"]),
        ),
        dashboard=DashboardSettings(**p["dashboard"]),
        forecast=ForecastSettings(
            prediction_days=f["prediction_days"],
            model_files_keep=f["model_files_keep"],
            defaults=f["defaults"],
            configs=tuple(f["configs"]),
            tuning_search_space=f["tuning_search_space"],
        ),
        constants=copy.deepcopy(constants),
        fx=FxSettings(
            base_currency=fx_config["base_currency"],
            currency_ticker=dict(fx_config["currency_ticker"]),
        ),
    )


def _read_json(path: Path, errors: list[str]) -> Any:
    try:
        with path.open(encoding="utf-8") as fh:
            return json.load(fh)
    except json.JSONDecodeError as exc:
        errors.append(f"{path.name}: kein gültiges JSON ({exc})")
        return None


def load_settings(config_dir: Path | str | None = None) -> Settings:
    """Lädt und prüft `parameter.json`, `constant.json` und `exchange_rates.json` aus `config/`.

    Fehlt `parameter.json`, wird nicht automatisch kopiert, sondern mit
    Hinweis auf die Vorlage abgebrochen (Q20g a).
    """
    config_dir = Path(config_dir) if config_dir is not None else CONFIG_DIR
    parameter_path = config_dir / PARAMETER_FILE
    constant_path = config_dir / CONSTANT_FILE
    fx_path = config_dir / FX_FILE

    errors: list[str] = []
    if not parameter_path.exists():
        errors.append(
            f"{parameter_path} fehlt. Bitte aus der Vorlage {TEMPLATE_FILE} anlegen "
            "und die eigenen Werte eintragen (kein automatisches Kopieren)."
        )
    if not constant_path.exists():
        errors.append(f"{constant_path} fehlt.")
    if not fx_path.exists():
        errors.append(f"{fx_path} fehlt.")
    if errors:
        raise SettingsError(errors)

    params = _read_json(parameter_path, errors)
    constants = _read_json(constant_path, errors)
    fx_config = _read_json(fx_path, errors)
    if errors:
        raise SettingsError(errors)
    return build_settings(params, constants, fx_config)
