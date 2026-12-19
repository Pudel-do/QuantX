"""Schritt „Forecast/Refit“ (F-07.09, F-07.10, F-08.01, F-08.02, F-09.02–F-09.07, F-09.09; Q5, Q5a,
Q5e, Q5f, Q7, Q7c, Q19a, Q19d, Q19i, Q20k; AP 11a).

Je Asset mit `forecast_flag = true` (optional eingeschränkt über `tickers`) immer vollständig:
0. Standardkonfigurationen abgleichen (`ModelConfigRepository.sync`).
1. Bedarfsprüfung je aktiver Konfiguration (`needs_training`); bei Bedarf Bewertungsversion:
   Neutraining (Q19d), Holdout-Prognose und -Kennzahlen (Q19a), Artefakte (M3).
2. Auswahl per SQL: minimaler Holdout-RMSE unter den neuesten Bewertungsversionen mit aktuellem
   Datenstand, aktuellem Horizont und gemeinsamem Bewertungsfenster (M1, M5).
3. Full-Fit der gewählten Version mit `best_epoch` Epochen auf allen Daten; vorhandener Full-Fit
   wird wiederverwendet (M2). Er wird die einzige aktive Version des Assets.
4. `future`-Prognose über `prediction_days` ab `data_end`; existiert sie, wird nichts geschrieben (Q20k).
Vorab: aktive Versionen von Assets ohne `forecast_flag` werden deaktiviert (F-09.09, M7).
Fehler je Asset werden protokolliert, der Lauf läuft weiter (Q17e).
"""

import logging
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from core.base_model import has_min_history, min_history_rows, model_frame
from core.model_configs import build_configs
from core.models import OneStepLSTM
from db.engine import get_engine
from db.repositories.assets import AssetRepository
from db.repositories.forecasts import ForecastRepository, forecast_rows
from db.repositories.model_configs import ModelConfigRepository, StoredConfig
from db.repositories.model_versions import ModelVersionRepository, Version
from db.repositories.pipeline_runs import utc_now
from db.repositories.prices import PriceRepository

log = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "models"  # in Tests umgelenkt


# --- reine Hilfsfunktionen -------------------------------------------------------------------

def needs_training(latest: Version | None, current_end: str, prediction_days: int,
                   force_refit: bool) -> str | None:
    """Bedarfsprüfung (F-09.04, Q19e, Q19i); liefert den Grund oder None.

    `latest`: neueste Bewertungsversion der Konfiguration; `current_end`: letzter Tag der
    Modelldaten dieser Konfiguration (M1, ISO-Datum)."""
    if latest is None:
        return "initial training"
    if force_refit:
        return "forced refit"
    if latest.data_end < current_end:
        return f"new data ({latest.data_end} < {current_end})"
    if latest.prediction_days != prediction_days:
        return f"horizon changed ({latest.prediction_days} -> {prediction_days})"
    return None


def choose_candidate(candidates: list[Version], current_ends: dict[int, str]) -> Version | None:
    """Auswahl aus den SQL-Kandidaten (bereits nach `eval_end` ↓, RMSE ↑, `version_id` ↑ sortiert):
    nur Versionen mit aktuellem Datenstand ihrer Konfiguration (M1) und mit dem neuesten
    gemeinsamen `eval_end`; bei abweichendem `eval_start` Warnung."""
    current = [v for v in candidates if current_ends.get(v.config_id) == v.data_end]
    if not current:
        return None
    window_end = max(v.eval_end for v in current)
    same_window = [v for v in current if v.eval_end == window_end]
    starts = {v.eval_start for v in same_window}
    if len(starts) > 1:
        log.warning(f"Candidates evaluated on different windows (eval_start {sorted(starts)}), "
                    f"compared anyway on eval_end {window_end}")
    return same_window[0]


def iso(day) -> str:
    return pd.Timestamp(day).strftime("%Y-%m-%d")


def safe_dir_name(ticker: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", ticker)


def stored_path(path: Path) -> str:
    """Pfad für die DB: relativ zum Projekt, wenn möglich (M3), sonst absolut."""
    path = Path(path).resolve()
    try:
        return path.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def resolve_path(stored: str) -> Path:
    path = Path(stored)
    return path if path.is_absolute() else PROJECT_ROOT / path


def new_artifact_dir(ticker: str, config_id: int) -> Path:
    """`models/<TICKER>/<model_id>/`, `model_id` = UTC-Zeitstempel + `config_id` (M3)."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
    return MODELS_DIR / safe_dir_name(ticker) / f"{stamp}_c{config_id}"


# --- Schritt -----------------------------------------------------------------------------------

class ForecastRefit:

    def __init__(self, settings, force_refit: bool = False):
        self.settings = settings
        self.prediction_days = settings.forecast.prediction_days
        self.force_refit = force_refit
        self.prices = PriceRepository()
        self.configs = ModelConfigRepository()
        self.versions = ModelVersionRepository()
        self.forecasts = ForecastRepository()
        self.definitions = build_configs(settings, settings.data.quote_id,
                                         self.prices.model_data_columns())

    # Schritt 1: Bewertungsversion
    def train_evaluation(self, ticker, asset_id, stored: StoredConfig, frame, reason) -> int:
        artifact_dir = new_artifact_dir(ticker, stored.config_id)
        log.info(f"{ticker} [{stored.config.name}]: training evaluation version ({reason})")
        try:
            model = OneStepLSTM(stored.config, self.prediction_days)
            fit = model.fit(frame, mode="evaluation", log_dir=artifact_dir / "logs" / "training")
            forecast, errors = model.evaluate_holdout(frame)
            parent = self.versions.latest(stored.config_id, full_fit=False)
            as_of = model.split(frame).holdout.index[stored.config["sequence_length"] - 1]
            row = {
                "config_id": stored.config_id,
                "parent_version_id": parent.version_id if parent else None,
                "evaluated_version_id": None, "is_full_fit": False,
                "data_start": iso(frame.index[0]), "data_end": iso(frame.index[-1]),
                "prediction_days": self.prediction_days, "trained_at": utc_now(),
                "best_epoch": fit.best_epoch, "rmse": float(errors["rmse"]),
                "mae": float(errors["mae"]), "mape": float(errors["mape"]),
                "eval_start": iso(forecast["target_date"].iloc[0]),
                "eval_end": iso(forecast["target_date"].iloc[-1]),
                "eval_n_obs": int(errors["n_obs"]),
                "artifact_dir": stored_path(artifact_dir),
                "training_log_path": stored_path(artifact_dir / "logs" / "training"),
            }
            with get_engine().begin() as conn:
                version_id = self.versions.insert(conn, row)
                self.forecasts.insert(conn, forecast_rows(forecast, version_id, asset_id, "holdout", as_of))
                model.save(artifact_dir)
        except BaseException:
            shutil.rmtree(artifact_dir, ignore_errors=True)
            raise
        log.info(f"{ticker} [{stored.config.name}]: version {version_id}, holdout RMSE "
                 f"{row['rmse']:.4f}, best epoch {fit.best_epoch}/{fit.epochs_run}")
        return version_id

    # Schritt 3: Full-Fit
    def train_full_fit(self, ticker, stored: StoredConfig, frame, evaluated: Version):
        artifact_dir = new_artifact_dir(ticker, stored.config_id)
        log.info(f"{ticker} [{stored.config.name}]: full fit of version {evaluated.version_id} "
                 f"with {evaluated.best_epoch} epochs")
        try:
            model = OneStepLSTM(stored.config, self.prediction_days)
            model.fit(frame, mode="full", epochs=evaluated.best_epoch,
                      log_dir=artifact_dir / "logs" / "training")
            parent = self.versions.latest(stored.config_id, full_fit=True)
            row = {
                "config_id": stored.config_id,
                "parent_version_id": parent.version_id if parent else None,
                "evaluated_version_id": evaluated.version_id, "is_full_fit": True,
                "data_start": iso(frame.index[0]), "data_end": iso(frame.index[-1]),
                "prediction_days": evaluated.prediction_days, "trained_at": utc_now(),
                "best_epoch": evaluated.best_epoch, "rmse": evaluated.rmse, "mae": evaluated.mae,
                "mape": evaluated.mape, "eval_start": evaluated.eval_start,
                "eval_end": evaluated.eval_end, "eval_n_obs": evaluated.eval_n_obs,
                "artifact_dir": stored_path(artifact_dir),
                "training_log_path": stored_path(artifact_dir / "logs" / "training"),
            }
            with get_engine().begin() as conn:
                version_id = self.versions.insert(conn, row)
                model.save(artifact_dir)
        except BaseException:
            shutil.rmtree(artifact_dir, ignore_errors=True)
            raise
        return version_id, model

    def process_asset(self, ticker: str, asset_id: int) -> None:
        sync = self.configs.sync(asset_id, self.definitions)
        if sync.created or sync.reactivated or sync.deactivated:
            log.info(f"{ticker}: model configs {sync}")

        frames, current_ends, stored_by_id = {}, {}, {}
        for stored in self.configs.active(asset_id):
            cfg = stored.config
            raw = self.prices.read_model_data(asset_id, cfg.columns, cfg["data_start"])
            frame, dropped = model_frame(raw, cfg)
            if dropped:
                log.info(f"{ticker} [{cfg.name}]: {dropped} rows with missing values dropped")
            if not has_min_history(len(frame), cfg["sequence_length"], cfg["train_ratio"], self.prediction_days):
                needed = min_history_rows(cfg["sequence_length"], cfg["train_ratio"], self.prediction_days)
                log.warning(f"{ticker} [{cfg.name}]: {len(frame)} rows, at least {needed} needed, "
                            "config skipped")
                continue
            frames[stored.config_id], stored_by_id[stored.config_id] = frame, stored
            current_ends[stored.config_id] = iso(frame.index[-1])
            latest = self.versions.latest(stored.config_id, full_fit=False)
            reason = needs_training(latest, current_ends[stored.config_id], self.prediction_days,
                                    self.force_refit)
            if reason is not None:
                self.train_evaluation(ticker, asset_id, stored, frame, reason)

        candidate = choose_candidate(self.versions.candidates(asset_id, self.prediction_days), current_ends)
        if candidate is None:
            log.warning(f"{ticker}: no current evaluated model version, no forecast")
            return
        stored, frame = stored_by_id[candidate.config_id], frames[candidate.config_id]

        full = self.versions.full_fit_of(candidate.version_id)
        model = None
        if full is None:
            full_id, model = self.train_full_fit(ticker, stored, frame, candidate)
            full = self.versions.get(full_id)
        if self.versions.activate(asset_id, full.version_id):
            log.info(f"{ticker}: active version {full.version_id} (config {stored.config.name!r}, "
                     f"evaluated version {candidate.version_id}, RMSE {candidate.rmse:.4f})")

        if self.forecasts.exists(full.version_id, full.data_end, "future"):
            log.info(f"{ticker}: future forecast of version {full.version_id} as of {full.data_end} "
                     "already exists, nothing written")
            return
        if model is None:  # Prognose nach Abbruch nachholen (M2)
            model = OneStepLSTM.load(stored.config, self.prediction_days, resolve_path(full.artifact_dir))
        forecast = model.predict(frame, self.prediction_days)
        with get_engine().begin() as conn:
            written = self.forecasts.insert(
                conn, forecast_rows(forecast, full.version_id, asset_id, "future", full.data_end))
        log.info(f"{ticker}: {written} future forecast rows as of {full.data_end} "
                 f"(version {full.version_id})")


def run(settings, tickers=None, force_refit: bool = False) -> None:
    versions = ModelVersionRepository()
    deactivated = versions.deactivate_without_forecast_flag()
    if deactivated:
        log.info(f"Deactivated {deactivated} active model versions of assets without forecast_flag")

    assets = AssetRepository().get_forecast_ticker_ids()
    if tickers:
        wanted = [t.upper().strip() for t in tickers]
        for t in wanted:
            if t not in assets:
                log.warning(f"Ticker {t} has no forecast_flag or is unknown, skipped")
        assets = {t: a for t, a in assets.items() if t in wanted}
    if not assets:
        log.warning("No assets with forecast_flag selected, nothing to do")
        return

    step = ForecastRefit(settings, force_refit=force_refit)
    if not step.definitions:
        log.error("No valid model configuration, nothing to do")
        return
    for ticker, asset_id in assets.items():
        try:
            step.process_asset(ticker, asset_id)
        except Exception:
            log.exception(f"Forecast/Refit failed for {ticker}, asset skipped")
