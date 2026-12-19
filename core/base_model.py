"""Gemeinsame Grundlage der Prognosemodelle ohne DB (F-07.01, F-07.03; Q5e, Q5f, Q19h, Q19i; AP 10).

- `model_frame`: Modelldaten in der Spaltenfolge der Konfiguration (Features, dann Ziel), Zeilen
  mit fehlenden Werten in diesen Spalten verworfen und gezählt (L5, L6).
- `split`: Aufteilung wie `main:core/base_model._data_split`: Holdout = letzte
  `prediction_days + sequence_length` Zeilen, Rest nach `train_ratio` in Train/Val (F-07.03).
- `has_min_history`: Train und Val ergeben je mindestens `sequence_length` Sequenzen (L4, Q19i).
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass

import pandas as pd

from core.model_configs import ConfigDefinition


class InsufficientHistoryError(ValueError):
    """Zu wenige Zeilen für Holdout plus Train/Val (Q19i, L4)."""


@dataclass(frozen=True)
class DataSplit:
    train: pd.DataFrame
    val: pd.DataFrame
    holdout: pd.DataFrame


def model_frame(data: pd.DataFrame, config: ConfigDefinition) -> tuple[pd.DataFrame, int]:
    """Spalten `config.columns` in dieser Reihenfolge; Zeilen mit NaN darin verworfen (L6).
    Liefert die Modelldaten und die Zahl verworfener Zeilen."""
    frame = data[config.columns]
    mask = frame.notna().all(axis=1)
    return frame[mask], int((~mask).sum())


def split_sizes(n_rows: int, sequence_length: int, train_ratio: float, prediction_days: int):
    """Zeilenzahlen (train, val, holdout) wie `main:_data_split`."""
    holdout = prediction_days + sequence_length
    train_val = max(n_rows - holdout, 0)
    train = int(train_val * train_ratio)
    return train, train_val - train, min(holdout, n_rows)


def has_min_history(n_rows: int, sequence_length: int, train_ratio: float, prediction_days: int) -> bool:
    """Mindesthistorie (L4): Holdout vollständig, Train und Val je ≥ 2 · `sequence_length` Zeilen."""
    train, val, holdout = split_sizes(n_rows, sequence_length, train_ratio, prediction_days)
    return (holdout == prediction_days + sequence_length
            and train >= 2 * sequence_length and val >= 2 * sequence_length)


def min_history_rows(sequence_length: int, train_ratio: float, prediction_days: int) -> int:
    """Kleinste Zeilenzahl, die `has_min_history` erfüllt (für Protokoll und Abnahme)."""
    n = prediction_days + 5 * sequence_length
    while not has_min_history(n, sequence_length, train_ratio, prediction_days):
        n += 1
    return n


class BaseModel(ABC):
    """Prognosemodell mit unveränderlicher Konfiguration (Q5) und globalem Horizont (Q19h)."""

    def __init__(self, config: ConfigDefinition, prediction_days: int):
        self.config = config
        self.prediction_days = int(prediction_days)

    def check_history(self, n_rows: int) -> None:
        c = self.config
        if not has_min_history(n_rows, c["sequence_length"], c["train_ratio"], self.prediction_days):
            needed = min_history_rows(c["sequence_length"], c["train_ratio"], self.prediction_days)
            raise InsufficientHistoryError(
                f"config {c.name!r}: {n_rows} rows, at least {needed} needed")

    def split(self, data: pd.DataFrame) -> DataSplit:
        """Train/Val/Holdout wie `main` (F-07.03); prüft vorher die Mindesthistorie."""
        self.check_history(len(data))
        train, val, holdout = split_sizes(len(data), self.config["sequence_length"],
                                          self.config["train_ratio"], self.prediction_days)
        return DataSplit(train=data.iloc[:train], val=data.iloc[train:train + val],
                         holdout=data.iloc[train + val:])

    @abstractmethod
    def fit(self, data: pd.DataFrame, mode: str = "evaluation", epochs: int | None = None, log_dir=None):
        ...

    @abstractmethod
    def predict(self, context: pd.DataFrame, horizon: int, target_dates=None) -> pd.DataFrame:
        ...
