"""LSTM-Prognosemodell ohne DB (F-07.02, F-07.04–F-07.06, F-07.08; Q1, Q5, Q19b–d, Q19f, Q19g; AP 10).

`OneStepLSTM` wie `main` (rekursive 1-Schritt-Prognose aller Spalten, multivariate Dense-Ausgabe),
mit den Korrekturen aus Q19:
- ein Scaler je Spalte; Fit nur auf Train (Bewertung) bzw. auf allen Daten (Full-Fit) (A-16),
- Zielwert aus der benannten Zielspalte, Rücktransformation mit deren Scaler (A-11),
- alle konfigurierten Hyperparameter wirken: `recurrent_dropout`, `dense_activation`,
  `optimizer`, `learning_rate` (A-17),
- Seed der Konfiguration vor jedem Fit (Q19g); Full-Fit mit fester Epochenzahl (Q19d),
- `target_date` ohne Vorgabe = Werktage ab dem Folgetag (A-18; Holdout: Handelstage vom Aufrufer).

Optimierungen (Regel 8): Sequenzen über `sliding_window_view`, rekursive Prognose über
`model(x, training=False)` statt `model.predict` je Schritt.
"""

from dataclasses import dataclass
from pathlib import Path

import joblib
import keras
import numpy as np
import pandas as pd
from keras import layers
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from core.base_model import BaseModel
from core.metrics import forecast_errors

MODEL_FILE = "model.keras"
SCALER_FILE = "scalers.joblib"
SCALER_CLASSES = {"StandardScaler": StandardScaler, "MinMaxScaler": MinMaxScaler}
FIT_MODES = ("evaluation", "full")


@dataclass(frozen=True)
class FitResult:
    mode: str
    best_epoch: int
    epochs_run: int
    history: dict


def create_sequences(data: np.ndarray, sequence_length: int) -> tuple[np.ndarray, np.ndarray]:
    """Eingabesequenzen `x[i] = data[i : i+s]` und Ziel `y[i] = data[i+s]` (F-07.04), ohne Schleife."""
    data = np.asarray(data)
    if len(data) <= sequence_length:
        return (np.empty((0, sequence_length, data.shape[1]), dtype=data.dtype),
                np.empty((0, data.shape[1]), dtype=data.dtype))
    windows = sliding_window_view(data, window_shape=sequence_length, axis=0)  # (n-s+1, k, s)
    x = np.ascontiguousarray(windows[:-1].transpose(0, 2, 1))
    y = np.ascontiguousarray(data[sequence_length:])
    return x, y


class OneStepLSTM(BaseModel):

    def __init__(self, config, prediction_days: int):
        super().__init__(config, prediction_days)
        self.model: keras.Model | None = None
        self.scalers: dict[str, object] = {}
        self.columns = config.columns
        self.target_index = self.columns.index(config.target_column)

    # --- Skalierung (F-07.02) -------------------------------------------------------------

    def fit_scalers(self, frame: pd.DataFrame) -> None:
        """Ein Scaler je Spalte, ausschließlich auf `frame` gefittet (A-16)."""
        scaler_class = SCALER_CLASSES[self.config["scaler"]]
        self.scalers = {col: scaler_class().fit(frame[[col]].to_numpy(dtype=float))
                        for col in self.columns}

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        return np.hstack([self.scalers[col].transform(frame[[col]].to_numpy(dtype=float))
                          for col in self.columns])

    def inverse_target(self, values: np.ndarray) -> np.ndarray:
        scaler = self.scalers[self.config.target_column]
        return scaler.inverse_transform(np.asarray(values, dtype=float).reshape(-1, 1)).ravel()

    # --- Netz (F-07.05) -------------------------------------------------------------------

    def build_model(self) -> keras.Model:
        """Netz nach der Konfiguration (Q19c): je Schicht LSTM mit `recurrent_dropout` und eine
        Dropout-Schicht, Dense über alle Spalten mit `dense_activation`."""
        c = self.config
        model = keras.Sequential()
        model.add(layers.Input(shape=(c["sequence_length"], len(self.columns))))
        for i in range(c["n_layers"]):
            model.add(layers.LSTM(units=c["neurons"][i],
                                  recurrent_dropout=c["drop_rates_recurrent"][i],
                                  return_sequences=i < c["n_layers"] - 1))
            model.add(layers.Dropout(c["drop_rates"][i]))
        model.add(layers.Dense(units=len(self.columns), activation=c["dense_activation"]))
        optimizer = keras.optimizers.get(
            {"class_name": c["optimizer"], "config": {"learning_rate": c["learning_rate"]}})
        model.compile(optimizer=optimizer, loss="mean_squared_error",
                      metrics=["root_mean_squared_error", "mean_absolute_error"])
        return model

    def initial_model(self) -> keras.Model:
        """Seed der Konfiguration setzen (Q19g), dann Netz bauen: gleicher Seed → gleiche Startgewichte."""
        keras.utils.set_random_seed(self.config["seed"])
        return self.build_model()

    # --- Training (F-07.06) ---------------------------------------------------------------

    def fit(self, data: pd.DataFrame, mode: str = "evaluation", epochs: int | None = None,
            log_dir=None) -> FitResult:
        """Neutraining von Grund auf (Q19d).

        - `evaluation`: Scaler auf Train, Training auf Train mit EarlyStopping auf Val
          (`patience`, beste Gewichte), höchstens `epochs` der Konfiguration; Holdout bleibt unberührt.
        - `full`: Scaler und Training auf allen Daten, genau `epochs` Epochen ohne Validierung
          (Full-Fit mit `best_epoch` der bewerteten Version, Q5f/Q19d).
        `data` sind die Modelldaten (`base_model.model_frame`). TensorBoard nur mit `log_dir`.
        """
        if mode not in FIT_MODES:
            raise ValueError(f"Unbekannter Modus {mode!r}, erlaubt: {', '.join(FIT_MODES)}")
        c = self.config
        s = c["sequence_length"]
        callbacks = [keras.callbacks.TensorBoard(str(log_dir))] if log_dir else []

        if mode == "evaluation":
            parts = self.split(data)
            self.fit_scalers(parts.train)
            x_train, y_train = create_sequences(self.transform(parts.train), s)
            x_val, y_val = create_sequences(self.transform(parts.val), s)
            validation = (x_val, y_val)
            n_epochs = c["epochs"]
            callbacks.append(keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=c["patience"], restore_best_weights=True))
        else:
            if epochs is None or int(epochs) < 1:
                raise ValueError("Full-Fit braucht eine Epochenzahl ≥ 1 (best_epoch der Bewertung)")
            self.check_history(len(data))
            self.fit_scalers(data)
            x_train, y_train = create_sequences(self.transform(data), s)
            validation = None
            n_epochs = int(epochs)

        self.model = self.initial_model()
        history = self.model.fit(x_train, y_train, epochs=n_epochs, batch_size=c["batch_size"],
                                 validation_data=validation, callbacks=callbacks,
                                 shuffle=True, verbose=0).history
        epochs_run = len(history["loss"])
        if mode == "evaluation":
            best_epoch = int(np.argmin(history["val_loss"])) + 1
        else:
            best_epoch = epochs_run
        return FitResult(mode=mode, best_epoch=best_epoch, epochs_run=epochs_run, history=history)

    # --- Prognose (F-07.08) ---------------------------------------------------------------

    def recursive_forecast(self, last_sequence: np.ndarray, horizon: int) -> np.ndarray:
        """Rekursive 1-Schritt-Prognose im skalierten Raum; liefert alle Spalten je Schritt (h, k)."""
        seq = np.asarray(last_sequence, dtype="float32").reshape(1, self.config["sequence_length"], -1)
        steps = []
        for _ in range(int(horizon)):
            step = np.asarray(self.model(seq, training=False))  # (1, k)
            steps.append(step[0])
            seq = np.concatenate([seq[:, 1:, :], step.reshape(1, 1, -1)], axis=1)
        return np.array(steps)

    def predict(self, context: pd.DataFrame, horizon: int, target_dates=None) -> pd.DataFrame:
        """Prognose der Zielspalte über `horizon` Schritte ab dem Ende von `context` (Q1, A-11).

        `context`: Modelldaten mit mindestens `sequence_length` Zeilen (Index = Datum); genutzt
        werden die letzten `sequence_length`. `target_dates`: Zieltage je Schritt; ohne Vorgabe
        Werktage ab dem Folgetag des letzten Kontexttags wie `main` (A-18).
        Rückgabe: `horizon_step` (1…h), `target_date`, `value` (Originalskala der Zielspalte).
        """
        if self.model is None:
            raise RuntimeError("Modell ist nicht trainiert")
        s = self.config["sequence_length"]
        if len(context) < s:
            raise ValueError(f"Kontext mit {len(context)} Zeilen, mindestens {s} nötig")
        scaled = self.transform(context[self.columns].iloc[-s:])
        forecast = self.recursive_forecast(scaled, horizon)
        values = self.inverse_target(forecast[:, self.target_index])
        if target_dates is None:
            start = pd.Timestamp(context.index[-1]) + pd.Timedelta(days=1)
            target_dates = pd.bdate_range(start=start, periods=int(horizon))
        target_dates = pd.DatetimeIndex(target_dates)
        if len(target_dates) != int(horizon):
            raise ValueError(f"{len(target_dates)} Zieltage für {horizon} Schritte")
        return pd.DataFrame({"horizon_step": np.arange(1, int(horizon) + 1),
                             "target_date": target_dates, "value": values})

    # --- Holdout-Bewertung (F-08.01, F-08.02; AP 11a) --------------------------------------

    def evaluate_holdout(self, data: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
        """Holdout-Prognose nach Q19a (A-15): Kontext = erste `sequence_length` Tage des Holdouts,
        bewertet werden die letzten `prediction_days` Tage (für alle Konfigurationen gleich).

        Voraussetzung: `fit(data, mode='evaluation')` (Scaler aus dem Trainingsteil, A-16).
        Rückgabe: Prognose (`horizon_step`, `target_date` = Handelstag, `value`) und Kennzahlen
        aus `metrics.forecast_errors` (`rmse`, `mae`, `mape`, `n_obs`, ungerundet).
        """
        holdout = self.split(data).holdout
        s = self.config["sequence_length"]
        context, actual = holdout.iloc[:s], holdout.iloc[s:]
        forecast = self.predict(context, len(actual), target_dates=actual.index)
        errors = forecast_errors(actual[self.config.target_column].to_numpy(), forecast["value"].to_numpy())
        return forecast, errors

    # --- Artefakte (F-09.03; AP 11a) --------------------------------------------------------

    def save(self, directory) -> None:
        """Speichert Netz (`model.keras`) und Scaler (`scalers.joblib`) im Verzeichnis (Q5)."""
        if self.model is None:
            raise RuntimeError("Modell ist nicht trainiert")
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.model.save(directory / MODEL_FILE)
        joblib.dump({"columns": self.columns, "scalers": self.scalers}, directory / SCALER_FILE)

    @classmethod
    def load(cls, config, prediction_days: int, directory) -> "OneStepLSTM":
        """Lädt ein gespeichertes Modell; die Spaltenfolge muss zur Konfiguration passen."""
        directory = Path(directory)
        model = cls(config, prediction_days)
        stored = joblib.load(directory / SCALER_FILE)
        if stored["columns"] != model.columns:
            raise ValueError(f"Spalten der Artefakte {stored['columns']} passen nicht zu {model.columns}")
        model.scalers = stored["scalers"]
        model.model = keras.models.load_model(directory / MODEL_FILE)
        return model
