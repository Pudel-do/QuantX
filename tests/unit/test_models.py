"""U-/I-Tests AP 10: `OneStepLSTM` und Modelldaten (F-07.01–F-07.06, F-07.08; Q19b–d, Q19f, Q19g,
Q19i; A-11, A-16, A-17, A-18; Entscheidungen L3, L4, L6).

Reproduzierbarkeit (CLAUDE.md §8): Seed 42 (L3), synthetische Daten mit
`numpy.random.default_rng(0)`, kleines Netz (1 LSTM-Schicht, 8 Neuronen), wenige Epochen.
`enable_op_determinism` ist aus (Q19g); Trainingsergebnisse werden deshalb mit Toleranz verglichen.
"""

import numpy as np
import pandas as pd
import pytest

from core.base_model import (
    InsufficientHistoryError,
    has_min_history,
    min_history_rows,
    model_frame,
    split_sizes,
)
from core.metrics import forecast_errors
from core.model_configs import make_definition
from core.models import OneStepLSTM, create_sequences
from tests.regression.legacy import models as legacy

PRED_DAYS = 10
TARGET = "adj_close"


def config(**changes):
    raw = {
        "model_type": "OneStepLSTM", "data_start": "2020-01-01", "features": ["rsi", "atr"],
        "sequence_length": 5, "train_ratio": 0.75, "scaler": "StandardScaler", "n_layers": 1,
        "neurons": [8], "drop_rates": [0.0], "drop_rates_recurrent": [0.0],
        "dense_activation": "linear", "optimizer": "adam", "learning_rate": 0.01, "epochs": 3,
        "patience": 2, "batch_size": 16, "seed": 42, "target_column": TARGET,
    }
    raw.update(changes)
    return make_definition("test", raw)


def data(n=120, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2024-01-01", periods=n)
    price = 100 + np.cumsum(rng.normal(0, 1, n))
    return pd.DataFrame({"rsi": 50 + 10 * np.sin(np.arange(n) / 5) + rng.normal(0, 1, n),
                         "atr": 1 + rng.random(n), TARGET: price}, index=idx)


# --- Modelldaten (F-07.01, L5, L6) -----------------------------------------------------------

def test_model_frame_order_and_dropping():
    df = data(10)
    df["unused"] = np.nan  # nicht gewählte Spalte führt nicht zum Verwerfen (L6)
    df.iloc[2, df.columns.get_loc("rsi")] = np.nan
    df.iloc[5, df.columns.get_loc(TARGET)] = np.nan
    frame, dropped = model_frame(df[[TARGET, "unused", "atr", "rsi"]], config())
    assert list(frame.columns) == ["rsi", "atr", TARGET]
    assert dropped == 2 and len(frame) == 8


# --- Aufteilung und Mindesthistorie (F-07.03, Q19i, L4) --------------------------------------

def test_split_sizes_like_main():
    # main: test_size = pred + seq; train = int(len(rest) * ratio)
    assert split_sizes(120, 5, 0.75, 10) == (78, 27, 15)


def test_min_history():
    # 52 Zeilen: Holdout 15, Train/Val 37 → Train int(27.75) = 27 ≥ 10, Val 10 ≥ 10
    assert split_sizes(52, 5, 0.75, PRED_DAYS) == (27, 10, 15)
    assert split_sizes(51, 5, 0.75, PRED_DAYS) == (27, 9, 15)  # Val < 2 · 5
    assert min_history_rows(5, 0.75, PRED_DAYS) == 52
    assert has_min_history(52, 5, 0.75, PRED_DAYS)
    assert not has_min_history(51, 5, 0.75, PRED_DAYS)
    # Standardwerte (20 / 0,75 / 90): 267 Zeilen = Holdout 110 + Train 117 + Val 40
    assert min_history_rows(20, 0.75, 90) == 267
    assert split_sizes(267, 20, 0.75, 90) == (117, 40, 110)


def test_too_short_history_raises():
    model = OneStepLSTM(config(), PRED_DAYS)
    with pytest.raises(InsufficientHistoryError, match="51 rows, at least 52 needed"):
        model.split(data(51))


def test_split_parts():
    parts = OneStepLSTM(config(), PRED_DAYS).split(data(120))
    assert (len(parts.train), len(parts.val), len(parts.holdout)) == (78, 27, 15)
    assert parts.holdout.index[-1] == data(120).index[-1]


# --- Sequenzen (F-07.04, Regel 8) ------------------------------------------------------------

@pytest.mark.parametrize("n, s", [(30, 5), (6, 5), (21, 20)])
def test_create_sequences_identical_to_main(n, s):
    arr = np.random.default_rng(1).normal(size=(n, 3))
    x, y = create_sequences(arr, s)
    x_old, y_old = legacy._create_sequences(arr, s)
    np.testing.assert_array_equal(x, x_old)
    np.testing.assert_array_equal(y, y_old)


# --- Skalierung (F-07.02, A-16) --------------------------------------------------------------

@pytest.mark.slow
def test_scaler_per_column_fitted_on_train_or_all():
    df = data()
    model = OneStepLSTM(config(epochs=1), PRED_DAYS)
    model.fit(df, mode="evaluation")
    train = model.split(df).train
    assert set(model.scalers) == {"rsi", "atr", TARGET}
    assert len({id(s) for s in model.scalers.values()}) == 3  # ein Objekt je Spalte
    for col in ["rsi", "atr", TARGET]:
        assert model.scalers[col].mean_[0] == pytest.approx(train[col].mean())
        assert model.scalers[col].scale_[0] == pytest.approx(train[col].std(ddof=0))
    model.fit(df, mode="full", epochs=1)
    for col in ["rsi", "atr", TARGET]:
        assert model.scalers[col].mean_[0] == pytest.approx(df[col].mean())


# --- Netz (F-07.05, A-17) und Seed (Q19g) ----------------------------------------------------

def test_layers_match_config():
    c = config(n_layers=2, neurons=[6, 4], drop_rates=[0.2, 0.1], drop_rates_recurrent=[0.3, 0.0],
               dense_activation="tanh", optimizer="rmsprop", learning_rate=0.005)
    net = OneStepLSTM(c, PRED_DAYS).build_model()
    kinds = [type(layer).__name__ for layer in net.layers]
    assert kinds == ["LSTM", "Dropout", "LSTM", "Dropout", "Dense"]
    lstm, drop = net.layers[0::2][:2], net.layers[1::2][:2]
    assert [l.units for l in lstm] == [6, 4]
    assert [l.recurrent_dropout for l in lstm] == [0.3, 0.0]
    assert [l.return_sequences for l in lstm] == [True, False]
    assert [d.rate for d in drop] == [0.2, 0.1]
    dense = net.layers[-1]
    assert dense.units == 3 and dense.activation.__name__ == "tanh"
    assert type(net.optimizer).__name__ == "RMSprop"
    assert float(net.optimizer.learning_rate.numpy()) == pytest.approx(0.005)
    assert net.input_shape == (None, 5, 3)


def test_same_seed_same_initial_weights():
    a = OneStepLSTM(config(), PRED_DAYS).initial_model().get_weights()
    b = OneStepLSTM(config(), PRED_DAYS).initial_model().get_weights()
    c = OneStepLSTM(config(seed=7), PRED_DAYS).initial_model().get_weights()
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    assert not all(np.array_equal(x, y) for x, y in zip(a, c))


# --- Prognose (F-07.08, A-11, A-18) ----------------------------------------------------------

class ConstantNet:
    """Ersetzt das Netz: liefert je Schritt einen festen Vektor im skalierten Raum."""

    def __init__(self, step):
        self.step = np.asarray(step, dtype="float32").reshape(1, -1)

    def __call__(self, seq, training=False):
        return self.step


def fitted_with_constant_net(step):
    model = OneStepLSTM(config(), PRED_DAYS)
    model.fit_scalers(data())
    model.model = ConstantNet(step)
    return model


def test_prediction_value_comes_from_named_target_column():
    """A-11: Zielwert = Zielspalte (Index 2), nicht Spalte 0; Rücktransformation mit deren Scaler."""
    model = fitted_with_constant_net([5.0, -3.0, 1.0])
    df = data()
    result = model.predict(df, horizon=3)
    expected = model.scalers[TARGET].inverse_transform([[1.0]])[0, 0]
    np.testing.assert_allclose(result["value"], expected, rtol=1e-6)
    # Spaltenfolge im Kontext spielt keine Rolle (Zuordnung über Namen)
    shuffled = model.predict(df[[TARGET, "atr", "rsi"]], horizon=3)
    pd.testing.assert_frame_equal(result, shuffled)


def test_target_dates_business_days_and_steps():
    model = fitted_with_constant_net([0.0, 0.0, 0.0])
    ctx = data(30)  # letzter Tag: Freitag 2024-02-09
    assert ctx.index[-1] == pd.Timestamp("2024-02-09")
    result = model.predict(ctx, horizon=4)
    assert result["horizon_step"].tolist() == [1, 2, 3, 4]
    assert list(result["target_date"]) == list(pd.to_datetime(
        ["2024-02-12", "2024-02-13", "2024-02-14", "2024-02-15"]))
    given = pd.to_datetime(["2024-02-12", "2024-02-14", "2024-02-15", "2024-02-16"])
    assert list(model.predict(ctx, 4, target_dates=given)["target_date"]) == list(given)
    with pytest.raises(ValueError, match="Zieltage"):
        model.predict(ctx, 4, target_dates=given[:3])


def test_predict_requires_fitted_model_and_context():
    model = OneStepLSTM(config(), PRED_DAYS)
    with pytest.raises(RuntimeError):
        model.predict(data(), 3)
    fitted = fitted_with_constant_net([0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="Kontext"):
        fitted.predict(data(4), 3)


def test_invalid_fit_mode_and_full_without_epochs():
    model = OneStepLSTM(config(), PRED_DAYS)
    with pytest.raises(ValueError, match="Modus"):
        model.fit(data(), mode="refit")
    with pytest.raises(ValueError, match="Epochenzahl"):
        model.fit(data(), mode="full")


# --- Training (I, slow) ----------------------------------------------------------------------

@pytest.mark.slow
def test_training_reproducible_within_tolerance():
    """Q19g/Q19d: gleiche Konfiguration, Daten, Seed → gleiche Kennzahlen (Toleranz 1e-3 relativ)."""
    df = data(150)

    def holdout_rmse():
        model = OneStepLSTM(config(epochs=4), PRED_DAYS)
        result = model.fit(df, mode="evaluation")
        holdout = model.split(df).holdout
        forecast = model.predict(holdout.iloc[:5], PRED_DAYS, target_dates=holdout.index[5:])
        return result, forecast_errors(holdout[TARGET].iloc[5:], forecast["value"])["rmse"]

    (r1, rmse1), (r2, rmse2) = holdout_rmse(), holdout_rmse()
    assert 1 <= r1.best_epoch <= r1.epochs_run <= 4
    assert r1.best_epoch == r2.best_epoch
    assert rmse1 == pytest.approx(rmse2, rel=1e-3)
    assert np.isfinite(rmse1)


@pytest.mark.slow
def test_full_fit_runs_exactly_given_epochs():
    model = OneStepLSTM(config(epochs=50, patience=0), PRED_DAYS)
    result = model.fit(data(), mode="full", epochs=3)
    assert (result.epochs_run, result.best_epoch, result.mode) == (3, 3, "full")
    assert "val_loss" not in result.history


@pytest.mark.slow
def test_recursive_forecast_equals_main_loop():
    """Regel 8: `model(x, training=False)` statt `model.predict` je Schritt, gleich innerhalb 1e-6."""
    df = data()
    model = OneStepLSTM(config(epochs=2), PRED_DAYS)
    model.fit(df, mode="evaluation")
    scaled = model.transform(df)
    new = model.recursive_forecast(scaled[-5:], 15)
    col0, old = legacy._predict(model.model, scaled, 15, seq_length=5, n_features=3)
    np.testing.assert_allclose(new, old, atol=1e-6)
    np.testing.assert_allclose(new[:, 0], col0, atol=1e-6)


@pytest.mark.slow
def test_save_and_load_give_identical_forecast(tmp_path):
    """M2/M3: gespeicherte Artefakte (model.keras, scalers.joblib) liefern dieselbe Prognose."""
    df = data()
    model = OneStepLSTM(config(), PRED_DAYS)
    model.fit(df, mode="full", epochs=2)
    model.save(tmp_path / "m")
    assert (tmp_path / "m" / "model.keras").is_file() and (tmp_path / "m" / "scalers.joblib").is_file()
    loaded = OneStepLSTM.load(config(), PRED_DAYS, tmp_path / "m")
    pd.testing.assert_frame_equal(loaded.predict(df, PRED_DAYS), model.predict(df, PRED_DAYS), rtol=1e-6)
    other = config(features=["atr", "rsi"])
    with pytest.raises(ValueError, match="Spalten"):
        OneStepLSTM.load(other, PRED_DAYS, tmp_path / "m")


def test_save_requires_trained_model(tmp_path):
    with pytest.raises(RuntimeError):
        OneStepLSTM(config(), PRED_DAYS).save(tmp_path)
