"""Eingefrorene Kopie aus `main` @ d9fe228, `core/models.py` (`OneStepLSTM._create_sequences`,
`OneStepLSTM._predict`; MIGRATION_PLAN Kap. 6.3; Referenz für AP 10, Regel 8).

Inhalt unverändert bis auf Docstrings; die Attribute `self.model`, `self.seq_length` und
`self.n_features` sind Parameter. `_predict` liefert wie im Original nur Spalte 0 (A-11), hier
zusätzlich die vollständigen Schritte zum Vergleich der Rekursion.
"""

import numpy as np


def _create_sequences(data, seq_length):
    exog, endog = [], []
    for i in range(seq_length, len(data)):
        exog.append(data[i-seq_length:i, :])
        endog.append(data[i, :])
    return np.array(exog), np.array(endog)


def _predict(model, base_data, forecast_horizon, seq_length, n_features):
    last_seq = base_data[-seq_length:]
    last_seq = last_seq.reshape(1, seq_length, n_features)
    prediction_list = []
    full_steps = []
    for _ in range(forecast_horizon):
        prediction = model.predict(last_seq, verbose=0)
        prediction_list.append(prediction[0, 0])
        full_steps.append(prediction[0])
        prediction = prediction.reshape(1, 1, n_features)
        cur_seq = last_seq[:, 1:, :]
        new_seq = np.append(cur_seq, prediction, axis=1)
        last_seq = new_seq
    return prediction_list, np.array(full_steps)
