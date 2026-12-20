"""Hilfsfunktionen für Tests ohne Training: Zeilen in `model_configs`, `model_versions` und
`forecasts` direkt anlegen (AP 11b)."""

from sqlalchemy import text

TS = "2026-01-01 00:00:00"


def insert_config(conn, asset_id, name="default", origin="parameter", is_active=True,
                  target_column="adj_close", fingerprint=None) -> int:
    return int(conn.execute(text(
        "INSERT INTO model_configs (asset_id, name, origin, fingerprint, definition, model_type, "
        "target_column, features, sequence_length, scaler, data_start, seed, is_active, created_at) "
        "VALUES (:a, :n, :o, :fp, '{}', 'OneStepLSTM', :t, '[\"rsi\"]', 5, 'StandardScaler', "
        "'2024-01-01', 42, :act, :ts) RETURNING config_id"),
        {"a": asset_id, "n": name, "o": origin, "fp": fingerprint or f"fp_{name}", "t": target_column,
         "act": is_active, "ts": TS}).scalar_one())


def insert_version(conn, config_id, is_full_fit=False, is_active=False, artifact_dir=None,
                   evaluated_version_id=None, rmse=1.0, artifacts_removed=False) -> int:
    return int(conn.execute(text(
        "INSERT INTO model_versions (config_id, evaluated_version_id, is_full_fit, data_start, "
        "data_end, prediction_days, trained_at, rmse, artifact_dir, artifacts_removed, is_active) "
        "VALUES (:c, :e, :f, '2024-01-01', '2024-06-28', 10, :ts, :r, :d, :rem, :act) "
        "RETURNING version_id"),
        {"c": config_id, "e": evaluated_version_id, "f": is_full_fit, "ts": TS, "r": rmse,
         "d": artifact_dir, "rem": artifacts_removed, "act": is_active}).scalar_one())


def insert_forecast(conn, version_id, asset_id, kind, as_of_date, target_date, step, value):
    conn.execute(text(
        "INSERT INTO forecasts (version_id, asset_id, kind, as_of_date, target_date, horizon_step, "
        "predicted_value, created_at) VALUES (:v, :a, :k, :o, :t, :h, :p, :ts)"),
        {"v": version_id, "a": asset_id, "k": kind, "o": as_of_date, "t": target_date, "h": step,
         "p": value, "ts": TS})
