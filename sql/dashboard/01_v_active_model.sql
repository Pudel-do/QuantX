-- Aktive Version je Asset mit Konfiguration und Kennzahlen (Q7b, F-09.06); Verbraucher: Backtesting.
CREATE VIEW IF NOT EXISTS v_active_model AS
SELECT c.asset_id, v.version_id, v.config_id, c.name AS config_name, c.origin,
       v.evaluated_version_id, v.data_start, v.data_end, v.prediction_days, v.best_epoch,
       v.rmse, v.mae, v.mape, v.eval_start, v.eval_end, v.eval_n_obs, v.trained_at, v.activated_at
FROM model_versions v
JOIN model_configs c ON c.config_id = v.config_id
WHERE v.is_active = true;
