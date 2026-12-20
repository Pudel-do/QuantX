-- Alle bewerteten Modellversionen je Asset zur Auswahl im Dashboard (F-08.04, Q5c-Nachtrag; AP 11b,
-- Darstellung AP 15): eine Zeile je Bewertungsversion mit Konfiguration, Holdout-Kennzahlen und
-- Kennzeichen, ob sie dem aktiven Modell zugrunde liegt. Full-Fits haben keinen eigenen Holdout.
CREATE VIEW IF NOT EXISTS v_model_evaluations AS
SELECT c.asset_id, a.ticker, v.version_id, v.config_id, c.name AS config_name, c.origin,
       c.is_active AS config_is_active, c.model_type, c.target_column, c.features,
       c.sequence_length, c.definition, v.parent_version_id, v.data_start, v.data_end,
       v.prediction_days, v.trained_at, v.best_epoch, v.rmse, v.mae, v.mape, v.eval_start,
       v.eval_end, v.eval_n_obs,
       EXISTS (SELECT 1 FROM model_versions f
               WHERE f.evaluated_version_id = v.version_id AND f.is_active = true) AS is_selected
FROM model_versions v
JOIN model_configs c ON c.config_id = v.config_id
JOIN assets a ON a.asset_id = c.asset_id
WHERE v.is_full_fit = false;
