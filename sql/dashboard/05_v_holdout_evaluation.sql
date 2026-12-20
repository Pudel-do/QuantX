-- Holdout-Prognose gegen Ist-Kurs je Bewertungsversion und Handelstag (F-08.04, Q5c-Nachtrag;
-- AP 11b, Darstellung AP 15). Ist = Zielspalte der Konfiguration aus price_features; holdout-
-- target_date ist ein tatsächlicher Handelstag (Q19f). Ersetzt die Evaluationsgrafik aus main.
-- Hinweis: Ist-Kurse sind der aktuelle Datenstand (adj_close kann rückwirkend angepasst sein).
CREATE VIEW IF NOT EXISTS v_holdout_evaluation AS
SELECT c.asset_id, f.version_id, v.config_id, f.as_of_date, f.horizon_step, f.target_date,
       f.predicted_value,
       CASE c.target_column WHEN 'adj_close' THEN p.adj_close WHEN 'close' THEN p.close END
           AS actual_value
FROM forecasts f
JOIN model_versions v ON v.version_id = f.version_id
JOIN model_configs c ON c.config_id = v.config_id
LEFT JOIN price_features p ON p.asset_id = f.asset_id AND p.date = f.target_date
WHERE f.kind = 'holdout';
