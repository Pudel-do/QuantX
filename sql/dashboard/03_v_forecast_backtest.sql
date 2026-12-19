-- Out-of-Sample-Backtest (F-08.05, Q7c, Q19f, A-18): future-Prognosen, Schritt h ↔ h-ter
-- tatsächlicher Handelstag des Assets nach as_of_date (ROW_NUMBER); nur Schritte mit Ist-Kurs.
CREATE VIEW IF NOT EXISTS v_forecast_backtest AS
WITH runs AS (
    SELECT DISTINCT version_id, asset_id, as_of_date FROM forecasts WHERE kind = 'future'
), trading_days AS (
    SELECT r.version_id, r.as_of_date, p.date AS actual_date, p.adj_close, p.close,
           ROW_NUMBER() OVER (PARTITION BY r.version_id, r.as_of_date ORDER BY p.date) AS step
    FROM runs r
    JOIN price_features p ON p.asset_id = r.asset_id AND p.date > r.as_of_date
)
SELECT f.asset_id, f.version_id, f.as_of_date, f.horizon_step, f.target_date, f.predicted_value,
       t.actual_date, t.adj_close AS actual_adj_close, t.close AS actual_close
FROM forecasts f
JOIN trading_days t ON t.version_id = f.version_id AND t.as_of_date = f.as_of_date
                   AND t.step = f.horizon_step
WHERE f.kind = 'future';
