-- Neueste future-Prognose je Asset mit Ist-Kurs am as_of_date (Q19i, Q20c); Verbraucher:
-- zukünftige Portfoliorendite. Kursspalte nach quote_id wählt der Adapter (adj_close | close).
CREATE VIEW IF NOT EXISTS v_latest_future_forecast AS
WITH runs AS (
    SELECT asset_id, version_id, as_of_date,
           ROW_NUMBER() OVER (PARTITION BY asset_id ORDER BY as_of_date DESC, version_id DESC) AS rn
    FROM (SELECT DISTINCT asset_id, version_id, as_of_date FROM forecasts WHERE kind = 'future')
)
SELECT f.asset_id, f.version_id, f.as_of_date, f.horizon_step, f.target_date, f.predicted_value,
       p.adj_close AS as_of_adj_close, p.close AS as_of_close
FROM forecasts f
JOIN runs r ON r.asset_id = f.asset_id AND r.version_id = f.version_id
           AND r.as_of_date = f.as_of_date AND r.rn = 1
LEFT JOIN price_features p ON p.asset_id = f.asset_id AND p.date = f.as_of_date
WHERE f.kind = 'future';
