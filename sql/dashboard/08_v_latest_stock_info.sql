-- Neuester Wert je Asset und Kennzahl aus stock_infos (F-12.14, Q11; AP 15, Entscheidung V6).
-- Ein fehlender Wert hat keine Zeile (A-02); as_of_date je Asset und Kennzahl für die Anzeige.
CREATE VIEW IF NOT EXISTS v_latest_stock_info AS
SELECT s.asset_id, a.ticker, s.measure, s.as_of_date, s.value
FROM (SELECT asset_id, measure, as_of_date, value,
             ROW_NUMBER() OVER (PARTITION BY asset_id, measure ORDER BY as_of_date DESC) AS rn
      FROM stock_infos) s
JOIN assets a ON a.asset_id = s.asset_id
WHERE s.rn = 1;
