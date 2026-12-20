-- Tägliche Renditen aller Assets mit Ticker und Benchmark-Kennzeichen (F-13.01, Q9, Q17; AP 12).
-- Ohne Asset-Filter: Die Auswahl kommt aus dem Dashboard und wird nach dem Cache angewendet (Q17i).
-- Anzeigenamen löst der Dashboard-Adapter nach display_name_field auf (Q16, Entscheidung O5).
CREATE VIEW IF NOT EXISTS v_returns AS
SELECT r.asset_id, a.ticker, a.benchmark_flag, r.date, r.daily_returns, r.return_vola
FROM return_features r
JOIN assets a ON a.asset_id = r.asset_id;
