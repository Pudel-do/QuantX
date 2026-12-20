-- Letzter Kurs je Asset (F-13.01, F-11.03, Q18e; AP 12, Verbraucher AP 14): neueste Zeile mit
-- Kurs aus price_features, Spalte close (EUR), mit Kursdatum für die Anzeige. Assets ohne Kurs
-- fehlen in der View (keine Long-Position, Q17e).
CREATE VIEW IF NOT EXISTS v_latest_price AS
SELECT p.asset_id, a.ticker, p.date AS price_date, p.close
FROM (SELECT asset_id, date, close,
             ROW_NUMBER() OVER (PARTITION BY asset_id ORDER BY date DESC) AS rn
      FROM price_features
      WHERE close IS NOT NULL) p
JOIN assets a ON a.asset_id = p.asset_id
WHERE p.rn = 1;
