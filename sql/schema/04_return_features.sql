-- Tägliche Log-Renditen und rollierende Volatilität je Asset und Handelstag in EUR (Q12, Q18a);
-- abgeleitete Tabelle, je Asset ersetzt (Q8).
CREATE TABLE IF NOT EXISTS return_features (
    asset_id INTEGER NOT NULL,
    date DATE NOT NULL,
    daily_returns REAL,
    return_vola REAL,
    PRIMARY KEY (asset_id, date),
    FOREIGN KEY (asset_id) REFERENCES assets(asset_id)
);
