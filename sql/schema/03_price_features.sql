-- Verarbeitete Kurse in EUR samt Indikatoren je Asset und Handelstag (Q3a, Q3b, Q4);
-- abgeleitete Tabelle, je Asset ersetzt (Q8). sma_opt_* füllt die MA-Strategie (AP 09).
CREATE TABLE IF NOT EXISTS price_features (
    asset_id INTEGER NOT NULL,
    date DATE NOT NULL,
    open REAL,
    high REAL,
    low REAL,
    close REAL,
    adj_close REAL,
    volume INTEGER,
    sma_short REAL,
    sma_long REAL,
    ema_short REAL,
    ema_long REAL,
    rsi REAL,
    macd REAL,
    atr REAL,
    obv INTEGER,
    sma_opt_short REAL,
    sma_opt_long REAL,
    PRIMARY KEY (asset_id, date),
    FOREIGN KEY (asset_id) REFERENCES assets(asset_id)
);
