-- Optimale MA-Fenster je Asset (Q4, Q4c, Q18d, Q18g); nur aktueller Stand, je Lauf überschrieben.
-- Abgeleitete Tabelle (Entscheidung J4, AP 09). Renditen als exp(Σr) − 1 (J1); sample_* =
-- gemeinsames Bewertungsfenster der Optimierung; train_ratio nur bei use_train (J6).
CREATE TABLE IF NOT EXISTS ma_strategy (
    asset_id INTEGER NOT NULL,
    sma_short_window INTEGER NOT NULL,
    sma_long_window INTEGER NOT NULL,
    market_return REAL,
    strategy_return REAL,
    outperformance REAL,
    use_train BOOLEAN NOT NULL,
    train_ratio REAL,
    sample_start DATE,
    sample_end DATE,
    optimized_at TIMESTAMP NOT NULL,
    PRIMARY KEY (asset_id),
    FOREIGN KEY (asset_id) REFERENCES assets(asset_id)
);
