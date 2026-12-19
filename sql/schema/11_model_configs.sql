-- Unveränderliche Modellkonfigurationen je Asset (Q5, Q5d, Q19e, Q19g, Q19h); Historientabelle (Q8).
-- config_id: INTEGER PRIMARY KEY vergibt die ID in SQLite; bei Postgres-Wechsel anpassen (Q20j).
-- definition = normalisiertes JSON (E-05, Grundlage des Fingerabdrucks); Metadaten zusätzlich als
-- Spalten. Tuning-Spalten nur bei origin = 'tuned' (AP 11). Zeitstempel UTC 'YYYY-MM-DD HH:MM:SS'.
CREATE TABLE IF NOT EXISTS model_configs (
    config_id INTEGER PRIMARY KEY,
    asset_id INTEGER NOT NULL,
    name TEXT NOT NULL,
    origin TEXT NOT NULL CHECK (origin IN ('parameter', 'tuned')),
    fingerprint TEXT NOT NULL,
    definition TEXT NOT NULL,
    model_type TEXT NOT NULL,
    target_column TEXT NOT NULL,
    features TEXT NOT NULL,
    sequence_length INTEGER NOT NULL,
    scaler TEXT NOT NULL,
    data_start DATE NOT NULL,
    seed INTEGER NOT NULL,
    is_active BOOLEAN NOT NULL,
    created_at TIMESTAMP NOT NULL,
    tuned_at TIMESTAMP,
    tuning_data_end DATE,
    tuning_search_space TEXT,
    tuning_best_val_loss REAL,
    tuning_trials INTEGER,
    UNIQUE (asset_id, name, fingerprint),
    FOREIGN KEY (asset_id) REFERENCES assets(asset_id)
);
