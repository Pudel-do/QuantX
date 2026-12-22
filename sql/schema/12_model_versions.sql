-- Modellversionen: ein Fit je Zeile (Q5, Q5d, Q5f, Q7c, Q19d, Q19i); Historientabelle (Q8).
-- version_id: INTEGER PRIMARY KEY vergibt die ID in SQLite; bei Postgres-Wechsel anpassen (Q20j).
-- Bewertungsversion: is_full_fit = false, Kennzahlen aus dem Holdout. Full-Fit: is_full_fit = true,
-- Kennzahlen übernommen, evaluated_version_id verweist auf die bewertete Version. Höchstens eine
-- aktive Version je Asset (im Code geprüft, M5). Pfade relativ zum Projekt (M3).
CREATE TABLE IF NOT EXISTS model_versions (
    version_id INTEGER PRIMARY KEY,
    config_id INTEGER NOT NULL,
    parent_version_id INTEGER,
    evaluated_version_id INTEGER,
    is_full_fit BOOLEAN NOT NULL,
    data_start DATE NOT NULL,
    data_end DATE NOT NULL,
    prediction_days INTEGER NOT NULL,
    trained_at TIMESTAMP NOT NULL,
    best_epoch INTEGER,
    rmse REAL,
    mae REAL,
    mape REAL,
    eval_start DATE,
    eval_end DATE,
    eval_n_obs INTEGER,
    artifact_dir TEXT,
    training_log_path TEXT,
    evaluation_log_path TEXT,                -- ungenutzt seit AP 16 (Q5c, X1): bleibt für bestehende Datenbanken erhalten, wird nicht befüllt
    artifacts_removed BOOLEAN NOT NULL DEFAULT false,
    is_active BOOLEAN NOT NULL DEFAULT false,
    activated_at TIMESTAMP,
    FOREIGN KEY (config_id) REFERENCES model_configs(config_id),
    FOREIGN KEY (parent_version_id) REFERENCES model_versions(version_id),
    FOREIGN KEY (evaluated_version_id) REFERENCES model_versions(version_id)
);
