-- Prognosen je Version (Q7, Q7a, Q19a, Q19f, Q20k); Historientabelle (Q8).
-- holdout: Bewertungsfenster, as_of_date = letzter Kontexttag, target_date = Handelstag.
-- future: produktive Prognose des aktiven Full-Fit-Modells, as_of_date = data_end,
-- target_date = Werktag (nur Anzeige; maßgeblich ist horizon_step).
-- Je Version und as_of_date genau eine Prognose: Wiederholung → ON CONFLICT DO NOTHING (Q20k).
CREATE TABLE IF NOT EXISTS forecasts (
    version_id INTEGER NOT NULL,
    asset_id INTEGER NOT NULL,
    kind TEXT NOT NULL CHECK (kind IN ('holdout', 'future')),
    as_of_date DATE NOT NULL,
    target_date DATE NOT NULL,
    horizon_step INTEGER NOT NULL,
    predicted_value REAL NOT NULL,
    created_at TIMESTAMP NOT NULL,
    PRIMARY KEY (version_id, as_of_date, target_date),
    FOREIGN KEY (version_id) REFERENCES model_versions(version_id),
    FOREIGN KEY (asset_id) REFERENCES assets(asset_id)
);
