-- Fundamentaldaten je Asset im Langformat in Basiswährung (EUR) (Q10b); abgeleitete Tabelle,
-- je Asset neu berechnet (Q8). value NULL = kein Wechselkurs verfügbar (nie Faktor 1, Q18h/A-10).
CREATE TABLE IF NOT EXISTS fundamentals (
    asset_id INTEGER NOT NULL,
    report_date DATE NOT NULL,
    period TEXT NOT NULL CHECK (period IN ('FY', 'Q1', 'Q2', 'Q3', 'Q4')),
    measure TEXT NOT NULL,
    value REAL,
    PRIMARY KEY (asset_id, report_date, period, measure),
    FOREIGN KEY (asset_id) REFERENCES assets(asset_id)
);
