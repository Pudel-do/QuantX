-- Fundamentaldaten roh je Asset im Langformat, in Berichtswährung (Q10a–c); Rohtabelle, Upsert (Q8).
CREATE TABLE IF NOT EXISTS fundamentals_raw (
    asset_id INTEGER NOT NULL,
    report_date DATE NOT NULL,
    period TEXT NOT NULL CHECK (period IN ('FY', 'Q1', 'Q2', 'Q3', 'Q4')),
    measure TEXT NOT NULL,
    value REAL NOT NULL,
    reported_currency TEXT,
    PRIMARY KEY (asset_id, report_date, period, measure),
    FOREIGN KEY (asset_id) REFERENCES assets(asset_id)
);
