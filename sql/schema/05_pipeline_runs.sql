-- Laufprotokoll der Daten- und Forecast-Pipeline (Q9, Q19e); Historientabelle (Q8).
-- run_id: INTEGER PRIMARY KEY vergibt die ID in SQLite; bei Postgres-Wechsel anpassen (Q20j).
-- Zeitstempel in UTC als Text 'YYYY-MM-DD HH:MM:SS'.
CREATE TABLE IF NOT EXISTS pipeline_runs (
    run_id INTEGER PRIMARY KEY,
    pipeline TEXT NOT NULL CHECK (pipeline IN ('data', 'forecast')),
    started_at TIMESTAMP NOT NULL,
    finished_at TIMESTAMP,
    status TEXT NOT NULL CHECK (status IN ('running', 'success', 'failed'))
);
