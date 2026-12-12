-- Stammdaten der Assets (Q5g, Q16a, Q17b); Kategorie Stammdaten (Upsert, Q8).
-- asset_id: INTEGER PRIMARY KEY vergibt die ID in SQLite; bei Postgres-Wechsel anpassen (Q20j).
CREATE TABLE IF NOT EXISTS assets (
    asset_id INTEGER PRIMARY KEY,
    ticker TEXT NOT NULL UNIQUE,
    long_name TEXT,
    short_name TEXT,
    currency TEXT,
    quote_type TEXT,
    benchmark_flag BOOLEAN NOT NULL DEFAULT false,
    forecast_flag BOOLEAN NOT NULL DEFAULT false
);
