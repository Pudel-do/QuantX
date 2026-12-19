-- Wechselkurse je Währung und Tag (Q3, Q3c, Q18h); Rohtabelle, Upsert (Q8).
-- rate_to_base = Einheiten Basiswährung (EUR) je 1 Einheit Fremdwährung.
CREATE TABLE IF NOT EXISTS fx_rates (
    currency TEXT NOT NULL,
    date DATE NOT NULL,
    rate_to_base REAL NOT NULL,
    PRIMARY KEY (currency, date)
);
