-- Stock-Infos je Asset und Lauftag im Langformat (Q11); Historientabelle, wird nie gelöscht (Q8).
CREATE TABLE IF NOT EXISTS stock_infos (
    asset_id INTEGER NOT NULL,
    as_of_date DATE NOT NULL,
    measure TEXT NOT NULL,
    value REAL NOT NULL,
    PRIMARY KEY (asset_id, as_of_date, measure),
    FOREIGN KEY (asset_id) REFERENCES assets(asset_id)
);
