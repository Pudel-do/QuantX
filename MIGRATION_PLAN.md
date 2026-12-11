# QuantX – Migrationsplan (MIGRATION_PLAN)

Stand: 2026-12-11 (Gerüst, Kap. 0 festgelegt) · Grundlage: `FUNCTION_MATRIX.md` (Blöcke A–C freigegeben), PROJECT_ANALYSIS §10 (Q1–Q20)

---

## 0. Erstellungsregeln und Vorgehen

### 0.1 Zweck
Der Plan setzt die Funktionsmatrix in Arbeitspakete (AP) um. Die Matrix beschreibt **was** sich ändert, der Plan **wie** und **in welcher Reihenfolge**: Modulschnitt, Zielschema (DDL), Konfigurationsaufbau, Arbeitspakete, Testfälle und Abnahmekriterien.

### 0.2 Regeln
1. **Keine neuen Entscheidungen:** Fachliche Festlegungen stehen nur in PROJECT_ANALYSIS §10 und werden per `Q…` referenziert. Ergibt sich beim Planen eine fachliche Frage, wird sie in Kap. 7 als offener Punkt (`P-..`) geführt und vom Nutzer entschieden.
2. **Vollständige Zuordnung:** Jede F-ID der Matrix gehört zu genau einem AP. Die Spalte „AP“ der Matrix wird nach der Freigabe des Plans einmalig gefüllt.
3. **Abhängigkeiten nur rückwärts:** Ein AP setzt nur frühere APs voraus.
4. **Ersetzte Altteile:** Jedes AP nennt die Altteile aus FUNCTION_MATRIX Kap. 4, die es ersetzt (Checkliste für AP 15).
5. **Testbarkeit:** Jedes AP ist einzeln testbar und hat konkrete Testfälle (U/I/R/M) sowie Abnahmekriterien. Testfälle zu Abweichungen leiten sich aus FUNCTION_MATRIX Kap. 3 ab.
6. **Lauffähigkeit zwischen den APs (festgelegt 2026-12-11):** Nach jedem AP läuft die Datenpipeline und alle Tests sind grün. Das Dashboard darf eingeschränkt sein, bis die Market-Sektion neu aufgebaut ist (AP 13 nach dem Schnitt in Kap. 4; im vorläufigen Schnitt AP 12).
7. **Ablauf je AP:** Branch und `git status` prüfen → umsetzen → testen → MIGRATION_STATUS.md aktualisieren → Commit durch den Nutzer.
8. **Refactoring übernommener Logik (festgelegt 2026-12-11):** Bei jeder aus `main` übernommenen Funktion wird geprüft, ob sie sich effizienter umsetzen lässt. Zulässig ist nur technisches Refactoring ohne fachliche Änderung: Gleichheit mit `main` durch U-/R-Tests nachgewiesen (exakt oder mit dokumentierter Toleranz), keine neue Abhängigkeit, nur innerhalb des AP-Umfangs. Die Kandidaten stehen im Feld „Optimierungen“ des AP-Steckbriefs (0.4) und werden mit dem Plan freigegeben; ein bei der Umsetzung neu gefundener Kandidat wird vor der Umsetzung genannt. Ändert eine Optimierung das Ergebnis über die Toleranz hinaus, ist sie eine fachliche Abweichung und wird als offener Punkt (Kap. 7) geführt. Die Migrationsart in der Matrix bleibt unverändert.
9. **Nur `013_FeatureIntegration`:** `main` nur per `git show`, kein Branchwechsel, kein Lesen von `.env`, Tests nie gegen `db/data.db` (Q20h).
10. **Sprache:** Text auf Deutsch, Bezeichner wie im Code (Englisch).

### 0.3 Vorgehen (festgelegt 2026-12-11)
| Schritt | Inhalt | Kapitel | Review |
|---|---|---|---|
| 1 | Erstellungsregeln | 0 | Runde 1 |
| 2 | Technisches Zielbild: Modulschnitt, Zielschema (DDL), Konfigurationsaufbau | 1–3 | Runde 1 |
| 3 | AP-Schnitt und Reihenfolge | 4 | Runde 1 |
| 4 | AP-Steckbriefe | 5 | Runde 2 |
| 5 | Übergreifende Themen (DB-Neuaufbau, Altcode bis AP 15, Ablauf je AP) | 6 | Runde 2 |
| 6 | Freigabe; danach Spalte „AP“ in der Matrix und AP-Tabelle in MIGRATION_STATUS.md | – | – |

**Granularität (festgelegt 2026-12-11):** feine Aufteilung, etwa 15 mittelgroße APs. Vorläufiger Schnitt zur Orientierung, **ersetzt durch Kap. 4** (16 APs; FX nach den rohen Fundamentaldaten, Q18h):

| AP | Inhalt (F-IDs) |
|---|---|
| 01 | Fundament: Konfigurationsmodul und Vorlage, Einstiegspunkte, Test-Infrastruktur (F-X.05–F-X.08) |
| 02 | Schema, Upsert, `pipeline_runs`, Orchestrierung (F-X.01–F-X.04) *(F-X.01 in Kap. 4 nach AP 01 verschoben)* |
| 03 | Assets und Stammdaten (F-01) |
| 04 | Rohpreise und FX (F-02, F-03) |
| 05 | Vorverarbeitung, Indikatoren, Renditen (F-04, F-05.01–03, F-06.01–02) |
| 06 | Kennzahlenmodul (F-06.03–07, F-08.03) |
| 07 | MA-Strategie (F-05.04–06) |
| 08 | Fundamentaldaten und Stock-Infos (F-14) |
| 09 | ML-Kern (F-07.01–08) |
| 10 | Modellmetadaten, Bewertung, Refit, Auswahl, Forecast-Pipeline (F-07.09–10, F-08, F-09) |
| 11 | Dashboard-Grundgerüst: Views, Cache, Asset-Auswahl, Regler, Styling (F-12.01–03, F-12.15–16, F-13) |
| 12 | Market-Sektion (F-12.04–06) |
| 13 | Portfolio-Modul und -Sektion (F-10, F-11, F-12.07–08) |
| 14 | Technical- und Backtesting-Sektion (F-12.09–14) |
| 15 | Altcode-Bereinigung (F-X.09) |

### 0.4 Steckbrief je AP (Vorlage für Kap. 5)
Ziel · F-IDs · ersetzte Altteile · betroffene Dateien · Schnittstellen/DDL · **Optimierungen** (technisches Refactoring übernommener Logik nach Regel 8: Kandidat, erwarteter Nutzen, Nachweis der Gleichheit) · Testfälle (U/I/R/M) · Abnahmekriterien · Risiken · Größe (S/M/L) · Abhängigkeiten

---

Entwurfsentscheidungen (technisch, ohne fachliche Wirkung) sind mit **E-..** gekennzeichnet und werden in Runde 1 mit freigegeben.

## 1. Modulschnitt

### 1.1 Schichten und Aufrufregeln
| Schicht | Ort | Verantwortung | Darf aufrufen |
|---|---|---|---|
| Einstiegspunkte | `run_pipeline.py`, `run_forecast_pipeline.py`, `run_maintenance.py`, `app.py` | `.env`, Logging, Konfiguration laden (Q20g, Q20h); Ablauf; `pipeline_runs` | alle |
| Pipeline-Schritte | `pipeline/` | je Schritt: lesen → Fachlogik → schreiben; Fehler je Asset protokollieren (Q17e) | Fachlogik, Quellen, Datenzugriff |
| Fachlogik | `core/` (ohne DB, ohne Dash) | Kennzahlen, Strategie, Portfolio, Modelle, Konfigurationen der Modelle | nur Fachlogik |
| Externe Quellen | `core/finance_adapter.py` | Yahoo, FMP; nur Abruf, keine Umrechnung (Q3) | – |
| Datenzugriff | `db/`, `misc/schema_utils.py`, `sql/` | Engine, Schema, Upsert/Ersetzen, Repositories, Views | – |
| Darstellung | `dashboard/`, `core/dashboard_adapter.py` | Layout, Callbacks, Figuren, Styling; Adapter = Lesen über Views + Cache | Datenzugriff (nur lesend), Fachlogik |

Regeln: Fachlogik kennt weder DB noch Dash (CLAUDE.md §5, F-10.08). Das Dashboard schreibt nie und ruft keine externe Quelle auf (Q5a, Q9). SQL steht nur im Datenzugriff (Repositories, Views).

### 1.2 Module
| Modul | Status | Inhalt | F-IDs |
|---|---|---|---|
| `config/settings.py` | neu (**E-02**) | Laden und Prüfen von `parameter.json`/`constant.json` (Q20g); liefert ein Konfigurationsobjekt an die Einstiegspunkte | F-X.05, F-X.06 |
| `config/parameter.example.json` | neu | versionierte Vorlage (Kap. 3) | F-X.06 |
| `core/logging_config.py` | angepasst | `setup_logging()` wird von den Einstiegspunkten aufgerufen | F-X.07 |
| `db/engine.py`, `db/connections.py` | angepasst | `SQLITE_PATH` relativ zum Projekt; Rücksetzen der Engine für Tests | F-X.07, F-X.08 |
| `db/init_tables.py` | angepasst | Schema anlegen (`CREATE … IF NOT EXISTS`), Views anlegen; kein `env` | F-X.01 |
| `misc/schema_utils.py` | angepasst | generische Helfer: Tabellen über `sqlalchemy.inspect`, `upsert(table, keys, df)`, `replace_for_asset(table, asset_id, df)`, `read_sql` | F-X.01, F-X.02 |
| `db/repositories/` | neu (**E-01**) | ein Repository je Datenbereich: `assets`, `prices`, `fx_rates`, `fundamentals`, `stock_infos`, `ma_strategy`, `model_configs`, `model_versions`, `forecasts`, `pipeline_runs`; `AssetRepository` zieht aus `core/asset_adapter.py` hierher | F-01.x, F-03.x, F-X.04, F-09.x |
| `core/finance_adapter.py` | angepasst | Kursabruf in Originalwährung, ein `.info` je Asset, FX-Abruf, FMP-Abruf; ohne Umrechnung und Live-Kurs | F-02.01, F-02.02, F-14.01, F-01.02 |
| `core/metrics.py` | neu | Renditen, Gesamt-/ann. Rendite, Vola, Sharpe, Kumulierung, Korrelation, RMSE/MAE/MAPE; Konstante 252 (Q2c, Q7c) | F-06.03–F-06.07, F-08.03 |
| `core/indicators.py` | neu | SMA, EMA, RSI, MACD, ATR, OBV, rollierende Vola (aus `pipeline/process_prices.py` herausgelöst, ohne DB) | F-05.01–F-05.03, F-06.02 |
| `core/strategy.py` | neu | MA-Backtest, Grid-Optimierung (Q4) | F-05.04, F-05.05 |
| `core/portfolio.py` | neu (ersetzt `core/portfolio_generator.py`) | gemeinsames Fenster, Portfoliorendite, Optimierer, Gewichte, Long-Positionen, zukünftige Rendite, Custom-Umverteilung (Q20b–Q20d) | F-10.01–F-10.07, F-11.01–F-11.05 |
| `core/model_configs.py` | neu | Standardwerte zusammenführen, Normalisieren, Fingerabdruck, Prüfung (Q19h) | F-09.01 |
| `core/base_model.py`, `core/models.py` | angepasst | nur `OneStepLSTM`: Aufteilung, Skalierung, Netz, Training, Prognose, Holdout-Bewertung, Artefakte speichern/laden | F-07.01–F-07.08, F-08.01, F-09.03 |
| `core/dashboard_adapter.py` | angepasst (**E-04**) | Lesen über Views, Cache mit `run_id`, Anzeigename, Aufruf der Fachlogik; liefert DataFrames, keine Figuren | F-13.02, F-01.07 |
| `pipeline/ingest_assets.py` | angepasst | Assets anlegen, Stammdaten und Stock-Infos aus einem `.info`, Flags | F-01.01–F-01.05, F-14.04, F-14.05 |
| `pipeline/ingest_raw_prices.py` | angepasst | Rohpreise in Originalwährung, Upsert | F-02.01, F-03.01 |
| `pipeline/ingest_fundamentals.py` | neu | Fundamentaldaten roh, Upsert | F-14.01, F-14.02 |
| `pipeline/ingest_fx_rates.py` | neu | Währungen und Zeiträume nach Q18h, Upsert | F-02.02, F-03.02 |
| `pipeline/process_prices.py` | angepasst | EUR-Umrechnung, Lückenbehandlung, Indikatoren, Renditen; Ersetzen je Asset | F-04.01–F-04.03, F-06.01 |
| `pipeline/optimize_ma_strategy.py` | neu | MA-Strategie je Asset, `ma_strategy`, `sma_opt_*` | F-05.06 |
| `pipeline/process_fundamentals.py` | neu | Fundamentaldaten in EUR | F-14.03 |
| `pipeline/forecast/` | neu | `refit.py` (Erst-Training, Refit, Bewertung, Auswahl, Full-Fit, Prognose je Asset), `tuning.py`, `retention.py` | F-07.07, F-07.09, F-07.10, F-08.02, F-09.02, F-09.04–F-09.09 |
| `run_forecast_pipeline.py` | neu | Optionen `--ticker`, `--force-refit`, `--tune` (Q19e) | F-07.10 |
| `run_maintenance.py` | neu (**E-08**) | Unterbefehle `reset-schema`, `remove-asset <T>`, `deactivate-tuned <T>`; jeweils mit Rückfrage | F-X.01, F-01.06, F-09.01 |
| `sql/schema/`, `sql/dashboard/` | angepasst/neu | DDL (Kap. 2), Views; eine Anweisung je Datei | F-X.01, F-13.01, F-08.05 |
| `app.py` | angepasst | `create_app()` mit Layout als Funktion; Registrierung je Sektion | F-12.01 |
| `dashboard/layout.py` | angepasst | Kopf mit globaler Asset-Auswahl (`dcc.Store` local), Sektionen | F-12.02 |
| `dashboard/sections/` | neu (**E-03**) | `market.py`, `portfolio.py`, `technical.py`, `backtesting.py`: je Layout und Callbacks; ersetzt `dashboard/callbacks.py` | F-12.04–F-12.14 |
| `dashboard/components/` | neu | `tables.py` (Tabellenfabrik), `sliders.py` (Regler, UTC-Umrechnung) | F-12.03, F-12.15 |
| `dashboard/figures.py` | neu (**E-04**) | Figurenerzeugung aus DataFrames | F-12.04–F-12.14 |
| `dashboard/styles/table_styles.py` | angepasst | Stilarten aus `main` mit S1–S7, Konfiguration je Tabelle (Q20e) | F-12.15 |
| `tests/` | neu | `unit/`, `integration/`, `regression/`, `conftest.py` (Q20h) | F-X.08 |

### 1.3 Entwurfsentscheidungen zum Modulschnitt
- **E-01 Repositories unter `db/repositories/`:** Heute liegt `AssetRepository` in `core/asset_adapter.py` und ruft beim Anlegen selbst Yahoo auf. Im Zielbild trennt sich Datenzugriff (Repository) vom Abruf (Pipeline-Schritt + `FinanceAdapter`). Repositories liegen deshalb unter `db/`. Alternative: neue Repositories in `core/*_adapter.py` wie bisher; verworfen, weil `core/` sonst Fachlogik und DB-Zugriff mischt.
- **E-02 Konfigurationsmodul in `config/settings.py`:** `config/` ist bereits ein Paket mit den JSON-Dateien.
- **E-03 Dashboard-Sektionen als Module:** je Sektion Layout und Callbacks in einer Datei; `dashboard/callbacks.py` und `dashboard/layout_data.py` entfallen. Hält die Dateien bei vier Sektionen überschaubar (vgl. 1.441 Zeilen in `main:core/dashboard_adapter.py`).
- **E-04 Figuren getrennt vom Adapter:** Der Adapter liefert DataFrames, Figuren entstehen in `dashboard/figures.py`. Heute erzeugt `DashboardAdapter` die Plotly-Figuren selbst (`core/dashboard_adapter.py:35-93`).

## 2. Zielschema (DDL)

SQLite-Syntax, portabel geschrieben nach Q12 (Upsert über `ON CONFLICT`, `true`/`false`, keine Schlüsselwörter als Spaltennamen). Eine Anweisung je Datei (F-X.01). ID-Spalten mit „(P-01)“ werden als `INTEGER PRIMARY KEY` angelegt und in der DDL-Datei als „bei Postgres-Wechsel anpassen“ kommentiert (Q20j). Fremdschlüssel auf `assets(asset_id)` bzw. die genannte Tabelle. Kategorie nach Q8: R = roh (Upsert), A = abgeleitet (je Asset ersetzt), H = Historie (nie gelöscht), S = Stammdaten (Upsert).

| Tabelle | Kat. | Spalten (Typ) | Schlüssel, Prüfungen, Indizes | AP | Basis |
|---|---|---|---|---|---|
| `assets` | S | `asset_id` INTEGER, `ticker` TEXT NOT NULL, `long_name` TEXT, `short_name` TEXT, `currency` TEXT, `quote_type` TEXT, `benchmark_flag` BOOLEAN NOT NULL DEFAULT false, `forecast_flag` BOOLEAN NOT NULL DEFAULT false | PK `asset_id` (P-01); UNIQUE `ticker`; − `name`, − `active_flag` | 03 | Q5g, Q16a, Q17b |
| `raw_prices` | R | `asset_id`, `date` DATE, `open`, `high`, `low`, `close`, `adj_close` REAL, `volume` INTEGER | PK (`asset_id`, `date`); Originalwährung | 04 | Q3 |
| `fundamentals_raw` | R | `asset_id`, `report_date` DATE, `period` TEXT, `measure` TEXT, `value` REAL, `reported_currency` TEXT | PK (`asset_id`, `report_date`, `period`, `measure`); CHECK `period IN ('FY','Q1','Q2','Q3','Q4')` | 05 | Q10a–c |
| `fx_rates` | R | `currency` TEXT, `date` DATE, `rate_to_base` REAL NOT NULL | PK (`currency`, `date`); EUR je Einheit Fremdwährung | 06 | Q3c, Q18h |
| `fundamentals` | A | `asset_id`, `report_date`, `period`, `measure`, `value` REAL | PK wie `fundamentals_raw`; Werte in EUR | 06 | Q10b |
| `price_features` | A | `asset_id`, `date`, `open`, `high`, `low`, `close`, `adj_close` REAL (EUR), `volume` INTEGER, `sma_short`, `sma_long`, `ema_short`, `ema_long`, `rsi`, `macd`, `atr` REAL, `obv` INTEGER, `sma_opt_short`, `sma_opt_long` REAL | PK (`asset_id`, `date`); − `price` | 07 (`sma_opt_*` gefüllt in 09) | Q3a, Q3b, Q4 |
| `return_features` | A | `asset_id`, `date`, `daily_returns` REAL, `return_vola` REAL | PK (`asset_id`, `date`); `return` → `daily_returns` | 07 | Q12 |
| `ma_strategy` | H (je Asset überschrieben) | `asset_id`, `sma_short_window`, `sma_long_window` INTEGER NOT NULL, `market_return`, `strategy_return`, `outperformance` REAL, `use_train` BOOLEAN NOT NULL, `train_ratio` REAL, `sample_start`, `sample_end` DATE, `optimized_at` TIMESTAMP NOT NULL | PK `asset_id` | 09 | Q4, Q4c |
| `stock_infos` | H | `asset_id`, `as_of_date` DATE, `measure` TEXT, `value` REAL | PK (`asset_id`, `as_of_date`, `measure`) | 03 | Q11 |
| `pipeline_runs` | H | `run_id` INTEGER, `pipeline` TEXT NOT NULL, `started_at` TIMESTAMP NOT NULL, `finished_at` TIMESTAMP, `status` TEXT NOT NULL | PK `run_id` (P-01); CHECK `pipeline IN ('data','forecast')`, `status IN ('running','success','failed')` | 02 | Q9, Q19e |
| `model_configs` | H | `config_id` INTEGER, `asset_id`, `name` TEXT NOT NULL, `origin` TEXT NOT NULL, `fingerprint` TEXT NOT NULL, `definition` TEXT NOT NULL (normalisiertes JSON, **E-05**), `model_type` TEXT NOT NULL, `target_column` TEXT NOT NULL, `features` TEXT NOT NULL (JSON-Liste, Reihenfolge maßgeblich), `sequence_length` INTEGER NOT NULL, `scaler` TEXT NOT NULL, `data_start` DATE NOT NULL, `seed` INTEGER NOT NULL, `is_active` BOOLEAN NOT NULL, `created_at` TIMESTAMP NOT NULL, `tuned_at` TIMESTAMP, `tuning_data_end` DATE, `tuning_search_space` TEXT, `tuning_best_val_loss` REAL, `tuning_trials` INTEGER | PK `config_id` (P-01); UNIQUE (`asset_id`, `name`, `fingerprint`); CHECK `origin IN ('parameter','tuned')` | 10 | Q1, Q5d, Q19e, Q19g, Q19h |
| `model_versions` | H | `version_id` INTEGER, `config_id`, `parent_version_id`, `evaluated_version_id` INTEGER, `is_full_fit` BOOLEAN NOT NULL, `data_start`, `data_end` DATE NOT NULL, `prediction_days` INTEGER NOT NULL, `trained_at` TIMESTAMP NOT NULL, `best_epoch` INTEGER, `rmse`, `mae`, `mape` REAL, `eval_start`, `eval_end` DATE, `eval_n_obs` INTEGER, `artifact_dir`, `training_log_path`, `evaluation_log_path` TEXT, `artifacts_removed` BOOLEAN NOT NULL DEFAULT false, `is_active` BOOLEAN NOT NULL DEFAULT false, `activated_at` TIMESTAMP | PK `version_id` (P-01); FK `config_id`, `parent_version_id`, `evaluated_version_id`; höchstens eine aktive Version je Asset (im Code, Test) | 11 | Q5, Q5b, Q5d, Q7c, Q19d, Q19i |
| `forecasts` | H | `version_id`, `asset_id`, `kind` TEXT NOT NULL, `as_of_date`, `target_date` DATE NOT NULL, `horizon_step` INTEGER NOT NULL, `predicted_value` REAL NOT NULL, `created_at` TIMESTAMP NOT NULL | PK (`version_id`, `as_of_date`, `target_date`); Wiederholung ohne neue Daten → `ON CONFLICT DO NOTHING` (Q20k); CHECK `kind IN ('holdout','future')`; INDEX (`asset_id`, `kind`, `target_date`) | 11 | Q7, Q7a, Q19f |

`artifacts_removed` kennzeichnet Versionen, deren Dateien nach Q5b gelöscht wurden (Metadaten bleiben). Ein Verweis auf die `run_id` in `forecasts`/`model_versions` (Q9a) ist nicht vorgesehen.

**Views (`sql/dashboard/`, AP 12 bzw. 11):**
| View | Inhalt | Verbraucher | AP |
|---|---|---|---|
| `v_asset_names` | `asset_id`, `ticker`, `benchmark_flag`, `forecast_flag`, `name_short` = COALESCE(`short_name`, `long_name`, `ticker`), `name_long` = COALESCE(`long_name`, `short_name`, `ticker`); Wahl nach `display_name_field` und Zusammenfassen der Leerzeichen im Adapter an genau einer Stelle | alle Sektionen | 12 |
| `v_returns` | `return_features` ⋈ `assets` (Ticker, `benchmark_flag`), ohne Asset-Filter | Market, Portfolio, Technical | 12 |
| `v_latest_price` | neueste Zeile je Asset aus `price_features`: `date`, `close` (EUR) | Long-Positionen (F-11.03) | 12 |
| `v_active_model` | aktive Version je Asset mit Konfiguration (`name`, `origin`), Kennzahlen, `prediction_days`, `evaluated_version_id` | Backtesting | 11 |
| `v_latest_future_forecast` | neueste `future`-Prognose je Asset mit Ist-Kurs am `as_of_date` (`adj_close` und `close`, Wahl nach `quote_id` im Adapter) | zukünftige Portfoliorendite (Q20c) | 11 |
| `v_forecast_backtest` | `future`-Prognosen ⋈ h-ter Handelstag nach `as_of_date` (`ROW_NUMBER()`), Ist-Kurse | Backtesting (F-08.05) | 11 |

- **E-05 `model_configs.definition`:** vollständige normalisierte Definition als JSON (Grundlage des Fingerabdrucks). Die von Q1/Q5 geforderten Metadaten (Zielspalte, Features und Reihenfolge, Scaler, Sequenzlänge) und `seed`/`data_start` zusätzlich als eigene Spalten, damit sie per SQL abfragbar sind. Übrige Hyperparameter nur im JSON.
- **E-09 DDL je AP:** Jede Tabelle wird in dem AP angelegt bzw. geändert, das sie schreibt (Spalte „AP“). Bis zum ersten Inhalt einer Historientabelle (AP 03: `stock_infos`) erfolgt der Neuaufbau per `reset-schema` und erneutem Datenlauf ohne Datenverlust; danach nur mit Freigabe (Kap. 6, Runde 2).

## 3. Konfigurationsaufbau (`parameter.example.json`)

Alle Schlüssel sind Pflicht; die Prüfregeln stehen in Q20g. Werte unten = heutige Werte bzw. neutrale Beispiele.

**E-06 Gruppierung:** Die heute flache Datei wird in Abschnitte gegliedert. Da sich ohnehin die Mehrzahl der Schlüssel ändert (F-X.05), entsteht kein zusätzlicher Umstellungsaufwand.

```json
{
  "universe":   { "ticker": ["NFLX", "MSFT"], "benchmark_tick": "IWDA.L", "forecast_ticker": ["MSFT"] },
  "data":       { "base_start": "2020-01-01", "quote_id": "adj_close", "stock_infos": ["trailingPE", "forwardPE"] },
  "indicators": { "ma_short": 40, "ma_long": 120, "rsi_window": 14, "macd_fast": 12, "macd_slow": 24, "atr_window": 14, "vol_window": 14 },
  "ma_strategy":{ "use_ma_training": false, "ma_train_ratio": 0.8,
                  "sma1_grid": { "start": 20, "stop": 60, "step": 4 }, "sma2_grid": { "start": 180, "stop": 280, "step": 10 } },
  "portfolio":  { "investment": 5000, "risk_free_rate": 0.0 },
  "dashboard":  { "display_name_field": "short_name" },
  "forecast": {
    "prediction_days": 90,
    "model_files_keep": 3,
    "defaults": { "model_type": "OneStepLSTM", "data_start": "2020-01-01", "features": ["rsi", "atr", "obv", "macd"],
                  "sequence_length": 20, "train_ratio": 0.75, "scaler": "StandardScaler",
                  "n_layers": 4, "neurons": [100, 75, 100, 50], "drop_rates": [0.2, 0.2, 0.1, 0], "drop_rates_recurrent": [0.2, 0.2, 0.1, 0],
                  "dense_activation": "linear", "optimizer": "adam", "learning_rate": 0.001,
                  "epochs": 75, "patience": 10, "batch_size": 32, "seed": 42 },
    "configs": [ { "name": "default" } ],
    "tuning_search_space": { "...": "Startwerte = Suchraum aus main:core/models.py:318-425" }
  }
}
```

| Thema | Festlegung | Basis |
|---|---|---|
| Entfallen | `env`, `base_end`, `get_data`, `sma_short`/`sma_long`, `use_model_training`, `use_hp_tuning`, `refit_epochs`, `model`, `target_col`, `feature_cols`, `model_start` (→ `data_start` je Konfiguration), globale LSTM-Parameter (→ `defaults`), `order_p/d/q` (mit `ArimaModel`, F-07.11) | F-X.05, Q13 |
| Neu | `forecast_ticker`, `risk_free_rate`, `display_name_field`, MA-Grids, `model_files_keep` (N aus Q5b), `defaults`/`configs`, `tuning_search_space`, `seed`, `optimizer`, `learning_rate` | Q2a, Q4, Q5b, Q5g, Q16, Q19e, Q19g, Q19h |
| **E-07 `quote_id`** | Werte sind Spaltennamen von `price_features` (`adj_close` \| `close`) statt der Altkonstante `ADJUSTED_CLOSE`; `constant.json["columns"]` entfällt (F-X.05) | Q3b, Q14 |
| `constant.json` | bleibt: `dashboard` (Anzeigenamen der Spalten), `fundamentals` (Endpunkte, Kennzahlen, Q10c), `port_keys` ohne `equal`; entfällt: `datamodel`, `columns` | F-X.05 |
| Seed-Wert | Beispielwert 42; der Wert wird in AP 10 festgelegt und dokumentiert (CLAUDE.md §8) | Q19g |

## 4. Arbeitspakete: Schnitt und Reihenfolge

Gegenüber dem vorläufigen Schnitt (0.3) sind FX und die EUR-Fundamentaldaten hinter die rohen Fundamentaldaten gerückt (Q18h: FX-Abruf braucht die Berichtswährungen). Reine Altcode-Zeilen mit Art „Entfällt“ gehören zu AP 16; Zeilen mit Art „Entfällt“, die eine Schema- oder Konfigurationsänderung bewirken, zu dem AP, das sie umsetzt.

| AP | Titel | F-IDs | Abh. (AP) | Pipeline-Schritte nach dem AP | Dashboard nach dem AP |
|---|---|---|---|---|---|
| 01 | Fundament: Konfiguration, Einstiegspunkte, Schema-Initialisierung, Tests | F-X.01, F-X.05, F-X.06, F-X.07, F-X.08 | – | wie heute, ohne `env`/automatischen Reset | wie heute |
| 02 | Upsert, Laufprotokoll, Orchestrierung | F-X.02, F-X.03, F-X.04, F-13.03 | 01 | wie heute, mit `pipeline_runs`, Upsert | wie heute |
| 03 | Assets, Stammdaten, Stock-Infos | F-01.01–F-01.05, F-14.04, F-14.05 | 02 | + Stammdaten/Stock-Infos | Market eingeschränkt (`assets.name` entfällt) |
| 04 | Rohpreise in Originalwährung | F-02.01, F-03.01 | 03 | Rohpreise ohne Umrechnung | eingeschränkt |
| 05 | Fundamentaldaten roh | F-14.01, F-14.02 | 03 | + Fundamentaldaten roh | eingeschränkt |
| 06 | FX-Kurse und Fundamentaldaten in EUR | F-02.02, F-03.02, F-14.03 | 04, 05 | + FX, + Fundamentaldaten EUR | eingeschränkt |
| 07 | Vorverarbeitung, Indikatoren, Renditen | F-04.01–F-04.03, F-05.01–F-05.03, F-06.01, F-06.02 | 06 | `process_prices` neu | eingeschränkt |
| 08 | Kennzahlenmodul | F-06.03–F-06.07, F-08.03 | 07 | unverändert | eingeschränkt |
| 09 | MA-Strategie | F-05.04–F-05.06 | 07, 08 | + MA-Strategie (Datenpipeline vollständig) | eingeschränkt |
| 10 | ML-Kern und Modellkonfigurationen | F-07.01–F-07.06, F-07.08, F-09.01 | 07 | Datenpipeline vollständig | eingeschränkt |
| 11 | Bewertung, Versionen, Auswahl, Forecast-Pipeline, Wartung | F-01.06, F-07.07, F-07.09, F-07.10, F-08.01, F-08.02, F-08.04, F-08.05, F-09.02–F-09.10 | 08, 10 | + `run_forecast_pipeline.py` | eingeschränkt |
| 12 | Dashboard-Grundgerüst | F-01.07, F-12.01–F-12.03, F-12.15, F-12.16, F-13.01, F-13.02 | 02, 03, 07 | – | Gerüst: Auswahl, Regler, Styling, Cache |
| 13 | Market-Sektion | F-12.04–F-12.06 | 08, 12 | – | **Market wieder vollständig** (Ende von Regel 6) |
| 14 | Portfolio | F-10.01–F-10.08, F-11.01–F-11.05, F-12.07, F-12.08 | 08, 11, 12 | – | + Portfolio |
| 15 | Technical und Backtesting | F-12.09–F-12.14 | 06, 09, 11, 12 | – | + Technical, Backtesting (vollständig) |
| 16 | Altcode-Bereinigung | F-02.03, F-04.04, F-07.11, F-08.06, F-09.11, F-10.09, F-11.06, F-X.09 | alle | – | – |

Hinweise:
- F-X.03 (Orchestrierung) legt in AP 02 den Rahmen; jedes folgende AP hängt seinen Pipeline-Schritt dort ein. Reihenfolge nach Q18h: Schema → Assets/Stammdaten/Stock-Infos → Rohpreise → Fundamentaldaten roh → FX → `process_prices` → MA-Strategie → Fundamentaldaten EUR.
- F-01.06 (Asset entfernen) liegt in AP 11, weil erst dort alle asset-bezogenen Tabellen existieren; `run_maintenance.py` entsteht in AP 01 mit `reset-schema` (F-X.01).
- F-X.01 liegt in AP 01, weil die Test-DB-Fixture (F-X.08) das Schema anlegt und F-X.05 den Parameter `env` entfernt, den `db/init_tables.py` heute liest.
- F-09.10 (Ordner `models/` löschen) liegt in AP 11 und erfolgt nur nach ausdrücklicher Freigabe (Q6e).
- F-01.07 (Anzeigename) liegt in AP 12, weil er an genau einer Stelle im Dashboard-Adapter aufgelöst wird.
- Die Zuordnung ist vollständig: alle 105 Zeilen der Matrix genau einmal (per Skript geprüft).

## 5. AP-Steckbriefe
*(Runde 2, ausstehend)*

## 6. Übergreifende Themen
*(Runde 2, ausstehend)*

## 7. Offene Punkte

| ID | Thema | Befund [V] | Empfehlung | Betrifft |
|---|---|---|---|---|
| P-01 | ✅ entschieden → Q20j (Variante A, 2026-12-11) · Automatisch vergebene IDs und Portabilität (Q12) | Q12 verlangt, dass „beide Datenbanken die ID vergeben“, und verschiebt die DDL auf die Umsetzung. Es gibt keine gemeinsame DDL-Syntax: SQLite vergibt IDs über `INTEGER PRIMARY KEY`, Postgres braucht `GENERATED … AS IDENTITY` (in SQLite unbekannt). Betroffen: `assets`, `pipeline_runs`, `model_configs`, `model_versions`. Das Schema liegt heute als SQL-Dateien vor (`sql/schema/`). | (A) SQL-Dateien wie bisher mit `INTEGER PRIMARY KEY` (SQLite); die vier ID-Spalten werden in der Doku für den späteren Postgres-Wechsel als anzupassen markiert. Kein neues Muster, keine Mehrarbeit jetzt; Q12 sieht den Wechsel ohnehin als eigenes Vorhaben mit Neuaufbau. Alternativen: (B) Tabellen als SQLAlchemy-Metadaten statt SQL-Dateien (portabel, aber neues Muster, Views bleiben SQL); (C) zwei DDL-Sätze je Datenbank (doppelte Pflege). | Kap. 2, F-X.01 |
| P-02 | ✅ entschieden → Q20k (Variante A, 2026-12-11) · Primärschlüssel von `forecasts` und wiederholte Läufe (Q7, Q7a) | Q7 legt den PK (`version_id`, `as_of_date`, `target_date`) fest; Q7a verlangt, dass alle Läufe erhalten bleiben, „auch bei mehreren Läufen am selben Tag“. Läuft die Forecast-Pipeline ohne neue Daten erneut, ist die aktive Version unverändert (kein Refit, Q19i), und die Prognose hätte denselben Schlüssel → Konflikt. Bei gleicher Version und gleichen Daten ist die Prognose identisch (Netz und Scaler fest, `predict` ohne Zufall). Mit `--force-refit` entsteht eine neue Version, also ein neuer Schlüssel. | PK bleibt wie Q7. Existiert für (`version_id`, `as_of_date`) bereits eine Prognose, wird keine neue erzeugt (`ON CONFLICT DO NOTHING`, protokolliert). Begründung: Ein zweiter Eintrag wäre eine identische Kopie; „nichts wird überschrieben“ (Q7a) bleibt gewahrt. Alternative: `created_at` in den PK (speichert identische Duplikate; alle Abfragen müssen dann deduplizieren). | Kap. 2, F-07.09 |
| P-03 | ✅ entschieden → Q20i (Variante A, 2026-12-11) · Bezugszeitraum der MA-Strategie im Dashboard (Rückfrage zu F-05.06) | Optimierte Fenster sind gegenüber dem Dashboard statisch (`main` und Q4/Q4c). F-12.11 ließ offen, über welchen Zeitraum Position und kumulierte Renditen berechnet werden; `main` rechnet über die gesamte Historie und schneidet nur zu, die Outperformance gilt für den Optimierungszeitraum. | A: wie `main`; Outperformance mit Optimierungszeitraum beschriftet. Verworfen: B (Neubewertung im Reglerzeitraum), C (Neuoptimierung im Dashboard). | F-12.11, AP 15 |
