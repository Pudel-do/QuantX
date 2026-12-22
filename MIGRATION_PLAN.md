# QuantX – Migrationsplan (MIGRATION_PLAN)

Stand: 2026-12-21 (AP 15: Entscheidungen V1–V13, Nachtrag W1–W4, View `v_latest_stock_info`; AP 13: Entscheidungen T1–T6, Tabellen-ids `stock_performance_table`/`portfolio_performance_table`; AP 12: Entscheidungen O1–O7, `v_asset_names` entfällt; ✅ gesamter Plan freigegeben: Kap. 0–7, E-01 bis E-10, P-01 bis P-05; Ergänzung 6.4 Test-Ticker nach Q20m; E-10 präzisiert nach Q20n; Kap. 1.2 um `core/fx.py` und `exchange_rates.json` in `config/settings.py` ergänzt, AP 06; `core/metrics.py` entsteht bereits in AP 07, Entscheidung H1; AP 11 in 11a/11b geteilt, Entscheidung M0) · Grundlage: `FUNCTION_MATRIX.md` (Blöcke A–C freigegeben), PROJECT_ANALYSIS §10 (Q1–Q20)

---

## 0. Erstellungsregeln und Vorgehen

### 0.1 Zweck
Der Plan setzt die Funktionsmatrix in Arbeitspakete (AP) um. Die Matrix beschreibt **was** sich ändert, der Plan **wie** und **in welcher Reihenfolge**: Modulschnitt, Zielschema (DDL), Konfigurationsaufbau, Arbeitspakete, Testfälle und Abnahmekriterien.

### 0.2 Regeln
1. **Keine neuen Entscheidungen:** Fachliche Festlegungen stehen nur in PROJECT_ANALYSIS §10 und werden per `Q…` referenziert. Ergibt sich beim Planen eine fachliche Frage, wird sie in Kap. 7 als offener Punkt (`P-..`) geführt und vom Nutzer entschieden.
2. **Vollständige Zuordnung:** Jede F-ID der Matrix gehört zu genau einem AP. Die Spalte „AP“ der Matrix wird nach der Freigabe des Plans einmalig gefüllt.
3. **Abhängigkeiten nur rückwärts:** Ein AP setzt nur frühere APs voraus.
4. **Ersetzte Altteile:** Jedes AP nennt die Altteile aus FUNCTION_MATRIX Kap. 4, die es ersetzt (Checkliste für AP 16).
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
| `config/settings.py` | neu (**E-02**) | Laden und Prüfen von `parameter.json`/`constant.json` (Q20g), ab AP 06 auch `exchange_rates.json` (Basiswährung, Ausnahmen zur FX-Ticker-Regel; Entscheidung G1); liefert ein Konfigurationsobjekt an die Einstiegspunkte | F-X.05, F-X.06 |
| `config/parameter.example.json` | neu | versionierte Vorlage (Kap. 3) | F-X.06 |
| `core/logging_config.py` | angepasst | `setup_logging()` wird von den Einstiegspunkten aufgerufen | F-X.07 |
| `db/engine.py` (`db/connections.py` ungenutzt, in AP 16 gelöscht, X2) | angepasst | `SQLITE_PATH` relativ zum Projekt; Rücksetzen der Engine für Tests | F-X.07, F-X.08 |
| `db/init_tables.py` | angepasst | Schema anlegen (`CREATE … IF NOT EXISTS`), Views anlegen; kein `env` | F-X.01 |
| `misc/schema_utils.py` | angepasst | generische Helfer: Tabellen über `sqlalchemy.inspect`, `upsert(table, keys, df)`, `replace_for_asset(table, asset_id, df)`, `read_sql` | F-X.01, F-X.02 |
| `db/repositories/` | neu (**E-01**) | ein Repository je Datenbereich: `assets`, `prices`, `fx_rates`, `fundamentals`, `stock_infos`, `ma_strategy`, `model_configs`, `model_versions`, `forecasts`, `pipeline_runs`; `AssetRepository` zieht aus `core/asset_adapter.py` hierher | F-01.x, F-03.x, F-X.04, F-09.x |
| `core/finance_adapter.py` | angepasst | Kursabruf in Originalwährung, ein `.info` je Asset, FX-Abruf, FMP-Abruf; ohne Umrechnung und Live-Kurs | F-02.01, F-02.02, F-14.01, F-01.02 |
| `core/metrics.py` | neu (angelegt in AP 07 mit `log_returns`, Entscheidung H1; ausgebaut in AP 08) | Renditen, Gesamt-/ann. Rendite, Vola, Sharpe, Kumulierung, Korrelation, RMSE/MAE/MAPE; Konstante 252 (Q2c, Q7c) | F-06.03–F-06.07, F-08.03 |
| `core/fx.py` | neu (AP 06, Entscheidung G3) | FX-Ticker-Regel mit Ausnahmen, Kurs zum Stichtag mit ffill (ohne Vorgängerwert NaN); ohne DB; genutzt von `ingest_fx_rates`, `process_fundamentals` und ab AP 07 `process_prices` | F-02.02, F-14.03 |
| `core/indicators.py` | neu | SMA, EMA, RSI, MACD, ATR, OBV, rollierende Vola (aus `pipeline/process_prices.py` herausgelöst, ohne DB) | F-05.01–F-05.03, F-06.02 |
| `core/strategy.py` | neu | MA-Backtest, Grid-Optimierung (Q4) | F-05.04, F-05.05 |
| `core/portfolio.py` | neu (ersetzt `core/portfolio_generator.py`) | gemeinsames Fenster, Portfoliorendite, Optimierer, Gewichte, Long-Positionen, zukünftige Rendite, Custom-Umverteilung (Q20b–Q20d) | F-10.01–F-10.07, F-11.01–F-11.05 |
| `core/model_configs.py` | neu | Standardwerte zusammenführen, Normalisieren, Fingerabdruck, Prüfung (Q19h) | F-09.01 |
| `core/base_model.py`, `core/models.py` | angepasst (Altcode lag bis AP 16 unverändert in `core/legacy_base_model.py`/`core/legacy_models.py`, Entscheidung L1 in AP 10; in AP 16 gelöscht) | nur `OneStepLSTM`: Aufteilung, Skalierung, Netz, Training, Prognose, Holdout-Bewertung, Artefakte speichern/laden | F-07.01–F-07.08, F-08.01, F-09.03 |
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
| `fundamentals_raw` | R | `asset_id`, `report_date` DATE, `period` TEXT, `measure` TEXT, `value` REAL NOT NULL (fehlender Wert → keine Zeile, Entscheidung AP 05), `reported_currency` TEXT | PK (`asset_id`, `report_date`, `period`, `measure`); CHECK `period IN ('FY','Q1','Q2','Q3','Q4')` | 05 | Q10a–c |
| `fx_rates` | R | `currency` TEXT, `date` DATE, `rate_to_base` REAL NOT NULL | PK (`currency`, `date`); EUR je Einheit Fremdwährung | 06 | Q3c, Q18h |
| `fundamentals` | A | `asset_id`, `report_date`, `period`, `measure`, `value` REAL | PK wie `fundamentals_raw`; Werte in EUR | 06 | Q10b |
| `price_features` | A | `asset_id`, `date`, `open`, `high`, `low`, `close`, `adj_close` REAL (EUR), `volume` INTEGER, `sma_short`, `sma_long`, `ema_short`, `ema_long`, `rsi`, `macd`, `atr` REAL, `obv` INTEGER, `sma_opt_short`, `sma_opt_long` REAL | PK (`asset_id`, `date`); − `price` | 07 (`sma_opt_*` gefüllt in 09) | Q3a, Q3b, Q4 |
| `return_features` | A | `asset_id`, `date`, `daily_returns` REAL, `return_vola` REAL | PK (`asset_id`, `date`); `return` → `daily_returns` | 07 | Q12 |
| `ma_strategy` | A (je Lauf neu berechnet; korrigiert von H, Entscheidung J4 in AP 09) | `asset_id`, `sma_short_window`, `sma_long_window` INTEGER NOT NULL, `market_return`, `strategy_return`, `outperformance` REAL, `use_train` BOOLEAN NOT NULL, `train_ratio` REAL, `sample_start`, `sample_end` DATE, `optimized_at` TIMESTAMP NOT NULL | PK `asset_id` | 09 | Q4, Q4c |
| `stock_infos` | H | `asset_id`, `as_of_date` DATE, `measure` TEXT, `value` REAL | PK (`asset_id`, `as_of_date`, `measure`) | 03 | Q11 |
| `pipeline_runs` | H | `run_id` INTEGER, `pipeline` TEXT NOT NULL, `started_at` TIMESTAMP NOT NULL, `finished_at` TIMESTAMP, `status` TEXT NOT NULL | PK `run_id` (P-01); CHECK `pipeline IN ('data','forecast')`, `status IN ('running','success','failed')` | 02 | Q9, Q19e |
| `model_configs` | H | `config_id` INTEGER, `asset_id`, `name` TEXT NOT NULL, `origin` TEXT NOT NULL, `fingerprint` TEXT NOT NULL, `definition` TEXT NOT NULL (normalisiertes JSON, **E-05**), `model_type` TEXT NOT NULL, `target_column` TEXT NOT NULL, `features` TEXT NOT NULL (JSON-Liste, Reihenfolge maßgeblich), `sequence_length` INTEGER NOT NULL, `scaler` TEXT NOT NULL, `data_start` DATE NOT NULL, `seed` INTEGER NOT NULL, `is_active` BOOLEAN NOT NULL, `created_at` TIMESTAMP NOT NULL, `tuned_at` TIMESTAMP, `tuning_data_end` DATE, `tuning_search_space` TEXT, `tuning_best_val_loss` REAL, `tuning_trials` INTEGER | PK `config_id` (P-01); UNIQUE (`asset_id`, `name`, `fingerprint`); CHECK `origin IN ('parameter','tuned')` | 10 | Q1, Q5d, Q19e, Q19g, Q19h |
| `model_versions` | H | `version_id` INTEGER, `config_id`, `parent_version_id`, `evaluated_version_id` INTEGER, `is_full_fit` BOOLEAN NOT NULL, `data_start`, `data_end` DATE NOT NULL, `prediction_days` INTEGER NOT NULL, `trained_at` TIMESTAMP NOT NULL, `best_epoch` INTEGER, `rmse`, `mae`, `mape` REAL, `eval_start`, `eval_end` DATE, `eval_n_obs` INTEGER, `artifact_dir`, `training_log_path`, `evaluation_log_path` TEXT, `artifacts_removed` BOOLEAN NOT NULL DEFAULT false, `is_active` BOOLEAN NOT NULL DEFAULT false, `activated_at` TIMESTAMP | PK `version_id` (P-01); FK `config_id`, `parent_version_id`, `evaluated_version_id`; höchstens eine aktive Version je Asset (im Code, Test) | 11 | Q5, Q5b, Q5d, Q7c, Q19d, Q19i |
| `forecasts` | H | `version_id`, `asset_id`, `kind` TEXT NOT NULL, `as_of_date`, `target_date` DATE NOT NULL, `horizon_step` INTEGER NOT NULL, `predicted_value` REAL NOT NULL, `created_at` TIMESTAMP NOT NULL | PK (`version_id`, `as_of_date`, `target_date`); Wiederholung ohne neue Daten → `ON CONFLICT DO NOTHING` (Q20k); CHECK `kind IN ('holdout','future')`; INDEX (`asset_id`, `kind`, `target_date`) | 11 | Q7, Q7a, Q19f |

`artifacts_removed` kennzeichnet Versionen, deren Dateien nach Q5b gelöscht wurden (Metadaten bleiben). Ein Verweis auf die `run_id` in `forecasts`/`model_versions` (Q9a) ist nicht vorgesehen.

**Views (`sql/dashboard/`, AP 12 bzw. 11):**
| View | Inhalt | Verbraucher | AP |
|---|---|---|---|
| ~~`v_asset_names`~~ (entfallen in AP 12, O5) | `asset_id`, `ticker`, `benchmark_flag`, `forecast_flag`, `name_short` = COALESCE(`short_name`, `long_name`, `ticker`), `name_long` = COALESCE(`long_name`, `short_name`, `ticker`); Wahl nach `display_name_field` und Zusammenfassen der Leerzeichen im Adapter an genau einer Stelle | alle Sektionen | 12 |
| `v_returns` | `return_features` ⋈ `assets` (Ticker, `benchmark_flag`), ohne Asset-Filter | Market, Portfolio, Technical | 12 |
| `v_latest_price` | neueste Zeile je Asset aus `price_features`: `date`, `close` (EUR) | Long-Positionen (F-11.03) | 12 |
| `v_active_model` | aktive Version je Asset mit Konfiguration (`name`, `origin`), Kennzahlen, `prediction_days`, `evaluated_version_id` | Backtesting | 11 |
| `v_latest_future_forecast` | neueste `future`-Prognose je Asset mit Ist-Kurs am `as_of_date` (`adj_close` und `close`, Wahl nach `quote_id` im Adapter) | zukünftige Portfoliorendite (Q20c) | 11 |
| `v_forecast_backtest` | `future`-Prognosen ⋈ h-ter Handelstag nach `as_of_date` (`ROW_NUMBER()`), Ist-Kurse | Backtesting (F-08.05) | 11 |
| `v_model_evaluations` | alle Bewertungsversionen je Asset mit Ticker, Konfiguration (`name`, `origin`, `definition`, Aktiv-Kennzeichen), Holdout-Kennzahlen, `is_selected` (liegt dem aktiven Full-Fit zugrunde) | Backtesting: Modellauswahl (F-08.04) | 11b |
| `v_holdout_evaluation` | Holdout-Prognose ⋈ Ist-Kurs der Zielspalte der Konfiguration je Version und Handelstag | Backtesting: Grafik Ist gegen Prognose (F-08.04) | 11b |
| `v_latest_stock_info` | neuester Wert je Asset und Kennzahl aus `stock_infos` mit `as_of_date` und Ticker | Technical: Stock-Infos (F-12.14, V6) | 15 |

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
| Seed-Wert | **42** (festgelegt in AP 10, Entscheidung L3), je Konfiguration überschreibbar; `enable_op_determinism` aus, Restunterschiede über Toleranzen in Tests (CLAUDE.md §8) | Q19g |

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
| 11a | Bewertung, Versionen, Auswahl, Forecast-Pipeline | F-07.09, F-07.10 (ohne `--tune`), F-08.01, F-08.02, F-08.05, F-09.02–F-09.07, F-09.09, F-09.10 | 08, 10 | + `run_forecast_pipeline.py` | eingeschränkt |
| 11b | Tuning, Aufbewahrung, Wartung | F-01.06, F-07.07, F-08.04, F-09.08 (+ `deactivate-tuned`, `--tune`) | 11a | + `--tune`, Aufbewahrung, Views der Holdout-Bewertung | eingeschränkt |
| 12 | Dashboard-Grundgerüst | F-01.07, F-12.01–F-12.03, F-12.15, F-12.16, F-13.01, F-13.02 | 02, 03, 07 | – | Gerüst: Auswahl, Regler, Styling, Cache |
| 13 | Market-Sektion | F-12.04–F-12.06 | 08, 12 | – | **Market wieder vollständig** (Ende von Regel 6) |
| 14 | Portfolio | F-10.01–F-10.08, F-11.01–F-11.05, F-12.07, F-12.08 | 08, 11, 12 | – | + Portfolio |
| 15 | Technical und Backtesting | F-12.09–F-12.14 | 06, 09, 11, 12 | – | + Technical, Backtesting (vollständig) |
| 16 | Altcode-Bereinigung | F-02.03, F-04.04, F-07.11, F-08.06, F-09.11, F-10.09, F-11.06, F-X.09 | alle | – | – |

Hinweise:
- F-X.03 (Orchestrierung) legt in AP 02 den Rahmen; jedes folgende AP hängt seinen Pipeline-Schritt dort ein. Reihenfolge nach Q18h: Schema → Assets/Stammdaten/Stock-Infos → Rohpreise → Fundamentaldaten roh → FX → `process_prices` → MA-Strategie → Fundamentaldaten EUR.
- F-01.06 (Asset entfernen) liegt in AP 11b, weil erst dort alle asset-bezogenen Tabellen existieren; `run_maintenance.py` entsteht in AP 01 mit `reset-schema` (F-X.01).
- F-X.01 liegt in AP 01, weil die Test-DB-Fixture (F-X.08) das Schema anlegt und F-X.05 den Parameter `env` entfernt, den `db/init_tables.py` heute liest.
- F-09.10 (Ordner `models/` löschen) liegt in AP 11a und erfolgt nur nach ausdrücklicher Freigabe (Q6e); umgesetzt als manueller Schritt des Nutzers vor dem ersten Forecast-Lauf (Entscheidung M6).
- AP 11 ist nach Freigabe (Entscheidung M0, 2026-12-19) in 11a und 11b geteilt (Risiko aus Kap. 6.6).
- F-01.07 (Anzeigename) liegt in AP 12, weil er an genau einer Stelle im Dashboard-Adapter aufgelöst wird.
- Die Zuordnung ist vollständig: alle 105 Zeilen der Matrix genau einmal (per Skript geprüft).

## 5. AP-Steckbriefe

Gemeinsam für alle APs: Ablauf nach Regel 7 und Kap. 6.1; ersetzte Altteile werden im AP funktional abgelöst und erst in AP 16 gelöscht (FUNCTION_MATRIX Kap. 4), außer „angepasst“ (Änderung im AP selbst). Integrationstests rufen nie Yahoo oder FMP auf (Kap. 6.4). Größe: S ≈ 1 Sitzung, M ≈ 2–3, L ≈ 4 und mehr.

### AP 01 – Fundament: Konfiguration, Einstiegspunkte, Schema-Initialisierung, Tests · Größe M
- **Ziel:** versionierte, geprüfte Konfiguration; Einstiegspunkte ohne Import-Nebeneffekte; Schema ohne `env` und ohne automatischen Reset; lauffähige Test-Infrastruktur.
- **F-IDs:** F-X.01, F-X.05, F-X.06, F-X.07, F-X.08 · **Abh.:** –
- **Ersetzte Altteile:** Parameter `env`, `sma_short`/`sma_long`, `refit_epochs`, globale Modellparameter (in der neuen Struktur ersetzt); `db/init_tables.py`, `misc/schema_utils.drop_all_tables`/`init_schema`, `core/logging_config.py`, `db/engine.py`, `app.py` (Import-Nebeneffekte), `constant.json` (`datamodel`, `columns`), `requirements.txt` (angepasst).
- **Dateien:** neu `config/settings.py`, `config/parameter.example.json`, `run_maintenance.py` (`reset-schema`, Kap. 6.2), `requirements-dev.txt`, `tests/conftest.py`, `tests/regression/reference_manifest.json`, Hilfsfunktionen für Referenzdaten; angepasst `db/init_tables.py`, `misc/schema_utils.py`, `db/engine.py`, `core/logging_config.py`, `app.py`, `run_pipeline.py`, `requirements.txt`, `config/constant.json`, `.gitignore` (falls nötig); bestehende Pipeline-Schritte lesen ihre Werte aus dem Konfigurationsobjekt statt `read_json("parameter.json")`.
- **Schnittstellen:** `load_settings() -> Settings` (Abbruch mit allen Fehlern); `init_schema()` nur `CREATE … IF NOT EXISTS`; Tabellenliste über `sqlalchemy.inspect`.
- **Optimierungen:** keine.
- **Tests:** U je Prüfregel aus Q20g; U Vorlage besteht die Prüfung; I `init_schema` zweimal hintereinander ohne Fehler und ohne Datenverlust; I kein Einstiegspunkt lädt beim Import `.env` oder öffnet die DB; U Schutzprüfung gegen `db/data.db`; R-Hilfsfunktionen: `skip` bei fehlenden Dateien, Fehler bei abweichender Prüfsumme.
- **Abnahme:** `pytest` grün; `run_pipeline.py` läuft mit der neuen `parameter.json` wie vorher (Kap. 6.1); `parameter.json` des Nutzers auf die neue Struktur umgestellt (durch den Nutzer, Vorlage als Muster).
- **Risiken:** Altskripte aus `main` laufen danach nicht mehr (alte Schlüssel fehlen); gewollt, schützt zugleich die Referenzdaten (Kap. 6.3).

### AP 02 – Upsert, Laufprotokoll, Orchestrierung · Größe M
- **Ziel:** idempotenter Datenlauf mit Protokoll.
- **F-IDs:** F-X.02, F-X.03, F-X.04, F-13.03 · **Abh.:** 01
- **Ersetzte Altteile:** `RunPipeline.py`, Parameter `get_data`; angepasst `run_pipeline.py`, `misc/schema_utils.write_sql`.
- **Dateien:** `misc/schema_utils.py` (`upsert`, `replace_for_asset`), `db/repositories/pipeline_runs.py`, `sql/schema/` (`pipeline_runs`), `run_pipeline.py`, bestehende Schritte (`INSERT OR IGNORE` → Upsert bzw. Ersetzen je Asset).
- **Schnittstellen:** `upsert(table, key_cols, df)`; `replace_for_asset(table, asset_id, df)` in einer Transaktion; `PipelineRunRepository.start(pipeline) -> run_id`, `.finish(run_id, status)`; Schrittliste in `run_pipeline.py`, in die spätere APs ihren Schritt einhängen.
- **Optimierungen:** keine.
- **Tests:** U Upsert aktualisiert vorhandene Zeilen (z. B. geändertes `adj_close`); U Ersetzen je Asset lässt andere Assets unberührt, Rollback bei Fehler; I zwei Läufe mit gleichen (gefälschten) Quelldaten → identische Tabelleninhalte; I Schrittfehler → `status = 'failed'`, `finished_at` gesetzt.
- **Abnahme:** Datenlauf schreibt `pipeline_runs`; zweiter Lauf ändert nichts.
- **Risiken:** gering.

### AP 03 – Assets, Stammdaten, Stock-Infos · Größe M
- **Ziel:** Asset-Universum nach Q17 mit einem `.info` je Asset und Lauf.
- **F-IDs:** F-01.01–F-01.05, F-14.04, F-14.05 · **Abh.:** 02
- **Ersetzte Altteile:** `GetAndProcessData.get_stock_infos`, `FinanceAdapter.get_stock_infos`/`get_company_name`; `AssetRepository` zieht nach `db/repositories/assets.py` (E-01).
- **Dateien:** `sql/schema/` (`assets` geändert, `stock_infos` neu), `db/repositories/assets.py`, `db/repositories/stock_infos.py`, `pipeline/ingest_assets.py`, `core/finance_adapter.py`.
- **DDL:** `assets` − `name`, − `active_flag`, + `forecast_flag`, + `quote_type`; `stock_infos` (Kap. 2). Neuaufbau per `reset-schema` (Kap. 6.2).
- **Optimierungen:** ein `.info`-Aufruf je Asset und Lauf statt bisher bis zu drei (bereits Q11).
- **Tests:** U Liste fügt nur hinzu (entfernter Ticker bleibt, Q17c); U `benchmark_flag` per `=` (Ticker mit `_`, das bei `LIKE` als Platzhalter wirkt); U `forecast_flag` aus der Liste, Benchmark nie; U fehlender Stock-Info-Wert → keine Zeile, übrige bleiben (A-02); I `.info` genau einmal je Asset und Lauf (gezählter Fake); I Upsert der Namen bei geändertem `shortName`.
- **Abnahme:** `assets` und `stock_infos` nach einem Lauf gefüllt; Dashboard darf eingeschränkt sein (Regel 6).
- **Risiken:** Feld `quoteType` bei Yahoo [A, Q5g] → bei Umsetzung per Testabruf prüfen; fehlt es, bleibt `quote_type` NULL.

### AP 04 – Rohpreise in Originalwährung · Größe S
- **Ziel:** `raw_prices` in Originalwährung, ohne Umrechnung und ohne `.info` beim Abruf.
- **F-IDs:** F-02.01, F-03.01 · **Abh.:** 03
- **Ersetzte Altteile:** `GetAndProcessData.get_merged_quotes`/`get_daily_stock_data`, `misc/utils.rename_yfcolumns`; angepasst `FinanceAdapter.get_trade_data`/`_download_data`, `misc/utils.get_business_day`/`get_last_business_day`.
- **Dateien:** `core/finance_adapter.py`, `pipeline/ingest_raw_prices.py`, `db/repositories/prices.py`.
- **Optimierungen:** Kandidat: Abruf aller Ticker in einem `yf.download`-Aufruf statt je Ticker. Nur umsetzen, wenn fehlende Daten weiterhin je Asset erkannt und protokolliert werden (Q17e); Nachweis: gleiche Zeilen wie der Einzelabruf (gefälschte Antwort im Test).
- **Tests:** U Abruf ohne Umrechnung (gefälschte Antwort in USD bleibt USD); U Asset ohne Daten → Protokoll, Lauf läuft weiter; I Upsert übernimmt rückwirkend geändertes `adj_close`.
- **Abnahme:** `raw_prices` in Originalwährung. Bis AP 07 rechnet `process_prices` übergangsweise auf Originalwährung (Dashboard eingeschränkt).
- **Risiken:** Änderungen der yfinance-Schnittstelle (Version 0.2.61 festgeschrieben, AP 01).

### AP 05 – Fundamentaldaten roh · Größe S
- **Ziel:** konfigurierte FMP-Kennzahlen je Asset im Long-Format.
- **F-IDs:** F-14.01, F-14.02 · **Abh.:** 03
- **Ersetzte Altteile:** `GetAndProcessData.get_fundamentals`, `drop_duplicate_fundamental_cols`; angepasst `FinanceAdapter.get_fundamental`, `_establish_fmb_connection`.
- **Dateien:** `sql/schema/` (`fundamentals_raw`), `db/repositories/fundamentals.py`, `pipeline/ingest_fundamentals.py`, `core/finance_adapter.py`.
- **Optimierungen:** keine.
- **Tests:** U nur konfigurierte Kennzahlen, `period = 'FY'`; U doppelte Kennzahl aus zwei Abschlüssen → eine Zeile (PK); U leere Antwort (ETF) → Protokoll, kein Abbruch; I Upsert.
- **Abnahme:** `fundamentals_raw` nach einem Lauf gefüllt (soweit FMP liefert); API-Key weiter aus der Umgebungsvariablen.
- **Risiken:** FMP-Tarifgrenzen [A, Q10a]; keine Regressionsreferenz (H-01).

### AP 06 – FX-Kurse und Fundamentaldaten in EUR · Größe M
- **Ziel:** `fx_rates` nach Q18h; `fundamentals` in EUR.
- **F-IDs:** F-02.02, F-03.02, F-14.03 · **Abh.:** 04, 05
- **Ersetzte Altteile:** `FinanceAdapter._fundamental_converter`; angepasst `config/exchange_rates.json` (nur Ausnahmen).
- **Dateien:** `sql/schema/` (`fx_rates`, `fundamentals`), `db/repositories/fx_rates.py`, `pipeline/ingest_fx_rates.py`, `pipeline/process_fundamentals.py`, `core/finance_adapter.py`.
- **Optimierungen:** keine.
- **Tests:** U Währungen aus `assets` und `fundamentals_raw` ohne EUR; U Start je Währung = frühestes Datum − 7 Tage; U Ticker-Regel und Ausnahme; U Währung ohne Kurs → Protokoll, EUR-Werte NaN, nie Faktor 1 (A-10); U Umrechnung zum Berichtsdatum mit ffill, alle Kennzahlen (A-03).
- **Abnahme:** `fx_rates` und `fundamentals` gefüllt; Schrittfolge nach Q18h.
- **Risiken:** Verfügbarkeit der Regel-Ticker bei Yahoo [A, Q18h] → Testabruf bei Umsetzung.

### AP 07 – Vorverarbeitung, Indikatoren, Renditen · Größe M
- **Ziel:** `price_features` und `return_features` nach Zielschema, in EUR.
- **F-IDs:** F-04.01–F-04.03, F-05.01–F-05.03, F-06.01, F-06.02 · **Abh.:** 06
- **Ersetzte Altteile:** `FinanceAdapter._quote_converter`, `ForecastModeling.feature_engineering` (Indikatoren, Vola), `misc/utils.calculate_returns`, `pipeline/process_prices.clean_data`.
- **Dateien:** `sql/schema/` (`price_features`, `return_features` geändert), `core/indicators.py` (neu, Formeln aus `pipeline/process_prices.py` ohne DB), `pipeline/process_prices.py`.
- **DDL:** `price_features` − `price`, + OHLC/`adj_close`/`volume`, + `sma_opt_*`; `return_features` `return` → `daily_returns`. Neuaufbau nur der abgeleiteten Tabellen (Kap. 6.2).
- **Optimierungen:** Kandidat: Rohpreise und FX für alle Assets in einer Abfrage lesen statt je Asset; Nutzen gering (36 Assets), nur bei einfacher Umsetzung. Nachweis: gleiche Ergebnistabellen.
- **Tests:** U EUR-Umrechnung mit ffill, fehlender FX-Kurs → NaN; U Zeilen ohne Kurs nach `quote_id` verworfen und gezählt (Q18b); U EMA mit `span` (Q18c); U Kursspalte nach `quote_id` (E-07); R F-06.01 gegen `data/raw/stock_returns.csv` nur auf Tagen ohne Lücke in t und t−1 (A-06); R RSI/MACD/ATR/OBV/Vola gegen `data/processed/model_data.pkl` nach der Vorlaufphase, OBV über Tagesdifferenzen, MACD mit Toleranz (A-04, H-02).
- **Abnahme:** Datenpipeline vollständig bis `process_prices` in EUR.
- **Risiken:** Referenzdaten sind fast nur EUR-Assets (H-01): FX-Pfad nur synthetisch geprüft.

### AP 08 – Kennzahlenmodul · Größe S
- **Ziel:** alle Kennzahlen an genau einer Stelle (Q2c, Q7c).
- **F-IDs:** F-06.03–F-06.07, F-08.03 · **Abh.:** 07
- **Ersetzte Altteile:** `misc/utils.calc_total_return`, `calc_annualized_mean_return`, `calc_annualized_vola`, `cumulate_returns`.
- **Dateien:** `core/metrics.py`.
- **Optimierungen:** Funktionen arbeiten spaltenweise auf DataFrames (ein Aufruf für alle Assets statt Schleife je Asset wie `core/dashboard_adapter.py:66-73`); `cumulate_returns` als `exp(cumsum)` über alle Spalten statt Schleife je Spalte (`misc/utils.py:55-73`). Nachweis: gleiche Werte wie die Einzelberechnung (exakt bzw. 1e-12).
- **Tests:** U jede Formel an Handbeispielen; U Vola = std · sqrt(252) (A-01), Sharpe mit `risk_free_rate`; U Korrelation paarweise über NaN; U RMSE/MAE/MAPE vektorisiert; R Gesamt- und ann. Rendite gegen die Altformeln auf denselben Eingangsdaten.
- **Abnahme:** keine Kennzahlenformel mehr außerhalb von `core/metrics.py` im neuen Code.
- **Risiken:** gering.

### AP 09 – MA-Strategie · Größe M
- **Ziel:** Strategie-Modul und Pipeline-Schritt nach Q4, Q18d, Q18g.
- **F-IDs:** F-05.04–F-05.06 · **Abh.:** 07, 08
- **Ersetzte Altteile:** `DataAnalysis.vectorized_backtesting`, `ma_optimization`, `get_moving_averages`, `concat_dict_to_df`, Skriptteil `__main__`; `misc/utils.ts_train_test_split`.
- **Dateien:** `core/strategy.py`, `pipeline/optimize_ma_strategy.py`, `sql/schema/` (`ma_strategy`), `db/repositories/ma_strategy.py`.
- **Optimierungen:** Grid vektorisiert: alle gleitenden Durchschnitte des Grids einmal berechnen und Positionen sowie Strategierenditen aller 121 Kombinationen als Matrix bewerten statt 121 Einzel-Backtests mit DataFrame-Aufbau (`main:DataAnalysis.py:118-161`). Nachweis: Ergebnis je Kombination gleich dem Einzel-Backtest (Toleranz 1e-12), gleiches Optimum.
- **Tests:** R F-05.04 je Kombination gegen die eingefrorene Altfunktion (Kap. 6.3) auf Referenzkursen; R F-05.05 gegen einen Nachbau mit gemeinsamem Fenster (A-09); U zu kurze Reihe → übersprungen, protokolliert, keine Zeile (A-07); U `use_ma_training` mit `ma_train_ratio`; I `ma_strategy` je Asset überschrieben, `sma_opt_*` gesetzt bzw. NULL; Benchmark ausgenommen.
- **Abnahme:** Datenpipeline vollständig (alle Schritte aus F-X.03).
- **Risiken:** gering.

### AP 10 – ML-Kern und Modellkonfigurationen · Größe L
- **Ziel:** `OneStepLSTM` nach den Korrekturen aus Q19; Konfigurationen aus `parameter.json`.
- **F-IDs:** F-07.01–F-07.06, F-07.08, F-09.01 · **Abh.:** 07
- **Ersetzte Altteile:** `ForecastModeling.merge_features`, `data_cleaning`, `filter_model_featuers`, `get_feature_scaler`; angepasst `core/base_model.py`, `OneStepLSTM.preprocess_data`/`build_model`/`train`/`_create_sequences`/`predict`/`_predict`, `misc/utils.get_log_path`.
- **Dateien:** `core/model_configs.py`, `core/base_model.py`, `core/models.py`, `sql/schema/` (`model_configs`), `db/repositories/model_configs.py`, Lesefunktion der Modelldaten in `db/repositories/prices.py`.
- **Schnittstellen:** `build_configs(settings) -> list[ConfigDefinition]` (Standardwerte zusammengeführt, normalisiert, Fingerabdruck); `ModelConfigRepository.sync(asset_id, definitions)` (neu anlegen, unverändert lassen, entfernte bzw. geänderte deaktivieren); `OneStepLSTM(config).fit(data, mode='evaluation'|'full')`, `.predict(context, horizon) -> DataFrame[horizon_step, target_date, value]`.
- **Optimierungen:** `_create_sequences` über `numpy.lib.stride_tricks.sliding_window_view` statt Python-Schleife (Nachweis: identische Arrays); rekursive Prognose über `model(x, training=False)` statt `model.predict` je Schritt (Nachweis: Prognosewerte gleich innerhalb 1e-6).
- **Tests:** U Zusammenführen der Standardwerte, Fingerabdruck stabil bzw. geändert, entfernt → inaktiv, `prediction_days` je Konfiguration abgelehnt (Q19h); U ein Scaler je Spalte, Fit nur auf Train bzw. allen Daten (A-16); U Zielwert aus der benannten Spalte unabhängig von der Reihenfolge (A-11); U Schichtparameter gleich der Konfiguration, ungültige Konfiguration abgelehnt (A-17); U gleicher Seed → gleiche Startgewichte (Q19g); U Mindesthistorie → übersprungen (Q19i); U `target_date` Werktag, `horizon_step` fortlaufend (A-18); R Modelldaten gegen `model_data.pkl` nach der Vorlaufphase (H-02); I (slow) kurzes Training auf synthetischen Daten mit festem Seed, RMSE innerhalb Toleranz.
- **Abnahme:** Training und Prognose für ein Asset im Test lauffähig; Seed-Standardwert festgelegt und dokumentiert.
- **Risiken:** Nichtdeterminismus von TensorFlow (Toleranzen, Q19g); Laufzeit der ML-Tests (Marker `slow`).

### AP 11a – Bewertung, Versionen, Auswahl, Forecast-Pipeline · Größe L
- **Ziel:** vollständiger Ablauf „Forecast/Refit“ nach Q5, Q19 und Q20k als eigener Einstiegspunkt (ohne Tuning, Aufbewahrung und Wartung).
- **F-IDs:** F-07.09, F-07.10 (ohne `--tune`), F-08.01, F-08.02, F-08.05, F-09.02–F-09.07, F-09.09, F-09.10 · **Abh.:** 08, 10
- **Ersetzte Altteile:** `ForecastModeling.model_building`, `model_backtesting`, Skriptteil `__main__` (fachlich; Dateien bleiben bis AP 16); `OneStepLSTM.evaluate`, `_new_data_check`, `_refit_model`; `misc/utils.get_best_modelid`; `FileAdapter.save_model`/`load_model`; Parameter `use_model_training`; Ordner `models/` (Altmodelle, manuell gelöscht, M6).
- **Dateien:** `sql/schema/` (`model_versions`, `forecasts`, Index), `sql/dashboard/` (`v_active_model`, `v_latest_future_forecast`, `v_forecast_backtest`), `db/repositories/model_versions.py`, `db/repositories/forecasts.py`, `pipeline/forecast/refit.py`, `run_forecast_pipeline.py`, `core/models.py` (Holdout-Bewertung, Artefakte), `requirements.txt` (`joblib`).
- **Entscheidungen:** M1 aktueller Datenstand = letzter Tag des Modellframes der Konfiguration, Kandidaten mit gleichem `eval_end`; M2 Vorgänger = vorherige Version gleicher Konfiguration und Art, vorhandener Full-Fit wiederverwendet, fehlende `future`-Prognose aus Artefakten nachgeholt; M3 Artefakte `models/<TICKER>/<UTC-Stempel>_c<config_id>/`, Versionszeile, Holdout-Prognose und Artefakte gemeinsam (Ordner bei Fehler entfernt); M4 neuester Datenlauf muss `success` sein; M5 Gleichstand → kleinste `version_id`, höchstens eine aktive Version je Asset (immer Full-Fit); M6 `models/` löscht der Nutzer vor dem ersten Lauf; M7 Deaktivierung (F-09.09) immer für alle Assets.
- **Optimierungen:** Auswahl per SQL statt Laden aller Pickles (Q7c); kein Neutraining ohne Bedarf; idempotente Prognosen (`ON CONFLICT DO NOTHING`).
- **Tests:** U „perfekter“ Prognostiker → RMSE ≈ 0 (A-15, float32-Toleranz); U Bedarfsprüfung (Q19i); U/I Auswahl per SQL gegen synthetische Metadaten, nur gleicher Horizont, Gleichstand; I Refit erzeugt neue Zeile, Vorgänger unverändert (A-12); I Full-Fit: `data_end` = letzter Datentag, Kennzahlen übernommen (A-13); I zweiter Lauf schreibt nichts (Q20k); I `forecast_flag` entfernt → deaktiviert (F-09.09); I Backtest-View mit Feiertag (A-18); I ohne erfolgreichen Datenlauf → Abbruch; I Speichern/Laden, Nachholen der Prognose (M2); I Fehler → keine Zeile, kein Ordner (M3).
- **Abnahme:** `run_forecast_pipeline.py` erzeugt für die Prognose-Ticker Versionen, Holdout-Kennzahlen und `future`-Prognosen; zweiter Lauf schreibt nichts; Ordner `models/` vorher vom Nutzer gelöscht (Q6e, M6).
- **Risiken:** Laufzeit des Trainings mit Standardparametern (75 Epochen, 4 Schichten); Nichtdeterminismus (Q19g).

### AP 11b – Tuning, Aufbewahrung, Wartung · Größe M
- **Ziel:** Hyperparameter-Tuning als eigene Konfigurationsherkunft, Aufbewahrung der Artefakte, Holdout-Bewertung als Views, Wartungsbefehle.
- **F-IDs:** F-01.06, F-07.07, F-08.04, F-09.08 (+ `run_maintenance.py deactivate-tuned`, `run_forecast_pipeline.py --tune`/`--tune-all`) · **Abh.:** 11a
- **Ersetzte Altteile:** `OneStepLSTM.hyperparameter_tuning`/`_build_model_hp` (Import `keras_tuner`); `misc/utils.create_in_pred_fig`/`plot_to_image` (ersetzt durch Views, Q5c-Nachtrag); Parameter `use_hp_tuning`.
- **Dateien:** `pipeline/forecast/tuning.py`, `pipeline/forecast/retention.py`, `sql/dashboard/04_v_model_evaluations.sql`, `05_v_holdout_evaluation.sql`, `db/repositories/model_configs.py` (`insert_tuned`, `deactivate_tuned`), `db/repositories/model_versions.py` (Aufbewahrung), `db/repositories/assets.py` (`remove_asset`), `run_forecast_pipeline.py` (`--tune`, Schritt Aufbewahrung), `run_maintenance.py` (`remove-asset`, `deactivate-tuned`).
- **Entscheidungen (2026-12-19):** N1 Tuning auf Grundlage `forecast.defaults`, Hyperband wie `main` (`max_epochs` = `defaults.epochs`, `factor` 3), nur Train/Val, Netz über `OneStepLSTM.build_model`, Versuchsdateien temporär; N2 `--tune` ergänzt die Auswahl von `--ticker`; N3 Aufbewahrung löscht nur `model.keras`/`scalers.joblib` (Logs bleiben, Q5c), N je Asset über alle Versionen, immer für alle Assets; N4 bei N = 3 bleiben praktisch nur die Dateien des letzten Laufs; N5 `remove-asset` bricht ab, solange der Ticker in der Konfiguration steht, löscht alle Asset-Tabellen in einer Transaktion und `models/<TICKER>/`, `fx_rates`/`pipeline_runs` bleiben; N6 `deactivate-tuned` schaltet nur die Konfiguration ab; N7 (geändert) Evaluationsgrafik als Views statt Bild, Darstellung in AP 15 (Q5c-Nachtrag); N8 (Zusatz) `--tune-all` für alle Prognose-Assets (Zusatz Q19e).
- **Optimierungen:** Tuning und Training nutzen denselben Netzaufbau (`build_model`) statt einer Kopie; keine Bilddateien im Pipelinelauf (Q5c-Nachtrag).
- **Tests:** U Suchraum (Aufbau und Werte über die Prüfregeln der Konfigurationen), Abbildung Kombination → Konfiguration, Auswahl der Assets (N2); I Aufbewahrung: Dateien der letzten N Versionen plus aktive, Logs bleiben, `artifacts_removed` gesetzt; I `remove-asset` mit Rückfrage, Abbruch bei Ticker in der Konfiguration, alle Tabellen mit `asset_id` erfasst; I `deactivate-tuned`; I Views der Holdout-Bewertung (Zielspalte `adj_close`/`close`, nur Bewertungsversionen, `is_selected`); I (slow) Tuning mit Mini-Suchraum erzeugt `origin = 'tuned'`, höchstens eine aktive je Asset, im selben Lauf trainiert; I (slow) RMSE aus `v_holdout_evaluation` = gespeicherter RMSE; I (slow) Aufbewahrung im Pipelinelauf.
- **Abnahme:** Tuning-Lauf für ein Asset; Aufbewahrung räumt alte Artefakte; Views liefern je Bewertungsversion die Holdout-Daten; `remove-asset` entfernt ein Asset vollständig.
- **Risiken:** Laufzeit des Tunings (Hyperband mit 75 Epochen etwa 70 Versuche je Asset; Marker `slow`, Mini-Suchraum in Tests).

### AP 12 – Dashboard-Grundgerüst · Größe M
- **Ziel:** Struktur, Auswahl, Regler, Styling und Cache für alle Sektionen.
- **F-IDs:** F-01.07, F-12.01–F-12.03, F-12.15, F-12.16, F-13.01, F-13.02 · **Abh.:** 02, 03, 07
- **Ersetzte Altteile:** `misc/utils.rename_dataframe`/`rename_dictionary`, `Visualization.py`, `dashboard/layout_data.load_active_assets`; angepasst `core/dashboard_adapter.py` (Altimporte, `lru_cache`, Filter `active_flag`), `dashboard/layout_data.load_slider_values` (→ `dashboard/components/sliders.py`), `PerformanceTableStyler`, `app.py`.
- **Dateien:** `app.py`, `dashboard/layout.py`, `dashboard/sections/` (Gerüst: `header.py`, `market.py`, `placeholders.py` für Portfolio/Technical/Backtesting bis AP 14/15), `dashboard/components/tables.py`, `sliders.py`, `dashboard/styles/table_styles.py`, `dashboard/figures.py`, `core/dashboard_adapter.py`, `db/repositories/pipeline_runs.py`, `sql/dashboard/` (`v_returns`, `v_latest_price`; `v_asset_names` entfällt, Entscheidung O5).
- **Entscheidungen (2026-12-20):** O1 Datenstand im Kopf als „Datenstand: TT.MM.JJJJ · Forecast: TT.MM.JJJJ“ (nur Datum, Ortszeit; **Nachtrag N1 2026-12-20:** mit Uhrzeit „TT.MM.JJJJ hh:mm“); O2 Market nutzt bereits Auswahl, Cache, Regler und Tabellenfabrik, Kennzahlen und Figuren-Umbau in AP 13; O3 Gerüst der übrigen Sektionen mit Reglern; O4 Cache je Asset mit `run_id`, Sperre gegen parallele Callbacks; O5 Anzeigename im Adapter statt View `v_asset_names`; O6 Styling-Mechanismus vollständig, Konfigurationseinträge der übrigen Tabellen in AP 13–15; O7 `create_app(settings)`, `app.run`.
- **Optimierungen:** keine über Q9/Q17i hinaus.
- **Tests:** U Cache: gleiche `run_id` → Treffer, neue `run_id` → einmal neu laden, laufende/fehlgeschlagene Läufe ändern nichts; U Anzeigename mit Ersatzregel und Leerzeichen; U gespeicherte Auswahl gegen vorhandene Assets abgeglichen, Benchmark nicht auswählbar; U Regler-Umrechnung mit `TZ` westlich von UTC (Q20f); U Styling: Stufen halboffen, 0 neutral, Heatbar proportional, Spalten aus `port_keys` (Q20e); M Gerüst.
- **Abnahme:** Dashboard startet mit Auswahl, Reglern und Cache; neuer Datenlauf ohne Neustart sichtbar; Datenstand im Kopf (F-12.16, entschieden O1).
- **Risiken:** gering.

### AP 13 – Market-Sektion · Größe S
- **Ziel:** Market-Sektion auf der neuen Grundlage; Ende der Einschränkung aus Regel 6.
- **F-IDs:** F-12.04–F-12.06 · **Abh.:** 08, 12
- **Ersetzte Altteile:** Inline-Kumulierung und Altkennzahlen in `core/dashboard_adapter.py`; `dashboard/callbacks.py` (→ `dashboard/sections/market.py`).
- **Dateien:** `dashboard/sections/market.py`, `dashboard/figures.py`, `core/dashboard_adapter.py`, `dashboard/styles/table_styles.py`, `dashboard/components/tables.py`.
- **Entscheidungen (2026-12-20):** T1 Kumulierung über `core.metrics` (Startwert 1000), `ffill` nur in der Figur, Beschriftung wie `main`; T2 Tabellen-id `stock_performance_table` wie `main` (Ergänzung des Nutzers: die Portfolio-Tabelle heißt in AP 14 `portfolio_performance_table`); T3 keine Benchmark in Market; T4 fehlende Kennzahl als „–“; T5 R-Test gegen Log-Renditen auf echten Handelstagen aus `features/daily_trading_data.pkl`; T6 Kennzahlen spaltenweise in einem Aufruf.
- **Optimierungen:** T6 (Nachweis der Gleichheit durch den R-Test, Toleranz 1e-12).
- **Tests:** U Daten der Sektion für eine Auswahl (ohne Benchmark, Schlüssel Ticker); R Performance-Tabelle gegen eine auf echten Handelstagen neu berechnete Referenz (A-01, A-06); M.
- **Abnahme:** Market-Sektion vollständig.
- **Risiken:** gering.

### AP 14 – Portfolio · Größe L
- **Ziel:** Portfolio-Modul und -Sektion nach Q20a–Q20d.
- **F-IDs:** F-10.01–F-10.08, F-11.01–F-11.05, F-12.07, F-12.08 · **Abh.:** 08, 11, 12
- **Ersetzte Altteile:** `core/portfolio_generator.py` (alle genutzten Funktionen), `PortfolioGenerator.get_equal_weights`, Schlüssel `equal` in `port_keys`; Portfolio-Teil von `Visualization.py`.
- **Dateien:** `core/portfolio.py`, `dashboard/sections/portfolio.py`, `dashboard/figures.py`, `core/dashboard_adapter.py`, `config/constant.json`.
- **Vorgabe aus AP 13 (T2, Nutzer 2026-12-20):** Die Performance-Tabelle der Portfolio-Sektion erhält die id `portfolio_performance_table` (in `main`: `performance_table`); Konfigurationseintrag in `TABLE_CONFIG` unter diesem Namen.
- **Entscheidungen (2026-12-20):** U1 erste Zeile des Reglerzeitraums verworfen wie `main`, vor der Fensterbestimmung nach Q20b; U2 Spaltennamen der Portfolio-Tabellen in `constant.json["dashboard"]`, `port_keys.equal` entfernt, Benchmark-Zeile/-Linie „Benchmark (<Anzeigename>)“; U3 Long-Positionen mit Kurs (EUR) und Kursdatum, Asset ohne Kurs mit „–“ und Hinweis; U4 Custom-Eingaben im Speicher der Seite mit Anzeigenamen, neue Bestandteile mit 0; U5 Hinweise gesammelt unter der Grafik; U6 Styling `portfolio_performance_table`, `weight_table`, `long_positions`; U7 zwei Schritte (Portfolio-Modul mit U/R-Tests, dann Adapter, Sektion, Styling), eine Abnahme.
- **Nachtrag nach der Abnahme (Nutzer 2026-12-20):** N2 Custom Weights mit höchstens 3 Nachkommastellen, Summe 1 bleibt bei der Rundung nach einer Umverteilung erhalten; N3 beim Wiederhinzufügen eines Bestandteils wird der zuletzt gültige Stand dieser Zusammensetzung vollständig wiederhergestellt (Variante b), das Entfernen bleibt wie `main`; N4 Validierungsmeldung nur bei gewähltem CUSTOM WEIGHTS (Typ-Checkliste oder Long Positions); N5 Eingabe, Warnung und Hinweis der Custom Weights in Prozent (Speicherung und Rechnung weiter als Anteil; Genauigkeit 0,1 %); N6 Gewichte in `weight_table` und `long_positions` mit einer Nachkommastelle in Prozent (nur Anzeige); N7 optimierte Gewichte vor der Verwendung auf 0,1 % gerundet (Summe 1), damit gleiche angezeigte Gewichte für alle Portfoliotypen gleiche Kennzahlen ergeben (ändert Q20d (d) „Rundung nur in der Anzeige“ für die optimierten Gewichte).
- **Optimierungen:** Kovarianzmatrix einmal je Optimierung statt in jedem Aufruf der Zielfunktion (`core/portfolio_generator.py:151-170`); Portfoliorendite als Matrixprodukt statt Schleife je Ticker (`:35-53`). Nachweis: gleiche Gewichte (Toleranz 1e-9 bzw. 0,001 nach A-25) und gleiche Renditen.
- **Tests:** U gemeinsames Fenster, NaN → 0 im Fenster, kein gemeinsamer Tag (A-23); R Gewichte Min-Varianz/Max-Sharpe gegen `main` für Auswahlen mit gleicher Historie, Toleranz 0,001 (A-19, A-25); U ungültige Custom-Summe, `success = false`, ungerundete Gewichte (A-25); U zukünftige Rendite: Schritt 1, ältere `as_of_date`, Asset ohne Prognose, keine Prognose, Reglerende vor dem Datenrand (A-24); R Stückzahlen gegen `portfolio_long_position.pkl` (A-08); U Custom-Umverteilung als reine Funktion gleich `main`; M leere Auswahl (A-20), drei Typen (A-22).
- **Abnahme:** Portfolio-Sektion vollständig.
- **Risiken:** Referenzgewichte aus `main` hängen an der Renditebasis mit Business-Day-Gitter (A-06); Vergleich nur für Auswahlen ohne Lücken bzw. mit dokumentierter Toleranz.

### AP 15 – Technical und Backtesting · Größe M
- **Ziel:** restliche Sektionen.
- **F-IDs:** F-12.09–F-12.14 · **Abh.:** 06, 09, 11, 12
- **Ersetzte Altteile:** Technical- und Backtesting-Teil von `main:core/dashboard_adapter.py` (Funktionen nur in `main`).
- **Dateien:** `dashboard/sections/technical.py`, `backtesting.py`, `dashboard/figures.py`, `core/dashboard_adapter.py`.
- **Optimierungen:** keine.
- **Zusatz aus AP 11b (Q5c-Nachtrag, F-08.04):** Grafik „Holdout: Ist gegen Prognose“ in der Backtesting-Sektion über `v_model_evaluations` und `v_holdout_evaluation`; **Auswahl aller verfügbaren Modelle** (Bewertungsversionen) je Asset, mehrere Versionen gemeinsam darstellbar, mit Kennzahlen (RMSE, MAE, MAPE), Konfiguration (Name, Herkunft, Parameter) und Kennzeichnung des aktiven Modells; Vorbelegung: aktives Modell.
- **Entscheidungen (Nutzer 2026-12-21, alle Empfehlungen übernommen):** V1 Technical-Asset aus der globalen Auswahl ohne Benchmark (`tick_dropdown_analysis`), gewähltes Asset bleibt, sonst das erste; V2 Kurs nach `quote_id` mit `sma_opt_*`, Renditen im Titel aus `daily_returns` im Reglerzeitraum über `core.metrics`, ohne MA-Ergebnis nur Kurs mit Hinweis; V3 MA-Strategie über `core.strategy.backtest` auf der gesamten Historie, Kumulierung ab 1, nur zugeschnitten, Outperformance in Prozent mit Optimierungszeitraum; V4 Histogramm über die gesamte Historie; V5 Fundamentaldaten aus `fundamentals` (EUR, FY), Checkliste aus `constant.json`, leere Daten und NULL-Werte mit Hinweis; V6 Stock-Infos über die neue View `v_latest_stock_info`, Checkliste aus `data.stock_infos`, Stichtag im Hover; V7 Backtesting-Asset aus der globalen Auswahl mit Bewertungsversionen oder Prognosen (`tick_dropdown_models`); V8 Holdout-Grafik mit Mehrfachauswahl aller Bewertungsversionen (`checklist_models`, ★ aktives Modell, vorbelegt), `validation_table` je gewählter Version, Parameter als Tooltip; V9 Out-of-Sample mit Mehrfachauswahl der Prognoseläufe (`forecast_runs`, vorbelegt: neuester Lauf mit Ist-Kursen), `forecast_backtest_table` mit RMSE/MAE/MAPE je Lauf und Horizont; V10 Ist-Spalte nach der Zielspalte der Konfiguration im Adapter, bestehende Views unverändert; V11 neue Spaltennamen in `constant.json`, Formate ohne Farbskala; V12 Module `technical.py`, `backtesting.py`, `placeholders.py` entfernt; V13 zwei Schritte, eine Abnahme.
- **Nachtrag nach der Prüfung (Nutzer 2026-12-21):** W1 Kennzahlen und Datum aus den Titeln der Kurs- und Strategiegrafik entfernt, Kennzahlen als Kennzahlenleiste über der jeweiligen Grafik (Strategie: Outperformance, Strategy Return, Market Return aus `ma_strategy` mit Unterzeile „Optimierungszeitraum …“, Q20i); W2 Strategiegrafik über denselben Zeitraum wie die Kursgrafik (gemeinsamer x-Bereich); W3 vor dem Strategiestart zeigt „Market Returns“ den Kurs relativ zum Tag vor der ersten Strategierendite (stetige Fortsetzung, Werte ab dem Start unverändert wie `main`), Hinweis zum Strategiestart; W4 Histogramm im Reglerzeitraum (ändert V4).
- **Tests:** U Strategie-Daten über die gesamte Historie, nur zugeschnitten, Outperformance mit Optimierungszeitraum (Q20i); U Asset ohne Optimierungsergebnis → nur Kurs; U Fundamentaldaten leer → Hinweis; U Stock-Infos neuester Wert je Asset; I Backtesting-Daten mit synthetischen Versionen: nur aktive Version, Horizont angezeigt (A-21); I Holdout-Grafik: alle Bewertungsversionen auswählbar, Vorbelegung aktives Modell; M.
- **Abnahme:** alle Sektionen vollständig.
- **Risiken:** gering.

### AP 16 – Altcode-Bereinigung · Größe M
- **Ziel:** Altteile aus FUNCTION_MATRIX Kap. 4 entfernen (F-X.09).
- **F-IDs:** F-02.03, F-04.04, F-07.11, F-08.06, F-09.11, F-10.09, F-11.06, F-X.09 · **Abh.:** alle
- **Ersetzte Altteile:** alle mit Verbleib „ersetzt“ oder „entfällt“, u. a. `GetAndProcessData.py`, `DataAnalysis.py`, `ForecastModeling.py`, `PortfolioConstruction.py`, `Visualization.py`, `RunPipeline.py`, `core/file_adapter.py`, `core/portfolio_generator.py`, `core/asset_adapter.py`, Altfunktionen in `misc/utils.py`, `MultiStepLSTM`/`ArimaModel`/`DummyModel`, ungenutzte Importe (`alpha_vantage`, `bs4`, `pmdarima`), leere Ordner unter `scripts/`, Import-Nebeneffekt in `core/logging_config.py`; `requirements.txt` bereinigt.
- **Vorgehen:** Abhängigkeitsprüfung (kein Import der Altteile im neuen Code) → Liste zur Freigabe → Löschung nur nach Freigabe (Q6e, Q14).
- **Tests:** vollständige Testsuite einschließlich `regression` und `slow` grün; beide Pipelines und Dashboard laufen.
- **Abnahme:** keine Altteile mehr; MIGRATION_REPORT.md vorbereitet.
- **Risiken:** übersehene Abhängigkeit → Abhängigkeitsprüfung per Suche und Testlauf.
- **Entscheidungen bei der Umsetzung (2026-12-21, Nutzer: X1–X5 übernommen):**
  - X1: `model_versions.evaluation_log_path` bleibt als ungenutzte Spalte (Kommentar in der DDL, Q5c). Kein Migrationsschritt, weil Historientabellen ihre Struktur nur per Migration ändern (Q20n) und die leere Spalte nicht stört.
  - X2: `db/connections.py` war ungenutzt und wird mitgelöscht.
  - X3: `tests/unit/test_no_legacy_code.py` sichert die Bereinigung ab (gelöschte Dateien fehlen, kein Import von Altmodulen oder entfernten Abhängigkeiten außerhalb von `tests/regression/legacy/`, `core.logging_config` ohne Import-Nebeneffekt).
  - X4: Der Nutzer deinstalliert die entfernten Pakete in `.venv` und führt die Tests danach aus; `matplotlib` darf für die Notebooks installiert bleiben. Korrektur 2026-12-22: `beautifulsoup4` bleibt installiert (Abhängigkeit von `yfinance`), steht aber als indirekte Abhängigkeit nicht in `requirements.txt`.
  - X5: `MIGRATION_REPORT.md` wird als Gerüst mit den belegten Fakten angelegt und in Phase 9 abgeschlossen.
  - `core/asset_adapter.py` gab es auf `013` nicht mehr (in AP 03 nach `db/repositories/assets.py` umgezogen); `misc/utils.py` behält nur `get_last_business_day` (genutzt von `core/finance_adapter.py`).

## 6. Übergreifende Themen

### 6.1 Ablauf je AP
1. Vor Beginn: Branch `013_FeatureIntegration`, `git status` sauber, relevanter Diff gesichtet (CLAUDE.md §6); Steckbrief und offene Fragen kurz bestätigen.
2. Umsetzung nur im Umfang des Steckbriefs; neue Optimierungskandidaten oder fachliche Fragen vorher nennen (Regel 8, Regel 1).
3. Tests nach Steckbrief; `pytest` grün (ohne `slow` nach jedem Schritt, mit `slow` am Ende des AP).
4. Abnahme gegen die echte lokale Datenbank nach Q20l (P-04): Claude übergibt die Abnahme-Checkliste des AP (Befehle, schreibgeschützte Prüfabfragen mit Sollergebnis, M-Prüfpunkte). Der Nutzer führt Läufe, Abfragen und M-Tests aus und meldet die Ergebnisse. Claude wertet sie aus und behebt Fehler. Claude greift selbst nie auf `db/data.db`, Yahoo oder FMP zu.
5. MIGRATION_STATUS.md fortschreiben (AP, F-IDs, ersetzte Altteile, Testergebnis, offene Punkte); Commit durch den Nutzer.

### 6.2 Schemaänderungen und Neuaufbau
- Neue Tabellen entstehen ohne Eingriff über `CREATE … IF NOT EXISTS`.
- Geänderte bestehende Tabellen (AP 03 `assets`, AP 07 `price_features`/`return_features`) werden neu aufgebaut.
- **E-10 Umfang des Neuaufbaus:** `run_maintenance.py reset-schema` erhält einen Umfang: `--derived` (nur abgeleitete Tabellen), `--raw` (Roh- und abgeleitete Tabellen; **`assets` bleibt**, Q20n), `--all` (alles, auch `assets` und Historie). Jeder Aufruf mit Rückfrage. Damit bleibt Historie (`stock_infos` ab AP 03, Modelltabellen ab AP 10/11) bei späteren Umbauten erhalten, und `asset_id` bleibt ihr stabiler Bezugspunkt. AP 03 benötigt einmalig `--all` (`assets` geändert; `stock_infos` entsteht erst in diesem AP; verloren gehen nur die Testläufe in `pipeline_runs`), AP 07 `--derived`.
- **Strukturänderungen an `assets` und Historientabellen (Q20n):** nie per Neuaufbau, sondern per Migrationsschritt, der die Zeilen samt IDs erhält (`ALTER TABLE … ADD/RENAME/DROP COLUMN` bzw. Umkopieren in einer Transaktion); als Unterbefehl von `run_maintenance.py` mit Rückfrage, mit Test auf der Test-DB und Sicherungskopie von `db/data.db` durch den Nutzer. Nach dem Plan ist nach AP 03 keine solche Änderung vorgesehen.
- Nach einem Neuaufbau lädt der nächste Datenlauf alles neu. Die Werte können wegen rückwirkend angepasster `adj_close` von früheren Ständen abweichen; Regressionstests stützen sich deshalb nie auf die Datenbank, sondern auf `data/` und `features/`.

### 6.3 Altcode bis AP 16 (in AP 16 entfernt)
- Altskripte bleiben unverändert im Arbeitsverzeichnis. Ab AP 01 sind sie wegen der neuen Konfiguration nicht mehr lauffähig; das schützt `data/` und `features/` zusätzlich vor dem Überschreiben.
- Tests importieren keinen Altcode. Wo ein R-Test die Logik aus `main` braucht und die Referenzdateien nicht genügen (F-05.04 je Kombination, Altformeln in AP 08), wird die reine Funktion als **eingefrorene Kopie** unter `tests/regression/legacy/` abgelegt, mit Quellverweis (`main` @ `d9fe228`, Datei und Zeilen). Diese Kopien bleiben nach AP 16 als Testreferenz erhalten.

### 6.4 Externe Dienste in Tests
- Unit- und Integrationstests rufen weder Yahoo noch FMP auf. `FinanceAdapter` wird durch eine gefälschte Implementierung mit festen Antworten ersetzt (Fixture).
- Prüfungen gegen die echten Dienste (z. B. `quoteType`, Regel-Ticker für FX) erfolgen einmalig bei der Umsetzung als Testabruf. Diesen führt der Nutzer aus (Q20l); Claude nennt den Befehl und wertet die Ausgabe aus. Das Ergebnis wird im Status dokumentiert.
- **Test-Ticker (Q20m, ab AP 01 für alle APs):** Tests prüfen nur 2–3 Ticker, nicht alle 36 der Referenzdaten. Festgelegt sind `4GLD.DE`, `GAGG.MI` und `LYP6.DE` als `TEST_TICKERS` in `tests/regression/reference.py`. Referenzdaten werden mit `load_reference()` geladen (prüft die Prüfsumme) und mit `select_tickers()` auf diese Ticker beschränkt. Gefälschte Daten in I-Tests verwenden dieselben Ticker.

### 6.5 Dokumentation
- MIGRATION_STATUS.md nach jedem AP (Abschnitt 4: AP, F-IDs, ersetzte Altteile, Status, Tests).
- Nach Freigabe dieses Plans: Spalte „AP“ der Matrix einmalig füllen.
- MIGRATION_REPORT.md nach AP 16 (CLAUDE.md §9).

### 6.6 Gesamtrisiken
| Risiko | Gegenmaßnahme |
|---|---|
| Änderungen der Schnittstellen von yfinance/FMP | Versionen festgeschrieben (AP 01); Abruf gekapselt in `core/finance_adapter.py`; Fehler je Asset ohne Abbruch |
| Nichtdeterminismus von TensorFlow | Seed je Konfiguration, Toleranzen, Marker `slow` (Q19g) |
| Referenzdaten verändert oder verloren | Prüfsummen-Manifest, Sicherungskopie durch den Nutzer (Q20h) |
| Umfang von AP 10/11 | Teilung nur nach Freigabe als Planänderung |
| Historie geht bei Umbau verloren | gestufter Neuaufbau (E-10), `--all` nur mit Rückfrage |

## 7. Offene Punkte

| ID | Thema | Befund [V] | Empfehlung | Betrifft |
|---|---|---|---|---|
| P-01 | ✅ entschieden → Q20j (Variante A, 2026-12-11) · Automatisch vergebene IDs und Portabilität (Q12) | Q12 verlangt, dass „beide Datenbanken die ID vergeben“, und verschiebt die DDL auf die Umsetzung. Es gibt keine gemeinsame DDL-Syntax: SQLite vergibt IDs über `INTEGER PRIMARY KEY`, Postgres braucht `GENERATED … AS IDENTITY` (in SQLite unbekannt). Betroffen: `assets`, `pipeline_runs`, `model_configs`, `model_versions`. Das Schema liegt heute als SQL-Dateien vor (`sql/schema/`). | (A) SQL-Dateien wie bisher mit `INTEGER PRIMARY KEY` (SQLite); die vier ID-Spalten werden in der Doku für den späteren Postgres-Wechsel als anzupassen markiert. Kein neues Muster, keine Mehrarbeit jetzt; Q12 sieht den Wechsel ohnehin als eigenes Vorhaben mit Neuaufbau. Alternativen: (B) Tabellen als SQLAlchemy-Metadaten statt SQL-Dateien (portabel, aber neues Muster, Views bleiben SQL); (C) zwei DDL-Sätze je Datenbank (doppelte Pflege). | Kap. 2, F-X.01 |
| P-02 | ✅ entschieden → Q20k (Variante A, 2026-12-11) · Primärschlüssel von `forecasts` und wiederholte Läufe (Q7, Q7a) | Q7 legt den PK (`version_id`, `as_of_date`, `target_date`) fest; Q7a verlangt, dass alle Läufe erhalten bleiben, „auch bei mehreren Läufen am selben Tag“. Läuft die Forecast-Pipeline ohne neue Daten erneut, ist die aktive Version unverändert (kein Refit, Q19i), und die Prognose hätte denselben Schlüssel → Konflikt. Bei gleicher Version und gleichen Daten ist die Prognose identisch (Netz und Scaler fest, `predict` ohne Zufall). Mit `--force-refit` entsteht eine neue Version, also ein neuer Schlüssel. | PK bleibt wie Q7. Existiert für (`version_id`, `as_of_date`) bereits eine Prognose, wird keine neue erzeugt (`ON CONFLICT DO NOTHING`, protokolliert). Begründung: Ein zweiter Eintrag wäre eine identische Kopie; „nichts wird überschrieben“ (Q7a) bleibt gewahrt. Alternative: `created_at` in den PK (speichert identische Duplikate; alle Abfragen müssen dann deduplizieren). | Kap. 2, F-07.09 |
| P-03 | ✅ entschieden → Q20i (Variante A, 2026-12-11) · Bezugszeitraum der MA-Strategie im Dashboard (Rückfrage zu F-05.06) | Optimierte Fenster sind gegenüber dem Dashboard statisch (`main` und Q4/Q4c). F-12.11 ließ offen, über welchen Zeitraum Position und kumulierte Renditen berechnet werden; `main` rechnet über die gesamte Historie und schneidet nur zu, die Outperformance gilt für den Optimierungszeitraum. | A: wie `main`; Outperformance mit Optimierungszeitraum beschriftet. Verworfen: B (Neubewertung im Reglerzeitraum), C (Neuoptimierung im Dashboard). | F-12.11, AP 15 |
| P-04 | ✅ entschieden → Q20l (Variante A, 2026-12-11; Claude: Tests und Abnahme-Checkliste, Nutzer: Läufe, Prüfabfragen und M-Tests) · Abnahme gegen die echte lokale Datenbank (CLAUDE.md §7) | Jedes AP hat als Abnahme „Datenpipeline läuft“ (Regel 6). Das schreibt in `db/data.db` und ruft Yahoo/FMP mit dem API-Key aus der `.env` auf. CLAUDE.md §7: kein Zugriff auf produktive Datenbanken oder Dienste ohne ausdrückliche Freigabe; `.env` wird von Claude nie gelesen (das Laden über `load_dotenv()` im Prozess ist davon zu unterscheiden). | (A) Der Nutzer führt die Abnahmeläufe selbst aus (`run_pipeline.py`, ab AP 11 `run_forecast_pipeline.py`, ggf. `run_maintenance.py`) und meldet das Ergebnis; Claude nennt je AP die Befehle und die zu prüfenden Punkte. Alternativen: (B) Claude führt die Läufe aus, mit Freigabe je Lauf; (C) Claude führt sie aus, mit einer einmaligen Freigabe für die Dauer der Migration (ausgenommen `reset-schema --all` und Löschungen). | Kap. 6.1, alle APs |
| P-05 | ✅ entschieden → Q20n (Variante A, 2026-12-12) · `reset-schema --raw` und `asset_id` der Historie (aus der Umsetzung von AP 03) | `--raw` löschte nach E-10 auch `assets`, behielt aber die Historientabellen; nach dem Neuaufbau werden IDs neu vergeben, Historie kann auf ein falsches Asset zeigen. | A: `--raw` lässt `assets` stehen; `assets` nur mit `--all`; Strukturänderungen per Migrationsschritt. Verworfen: B (Abbruch bei vorhandener Historie), C (Neuzuordnung über den Ticker). | Kap. 6.2, F-X.01 |
