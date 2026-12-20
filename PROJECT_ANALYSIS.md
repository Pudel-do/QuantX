# QuantX – Technische Bestandsaufnahme (PROJECT_ANALYSIS)

Stand: 2026-11-28 · Analysebasis: `main` @ `d9fe228`, `011_Database` @ `ecb3590`, `013_FeatureIntegration` @ `52edf7a`
Arbeitsweise: ausschließlich lesend (Code per `git show`, lokale SQLite-DB nur im Read-only-Modus). `.env` wurde nicht gelesen.

Legende für Aussagen:
- **[V]** verifiziert im Quellcode bzw. in der lokalen DB
- **[A]** Annahme / Schlussfolgerung, nicht zur Laufzeit geprüft
- **[O]** offene Frage, Klärung nötig

---

## 1. Git- und Branch-Situation

| Punkt | Befund |
|---|---|
| Aktueller Branch | `013_FeatureIntegration` [V] |
| Working Tree | clean; lokal 1 Commit vor `origin/013_FeatureIntegration` (`52edf7a`, Markdown-Dateien) [V] |
| Beziehung 013 ↔ 011 | `013_FeatureIntegration` = `011_Database` (`ecb3590`) + 1 Commit, der nur `CLAUDE.md`, `PROJECT_OVERVIEW.md` und leere Migrations-Dokumente hinzufügt. Der Code im Working Tree ist damit **identisch mit 011_Database**. [V] |
| Merge-Base main ↔ 011 | `698746a` („Set daily time range slider"). 011 hat 60 eigene Commits, `main` danach nur 2 (`7853941` fügt `db/data.db` + `.vscode/settings.json` hinzu, `d9fe228` ändert settings). [V] |
| Weitere Branches | `001_…` bis `010_…` (historische Feature-Branches), `origin/012_IntegrationBranch` (nur remote; reiner Vorgänger von `011_Database` ohne eigene Commits, wird nicht berücksichtigt, siehe Frage 15) [V] |

**Kernaussage:** Alle Legacy-Module (`DataAnalysis.py`, `ForecastModeling.py`, `GetAndProcessData.py`, `PortfolioConstruction.py`, `RunPipeline.py`, `Visualization.py`, `core/models.py`, `core/base_model.py`, `core/portfolio_generator.py`, `core/finance_adapter.py`, `core/file_adapter.py`, `misc/utils.py`, `config/exchange_rates.json`, `requirements.txt`) sind in `main` und `011_Database` **byte-identisch**. Der einzige inhaltlich ersetzte Legacy-Baustein ist `core/dashboard_adapter.py` (1441 → 134 Zeilen). [V] (`git diff --stat main 011_Database`)

Konsequenz: In 011 existieren die alte, dateibasierte Pipeline und die neue DB-Pipeline **parallel**. Die alte `Visualization.py` ist in 011 jedoch defekt, da sie den alten `DashboardAdapter(...)`-Konstruktor mit 14 Argumenten aufruft, den es in 011 nicht mehr gibt. [V]

---

## 2. Projektstruktur im Vergleich

| Pfad | main | 011_Database | Bemerkung |
|---|---|---|---|
| `RunPipeline.py` | ✔ Orchestrator (subprocess) | ✔ unverändert | Legacy |
| `run_pipeline.py` | – | ✔ neuer Orchestrator | DB-Pipeline |
| `GetAndProcessData.py`, `DataAnalysis.py`, `ForecastModeling.py`, `PortfolioConstruction.py`, `Visualization.py` | ✔ | ✔ identisch | Legacy-Stufen, dateibasiert |
| `app.py` | – | ✔ | neuer Dash-Einstiegspunkt |
| `core/finance_adapter.py` | ✔ | ✔ identisch | Yahoo Finance / FMP |
| `core/file_adapter.py` | ✔ | ✔ identisch | CSV/Pickle-Persistenz |
| `core/models.py`, `core/base_model.py` | ✔ | ✔ identisch | LSTM/ARIMA |
| `core/portfolio_generator.py` | ✔ | ✔ identisch | Optimierung |
| `core/dashboard_adapter.py` | ✔ 1441 Z. (Layout + Callbacks + Logik) | ✔ 134 Z. (nur Datenaufbereitung Market-Section) | komplett neu |
| `core/asset_adapter.py` | – | ✔ `AssetRepository` | Asset-Stammdaten |
| `db/engine.py`, `db/connections.py`, `db/init_tables.py` | – (nur `db/data.db` versioniert) | ✔ | SQLAlchemy-Engine, Schema-Init |
| `sql/schema/01–04_*.sql` | – | ✔ | DDL |
| `sql/dashboard/`, `sql/maintenance/` | – | lokal leer, nicht versioniert | referenziert in `init_tables.py` |
| `pipeline/ingest_assets.py`, `ingest_raw_prices.py`, `process_prices.py` | – | ✔ | neue ETL-Stufen |
| `misc/utils.py` | ✔ | ✔ identisch | Utilities, Kennzahlen, Model-IDs |
| `misc/schema_utils.py` | – | ✔ | `read_sql`, `write_sql`, Schema-Reset |
| `dashboard/layout.py`, `layout_data.py`, `callbacks.py`, `styles/table_styles.py`, `visuals/annotations.py` | – | ✔ | neue Frontend-Schichtung |
| `scripts/ingest`, `scripts/process` | – | nur leere `__init__.py` | Platzhalter |
| `config/constant.json` | ✔ | ✔ + Block `dashboard` | |
| `config/parameter.json` | gitignored | gitignored | lokal vorhanden, keine Secrets enthalten |
| Tests | **keine** | **keine** | keine `test*.py`, kein pytest in requirements [V] |

Lokal (gitignored) vorhanden: `data/raw/*`, `data/processed/*` (Legacy-Artefakte), `features/daily_trading_data.pkl`, `models/<TICKER>/{model,training_logs,evaluation_logs}` (pickled LSTM-Modelle für ~32 Ticker, u. a. MSFT mit 6 Modellen 2025-10 bis 2025-12), `notebooks/`, `db/data.db`. [V]

---

## 3. Konfiguration

### 3.1 `config/parameter.json` (lokal, gitignored) [V]
Steuert beide Branches. Relevante Gruppen:
- **Universum:** `ticker` (aktuell `NFLX`, `MSFT`), `benchmark_tick` (`IWDA.L`), `env` (`dev`)
- **Zeitraum:** `base_start` 2020-01-01, `base_end` 2026-02-20, `model_start`
- **Pipeline-Flags:** `get_data`, `use_ma_training`, `use_model_training`, `use_hp_tuning`
- **Portfolio:** `investment` (5000), `quote_id` (`ADJUSTED_CLOSE`)
- **Indikatoren:** `ma_short`/`ma_long` (40/120, nur 011), `sma_short`/`sma_long` (40/120, aktuell ungenutzt [V]), `rsi_window`, `macd_fast/slow`, `atr_window`, `vol_window`
- **Moving-Average-Backtest (main):** `ma_train_ratio`
- **LSTM:** `prediction_days` 90, `train_ratio`, `scaler`, `sequence_length`, `patience`, `epochs`, `refit_epochs`, `batch_size`, `dense_activation`, `n_layers`, `neurons`, `drop_rates`, `drop_rates_recurrent`, `target_col` (`QUOTE`), `feature_cols` (`RSI, ATR, OBV, MACD`), `model` (`OneStepLSTM`)
- **ARIMA:** `order_p/d/q`
- **Stock-Infos:** `stock_infos` (`trailingPE`, `forwardPE`)

### 3.2 `config/constant.json` [V]
- `datamodel`: Verzeichnis- und Dateinamen der Legacy-Persistenz (CSV/Pickle). Enthält auch Einträge für Artefakte, die im aktuellen Code nicht mehr erzeugt werden (`cum_*_returns_file`, `port_performance_file`, `long_position_file`, `port_types`).
- `fundamentals`: FMP-Endpunkte und 9 Kennzahlen (`revenue, ebitda, operatingIncome, totalAssets, retainedEarnings, totalLiabilities, accountsPayables, operatingCashFlow, netIncome`)
- `columns`: Großgeschriebene Spaltenkonstanten der Legacy-DataFrames
- `port_keys`: `MINIMUM VARIANCE`, `MAXIMUM SHARPE RATIO`, `CUSTOM WEIGHTS`, `EQUAL WEIGHTS`
- **nur 011:** `dashboard` – Anzeigenamen für die neue Market-Section

### 3.3 `config/exchange_rates.json` [V]
Basiswährung `EUR`; Mapping `USD → EUR=X`, `GBp → GBPEUR=X`.

### 3.4 Umgebungsvariablen [V]
- `API_KEY_FMP` (beide Branches, `core/finance_adapter.py`)
- `DB_TYPE`, `SQLITE_PATH`, `PG_*` (nur 011, `db/engine.py`)
- `load_dotenv()` wird **nur in `app.py`** aufgerufen. `run_pipeline.py` und alle Legacy-Skripte laden `.env` nicht selbst. [V] Funktioniert vermutlich nur, weil VS Code `.env` beim Debuggen automatisch lädt. [A]

### 3.5 Abhängigkeiten [V]
`requirements.txt` (UTF-16-kodiert, in beiden Branches identisch): u. a. dash 2.17.1, plotly 5.23.0, pandas 2.2.2, numpy 1.26.4, yfinance 0.2.61, tensorflow 2.17.0, keras 3.4.1, keras-tuner 1.4.7, scikit-learn 1.5.1, scipy 1.14.0, pmdarima 2.0.4, alpha_vantage, beautifulsoup4, mttkinter.
**Fehlend** in `requirements.txt`, aber in 011 genutzt und in `.venv` installiert: `SQLAlchemy` (2.0.45), `python-dotenv` (1.2.1). Python 3.12.4.
Ungenutzte Importe: `alpha_vantage`, `bs4` (`finance_adapter.py`), `mttkinter` (`ForecastModeling.py`). [V]

---

## 4. Branch `main` – Funktionale Referenz

### 4.1 Ablauf / Orchestrierung [V]
`RunPipeline.py` startet per `subprocess` nacheinander:
1. `GetAndProcessData.py` (nur wenn `get_data = true`)
2. `DataAnalysis.py`
3. `ForecastModeling.py`
4. `Visualization.py` (startet das Dashboard)

`PortfolioConstruction.py` ist **nicht** Teil der Pipeline und wäre in der aktuellen Form nicht lauffähig (Aufruf `get_future_returns(...)` ohne das Pflichtargument `model_data`, `PortfolioConstruction.py:46`). Die Portfolio-Logik liegt faktisch im Dashboard. [V]

Datenübergabe zwischen den Stufen ausschließlich über Dateien (`data/raw`, `data/processed`, `features`, `models`).

### 4.2 Datenbeschaffung – `GetAndProcessData.py` + `core/finance_adapter.py` [V]
| Funktion | Inhalt | Output |
|---|---|---|
| `get_merged_quotes` | Kurse (`quote_id`, Standard `ADJUSTED_CLOSE`) aller Ticker auf ein Business-Day-Gitter (`freq="B"`, `base_start`–`base_end`) gejoint | `data/raw/closing_quotes.csv` |
| `calculate_returns` | Log-Returns `ln(P_t/P_{t-1})` für Aktien und Benchmark | `data/raw/stock_returns.csv`, `benchmark_returns.csv` |
| `get_daily_stock_data` | OHLC + Adj Close + Volume je Ticker | `features/daily_trading_data.pkl` |
| `get_fundamentals` | FMP `income-statement`, `balance-sheet-statement`, `cash-flow-statement` (jährlich, da kein `period=quarter`), gefiltert auf 9 Kennzahlen, Duplikat-Spalten entfernt | `data/raw/fundamentals.pkl` |
| `get_stock_infos` | `yf.Ticker(t).info[...]` für `stock_infos` | `data/raw/stock_infos.csv` |

`FinanceAdapter`:
- `get_trade_data`: `yf.download(auto_adjust=False)`, anschließende **Währungsumrechnung nach EUR** über FX-Ticker (Join auf Kursindex, `ffill`), Volume bleibt unverändert.
- `get_last_quote`: aktueller bzw. letzter Business-Day-Kurs (für Long-Positionen im Dashboard).
- `get_company_name`: `shortName` → Anzeige-Mapping Ticker → Name.
- `_fundamental_converter`: rechnet `int`-Werte der FMP-Antwort mit dem FX-Kurs am Berichtsdatum in EUR um.

### 4.3 Technische Analyse – `DataAnalysis.py` [V]
- **SMA-Crossover-Strategie** (`vectorized_backtesting`): Position +1 wenn SMA1 > SMA2, sonst −1; Strategierendite = Position(t−1) × Log-Return(t).
- **Parameteroptimierung** (`ma_optimization`): Grid SMA1 ∈ {20, 24, …, 60}, SMA2 ∈ {180, 190, …, 280}; Auswahl nach max. `STRATEGY − MARKET` (Outperformance). Optional Train/Test-Split (`use_ma_training`, `ma_train_ratio`).
- Outputs: `data/processed/moving_averages.csv` (QUOTE, SMA1, SMA2, POSITION, CUM_RETURNS, CUM_STRATEGY, TICKER), `optimal_moving_averages.csv` (SMA1, SMA2, MARKET, STRATEGY, PERFORMANCE je Ticker), `fundamentals.csv` (long format mit TICKER-Spalte).

### 4.4 Forecasting – `ForecastModeling.py`, `core/models.py`, `core/base_model.py` [V]
**Datenaufbereitung**
1. `merge_features`: Schlusskurse (`QUOTE`) + Tageshandelsdaten.
2. `data_cleaning`: Filter `>= model_start`, `dropna`.
3. `feature_engineering`: RSI (rolling mean gain/loss), MACD (EMA fast − EMA slow, `span`), ATR (rolling mean True Range), OBV (kumuliert), Rolling-Volatilität der Log-Returns.
4. `filter_model_featuers`: Spaltenreihenfolge `feature_cols + [target_col]` → `[RSI, ATR, OBV, MACD, QUOTE]`.
5. Persistenz `data/processed/model_data.pkl` (ungefiltert).

**Modelle**
- `BaseModel` (ABC): Split (Testset = letzte `prediction_days + seq_length` Beobachtungen, Rest Train/Val nach `train_ratio`), spaltenweise Skalierung, Model-ID `"<YYYY-MM-DD HHMMSS>_<ModelName>"`.
- `OneStepLSTM` (produktiv genutzt): gestapelte LSTM-Layer nach `n_layers/neurons/drop_rates`, Dense-Output mit `n_features` Einheiten (multivariate Vorhersage aller Spalten), rekursive 1-Step-Prognose über `prediction_days`. Optional Hyperband-Tuning (keras-tuner). EarlyStopping auf `val_loss`, TensorBoard-Logs.
- `MultiStepLSTM`, `ArimaModel`: vorhanden, aber nicht in der Pipeline verwendet. `MultiStepLSTM` setzt fälschlich `model_name="OneStepLSTM"` (`core/models.py:485`).
- `DummyModel`: NaN-Prognose als Fallback.

**Evaluation (RMSE)** – `OneStepLSTM.evaluate`: rekursive Prognose ab Validierungsset über Testhorizont, inverse Skalierung, RMSE (gerundet 3 Stellen) → Attribut `model.rmse`; Plot als TensorBoard-Image in `models/<T>/evaluation_logs/<model_id>`.

**Persistenz / „Metadaten"** – Das komplette Modellobjekt (inkl. Keras-Modell, Scaler, Daten, Flags, `model_facts`-String, `rmse`) wird als Pickle unter `models/<T>/model/<model_id>.pkl` gespeichert. Es gibt **keine separate Metadatenablage**; Metadaten sind nur über das Objekt bzw. den Dateinamen zugänglich.

**Modellauswahl** – `misc/utils.get_best_modelid`: lädt alle Pickles eines Tickers und wählt je Modellklasse das Modell mit kleinstem `rmse`. (`get_latest_modelid` existiert, wird aber nicht genutzt.)

**Refitting** – `OneStepLSTM.predict(actual_data)`:
- `_new_data_check`: neue Daten, wenn `actual_data.index[-1] > self.data.index[-1]`.
- Dann `_refit_model`: Neuskalierung, `fit` mit `refit_epochs` auf Train/Val, `refit_flag=True`, Deepcopy wird unter **derselben `model_id`** gespeichert (überschreibt das Pickle, `core/models.py:477`). RMSE wird nach Refit **nicht** neu berechnet; Refit-Zeitpunkt/-Anzahl werden nicht protokolliert.
- Refit wird implizit ausgelöst in `model_backtesting` und beim Dashboard-Start (`get_future_returns`).

**Backtesting** – `model_backtesting`: lädt aktuelle Kurse ab `model_start` bis heute, prognostiziert mit dem besten Modell und berechnet RMSE/MAE/MAPE auf der Überlappung Prognose ↔ Ist-Kurse. Eine Überlappung entsteht nur, wenn `base_end` in der Vergangenheit liegt (Modelldaten enden vor heute); sonst bricht die Schleife per `break` ab (`ForecastModeling.py:260`). [V] / Die Abhängigkeit vom gesetzten `base_end` ist vermutlich gewollt, aber nicht dokumentiert. [A]
Outputs: `model_backtesting.pkl`, `model_validation.pkl`, `model_list.pkl`.

### 4.5 Portfolio – `core/portfolio_generator.py` [V]
- Optimierung mit `scipy.optimize.minimize(method="SLSQP")`, Long-only (`bounds (0,1)`), Summe = 1, Startwert Gleichgewichtung.
- **Max Sharpe:** minimiert −(ann. Mean Return / ann. Vola), risikofreier Zins = 0.
- **Min Variance:** minimiert `sqrt(wᵀ Σ·252 w)`.
- **Equal Weights**, **Custom Weights** (aus Dashboard).
- `get_actual_invest`: ganzzahlige Stückzahlen `floor(investment·w / Kurs)` → tatsächliche Gewichte und investierter Betrag (Long-Positionen).
- `get_portfolio_performance`: Total Return, ann. Mean Return, ann. Vola, Sharpe, Korrelation zur Benchmark.

Kennzahlen in `misc/utils.py`: `calc_total_return = exp(Σr) − 1`, `calc_annualized_mean_return = mean·252`, `calc_annualized_vola = sqrt(std·252)` (siehe Befund 9.1), `cumulate_returns = exp(cumsum)·1000`.

### 4.6 Dashboard – `Visualization.py` + `core/dashboard_adapter.py` [V]
`Visualization.py` lädt alle Artefakte aus Dateien, holt Firmennamen und aktuelle Kurse live von Yahoo und instanziiert `DashboardAdapter(...)` (Layout, Callbacks und Berechnungen in einer Klasse; Ticker werden per `rename_*` durch Firmennamen ersetzt).

| Sektion | Komponenten | Inhalt |
|---|---|---|
| Market Analysis | `time_range_slider_returns`, `cumulated_stock_returns`, `stock_performance_table`, `corr_heatmap` | kumulierte Renditen, Performance-Tabelle (Total/Ann. Return, Vola), Korrelationsmatrix |
| Portfolio Analysis | `weight_filter` (Optimal/Actual), `portfolio_constituents`, dynamische `weight_input`s, `custom_weights_store`, `portfolio_checklist`, `time_range_slider_port`, `portfolio_performances`, `performance_table`, `weight_table`, `portfolio_dropdown`, `long_positions` | historische + prognostizierte (gestrichelt) kumulierte Portfolio-Renditen inkl. Benchmark, Kennzahlen inkl. Sharpe/Benchmark-Korrelation, Gewichte je Portfoliotyp, Long-Positionen; Custom-Weights mit Umverteilung bei Entfernen von Titeln und Validierungsanzeige |
| Backtesting of Forecast Models | `tick_dropdown_models`, `checklist_models`, `quote_backtest_line`, `validation_table` | Prognose vs. Ist-Kurs, RMSE/MAE/MAPE |
| Technical Stock Analysis | `tick_dropdown_analysis`, `time_range_slider_quote`, `quote_ma_line`, `ma_performance_line`, `return_hist`, `checklist_fundamentals`, `fundamentals_bar`, `checklist_stock_infos`, `stock_infos_bar` | Kurs + optimierte SMAs, Strategie- vs. Marktperformance, Return-Histogramm, Fundamentaldaten, Stock-Infos (PE) |

Zukünftige Portfoliorenditen: `get_future_returns` lädt pro Ticker das beste Modell, prognostiziert (ggf. mit Refit) und bildet Log-Returns – **beim Registrieren der Callbacks**, also bei jedem Dashboard-Start.
Tabellen-Styling: zentrale Callback-Funktion mit divergierender Farbskala, Heatbars und Volatilitätsskala.

### 4.7 Persistenz-Inventar `main` [V]
| Artefakt | Format | Erzeuger | Verbraucher |
|---|---|---|---|
| `data/raw/closing_quotes` | CSV | GetAndProcessData | DataAnalysis, ForecastModeling |
| `data/raw/stock_returns`, `benchmark_returns` | CSV | GetAndProcessData | Visualization, (PortfolioConstruction) |
| `data/raw/stock_infos` | CSV | GetAndProcessData | Visualization |
| `data/raw/fundamentals` | Pickle (dict) | GetAndProcessData | DataAnalysis |
| `features/daily_trading_data` | Pickle (dict) | GetAndProcessData | ForecastModeling |
| `data/processed/moving_averages`, `optimal_moving_averages`, `fundamentals` | CSV | DataAnalysis | Visualization |
| `data/processed/model_data` | Pickle | ForecastModeling | Visualization |
| `data/processed/model_backtesting`, `model_validation`, `model_list` | Pickle | ForecastModeling | Visualization |
| `models/<T>/model/<id>.pkl` | Pickle | ForecastModeling, Refit | ForecastModeling, Dashboard |
| `models/<T>/training_logs`, `evaluation_logs` | TensorBoard | Modelle | manuell |
| `db/data.db` | SQLite | – (in `main` nur eingecheckt, von keinem `main`-Code genutzt) | – |

---

## 5. Branch `011_Database` – Technische Zielarchitektur

### 5.1 Schichten [V]
```
config/*.json, .env
      │
db/engine.py (SQLAlchemy-Engine, Singleton; sqlite | postgres)
db/connections.py (Context-Manager, aktuell ungenutzt)
misc/schema_utils.py (init_schema, drop_all_tables, read_sql, write_sql)
      │
core/asset_adapter.py (AssetRepository)      core/finance_adapter.py (unverändert)
      │                                              │
pipeline/ingest_assets.py → ingest_raw_prices.py → process_prices.py
      │   (orchestriert durch run_pipeline.py nach db/init_tables.py)
      ▼
SQLite db/data.db: assets, raw_prices, price_features, return_features
      │
core/dashboard_adapter.py (SQL-Abfragen, Pivot, Kennzahlen, Plotly-Figuren)
dashboard/layout_data.py (Slider-Konfiguration aus DB)
dashboard/layout.py · dashboard/callbacks.py · dashboard/styles · dashboard/visuals
      │
app.py (Dash-App, Callback-Registrierung)
```

### 5.2 Datenbankschema [V] (DDL in `sql/schema`, identisch mit lokaler DB)
| Tabelle | Schlüssel | Spalten | Lokaler Bestand |
|---|---|---|---|
| `assets` | `asset_id` PK, `ticker` UNIQUE | `name`, `long_name`, `short_name`, `currency`, `benchmark_flag` (def. false), `active_flag` (def. true) | 3 Zeilen: NFLX, MSFT (aktiv), IWDA.L (Benchmark) |
| `raw_prices` | (`asset_id`, `date`) PK, FK → assets | `high`, `low`, `open`, `close`, `adj_close`, `volume` | 5 218 Zeilen, 2020-01-02 – 2026-11-27 |
| `price_features` | (`asset_id`, `date`) PK, FK | `price`, `sma_short`, `sma_long`, `ema_short`, `ema_long`, `rsi`, `macd`, `atr`, `obv` | 5 218 |
| `return_features` | (`asset_id`, `date`) PK, FK | `return`, `return_vola` | 5 218 |

- `date` wird als TEXT `YYYY-MM-DD` gespeichert, Flags als INTEGER 0/1. [V]
- Keine Tabellen für Fundamentaldaten, Stock-Infos, Modellmetadaten, Prognosen, Backtests, Portfolio-Ergebnisse oder Dashboard-Cache. [V]
- Keine zusätzlichen Indizes außer den PK-/UNIQUE-Autoindizes. [V]

### 5.3 Pipeline [V]
`run_pipeline.py` → `run_step` mit Logging:
1. **`db/init_tables.run`**: führt SQL-Dateien aus `sql/schema` und `sql/dashboard` aus; bei `env == "dev"` vorher `drop_all_tables()` (vollständiger Reset bei jedem Lauf).
2. **`pipeline/ingest_assets.run`**: `AssetRepository.add_asset` für alle Ticker + Benchmark (Metadaten aus `yf.Ticker.info`: `longName`, `shortName`, `currency`; `name` = `longName`), danach `update_active_flag` (alle anderen inaktiv) und `update_benchmark_flag`.
3. **`pipeline/ingest_raw_prices.run`**: für alle Ticker in `assets` `FinanceAdapter.get_trade_data(base_start)` (EUR-konvertiert), Mapping Ticker → `asset_id`, `INSERT OR IGNORE`.
4. **`pipeline/process_prices.run`**: je `asset_id` Rohdaten lesen, `price = adj_close`, Features berechnen, `INSERT OR IGNORE` in `price_features` / `return_features`.
   - Price-Features: SMA short/long (`ma_short`/`ma_long`, fest, keine Optimierung), EMA short/long, RSI, MACD, ATR, OBV – Formeln für RSI/MACD/ATR/OBV wurden aus `ForecastModeling.feature_engineering` übernommen.
   - Return-Features: Log-Return, Rolling-Vola (`vol_window`).

### 5.4 Dashboard [V]
- `app.py`: `Dash(suppress_callback_exceptions=True)`, `create_layout()`, `register_market_callbacks(app, DashboardAdapter(), PerformanceTableStyler())`; Start in eigenem Thread + Browser.
- `dashboard/layout.py`: Market-Section (RangeSlider `return_slider` auf Unix-Timestamps mit Tagesschritt, `cum_returns`, `performance_annotation`, `performance_table`, `corr_heatmap`). `build_portfolio_section()` ist ein Stub (`pass`, liefert `None`).
- `dashboard/layout_data.py`: `load_slider_values` (Min/Max-Datum aus `return_features`, `lru_cache`). `load_active_assets` ist unfertig (falsches Keyword `sql=` statt `query=`, Rückgabe `None`) und wird nicht verwendet.
- `dashboard/callbacks.py`: ein Callback für die Market-Section, ein Styling-Callback.
- `core/dashboard_adapter.py`: `_load_pivot_returns(slider)` (SQL-Join `return_features` × `assets`, nur aktive Nicht-Benchmarks, Zeitraumfilter in SQL, Pivot auf `assets.name`, `lru_cache(maxsize=32)`), `build_cum_returns`, `build_return_peformance`, `build_corr_heatmap`, `slider_to_dates`.
- `dashboard/styles/table_styles.py`: `PerformanceTableStyler` (divergierend für Returns, Heatbar für Vola) – vereinfachte Neufassung der Main-Styles.
- `dashboard/visuals/annotations.py`: Zeitraum-Annotation (Plotly und Dash).

### 5.5 Erkennbare Architekturprinzipien in 011 [V]/[A]
- Datenzugriff über SQL statt Dateien; Zeitraumfilter wird in die DB verlagert.
- Asset-Stammdaten mit Flags statt Ticker-Listen in jeder Stufe.
- Trennung Layout / Callbacks / Datenaufbereitung / Styling.
- Caching im Prozess über `functools.lru_cache` (kein persistenter Dashboard-Cache).
- Vorbereitung für PostgreSQL in `db/engine.py`. `misc/schema_utils.drop_all_tables` ist jedoch SQLite-spezifisch (`sqlite_master`, `PRAGMA`). [V]

---

## 6. Datenflüsse im Vergleich

### 6.1 main
```
Yahoo/FMP ──GetAndProcessData──► CSV/PKL (raw, features)
                                  │
             DataAnalysis ────────┼──► CSV (moving_averages, optimal_ma, fundamentals)
             ForecastModeling ────┼──► PKL (model_data, models/*, backtest, validation, model_list)
                                  ▼
             Visualization ─► DashboardAdapter (+ Live-Yahoo: Namen, aktuelle Kurse,
                                               + Modell-Prognose/Refit beim Start)
```

### 6.2 011_Database
```
parameter.json ─► ingest_assets ─► assets
Yahoo ─► ingest_raw_prices ─► raw_prices
raw_prices ─► process_prices ─► price_features, return_features
return_features ⋈ assets ─► DashboardAdapter ─► Market-Section
```

### 6.3 Inhaltliche Unterschiede bei gleichartigen Größen
| Größe | main | 011 | Relevanz |
|---|---|---|---|
| Kalender | gemeinsames Business-Day-Gitter (`freq="B"`), NaN an Feiertagen | je Asset nur echte Handelstage; Pivot erzeugt NaN bei abweichenden Börsenkalendern | Kennzahlen/Korrelation können leicht abweichen [A] |
| Endedatum | `base_end` (oder letzter Business Day) | `base_end` wird ignoriert, Daten bis heute | Backtest-Logik aus main hängt von `base_end` ab |
| Return-Basis | `quote_id` (ADJUSTED_CLOSE), EUR | `adj_close`, EUR | gleich |
| Feature-Startpunkt | Features nach Filter `model_start` berechnet | Features über die gesamte Historie | nur Warm-up-Phase unterschiedlich |
| SMA | optimierte SMA1/SMA2 je Ticker (Grid) | feste `ma_short`/`ma_long` | Funktion „MA-Optimierung/Strategie" fehlt in 011 |
| EMA | – (nur in MACD mit `span`) | `ewm(PARAMETER[...])` → positional = `com`, nicht `span` | Semantik prüfen (Befund 9.6) |
| Rolling-Vola | Modell-Feature `RETURN_VOLATILITY` | `return_features.return_vola` | gleich definiert |
| Anzeige-Namen | `shortName` (live) | `assets.name` = `longName` | |
| Benchmark | separate Datei | `benchmark_flag` | |

---

## 7. Funktionsabdeckung (Kurzüberblick, Detail folgt in FUNCTION_MATRIX.md)

| # | Funktionsbereich (CLAUDE.md) | main | 011_Database |
|---|---|---|---|
| 1 | Asset-/Tickerverwaltung | Ticker-Liste in `parameter.json`, Namen live | ✔ `assets` + `AssetRepository` mit Flags |
| 2 | Yahoo-Finance-Abruf | ✔ inkl. FX-Umrechnung | ✔ (gleicher Adapter), Stock-Infos nur für Stammdaten |
| 3 | Historische Kursdaten speichern | CSV/PKL | ✔ `raw_prices` |
| 4 | Datenvorverarbeitung | Gitter-Join, `dropna`, Filter | teilweise (`clean_data` definiert, aber ungenutzt) |
| 5 | Technische Indikatoren, MAs | ✔ RSI/MACD/ATR/OBV/Vola + SMA-Optimierung + Strategie-Backtest | ✔ Indikatoren in `price_features`; **keine** SMA-Optimierung/Strategie |
| 6 | Returns & Kennzahlen | ✔ | ✔ Returns in DB; Kennzahlen im Dashboard-Adapter |
| — | Fundamentaldaten (FMP) | ✔ | ✘ |
| — | Stock-Infos (PE) | ✔ | ✘ |
| 7 | LSTM-Forecasting | ✔ | ✘ (Code vorhanden, nicht integriert) |
| 8 | RMSE-Evaluation | ✔ (Training + Backtest RMSE/MAE/MAPE) | ✘ |
| 9 | Modellmetadaten & Refit | im Pickle, Refit überschreibt Datei | ✘ (keine Tabelle) |
| 10 | Portfolio-Berechnung & -Optimierung | ✔ im Dashboard | ✘ (Generator vorhanden, nicht angebunden) |
| 11 | Actual/Optimized/Custom Weights | ✔ | ✘ |
| 12 | Dash-Dashboard | ✔ 4 Sektionen | ⚠ nur Market-Section |
| 13 | Caching & Refresh | Dateien als Cache, Neuberechnung bei Start | `lru_cache` in-process; kein DB-Cache; Refresh = Voll-Reset in `dev` |

---

## 8. Testabdeckung [V]
Keine automatisierten Tests in beiden Branches; `pytest` ist nicht in den Abhängigkeiten. Regressionstests gegen `main` müssen von Grund auf aufgebaut werden. Vorhandene Legacy-Artefakte (`data/processed/*.csv/pkl`, `models/*`) könnten als Referenzdaten dienen. [A]

---

## 9. Technische Befunde und Risiken

Alle Punkte sind im Code verifiziert [V]; die fachliche Auswirkung ist, wo vermerkt, eine Schlussfolgerung [A]. Es wurde nichts geändert.

### 9.1 Kennzahlen (beide Branches)
- `calc_annualized_vola` berechnet `sqrt(std · 252)` statt `std · sqrt(252)` (`misc/utils.py:200`). Betrifft Performance-Tabellen, Sharpe Ratio in Tabellen und Volatilitätsanzeigen. Die Optimierung (`_annualized_volatility`) ist korrekt. → Sharpe-Werte in den Tabellen sind damit nicht mit der Optimierungszielfunktion konsistent. [A]

### 9.2 LSTM-Zielspalte (beide Branches) – hohe Priorität
- Spaltenreihenfolge der Modelldaten ist `[RSI, ATR, OBV, MACD, QUOTE]` (`ForecastModeling.py:160`, Feature-Liste aus `parameter.json`).
- `_predict` entnimmt `prediction[0, 0]` (`core/models.py:310`), `evaluate` nutzt `y_test[:, 0]` (`core/models.py:227`) – also **Spalte 0 = RSI**, nicht `QUOTE`.
- Der `target_scaler` ist dasselbe Scaler-Objekt, das für alle Spalten nacheinander neu gefittet wird (`core/base_model.py:71-81`); er ist nur deshalb auf `QUOTE` gefittet, weil `QUOTE` zufällig die letzte Spalte ist.
- **[V] Empirisch bestätigt (2026-11-29)** mit `models/MSFT/test/check_lstm_target_column.py` (nur lesend, Modell-Pickles nachweislich unverändert) am Modell `2025-12-07 144016_OneStepLSTM` (Features `[RSI, ATR, OBV, QUOTE]`, Auswahl wie `get_best_modelid`):
  - `target_scaler` ist auf `QUOTE` gefittet (mean 286.49, std 90.67), Spalte 0 der skalierten Daten ist exakt der z-Score von RSI.
  - Das „Ziel“ in `evaluate()` (`y_test[:, 0]`) korreliert zu 1.000 mit RSI und nur zu 0.388 mit dem Kurs; Wertebereich 100–449 statt tatsächlich 421–472.
  - Testfenster (90 Tage): RMSE Spalte 0 gegen Ist-Kurs 155.8, RMSE der QUOTE-Spalte gegen Ist-Kurs 81.3.
  - Out-of-Sample (86 Tage nach Datenende 2025-12-31, Ist-Kurse aus `raw_prices`): RMSE Spalte 0 89.0, QUOTE-Spalte 36.2. Die Prognose aus Spalte 0 schwankt wie ein Oszillator (236 → 475 → 240).
  - Nur das Modell `2025-10-05 173812` (nur `[QUOTE]`) ist nicht betroffen, weil dort QUOTE an Index 0 steht.
  - Nebenbefunde: (a) Die `feature_cols` der gespeicherten MSFT-Modelle sind unterschiedlich (3 verschiedene Feature-Sets). (b) Das gespeicherte `rmse` (93.377) lässt sich nicht nachrechnen (132.0 mit Code-Logik), vermutlich weil ein späterer Refit die Gewichte verändert hat, ohne `rmse` zu aktualisieren (`refit_flag=True`, Datenende 2025-12-31, Datei zuletzt geändert am 28.01.2026). [A]

### 9.3 Modellverwaltung / Refit (beide Branches)
- Refit überschreibt das Pickle unter derselben `model_id`; keine Historie, kein Refit-Zeitstempel, RMSE nicht neu berechnet (`core/models.py:477`).
- `get_future_returns`: `get_best_modelid(...)[0]` wird ausgeführt, bevor auf `None` geprüft wird (`misc/utils.py:371/376`) → `TypeError`, falls kein Modell existiert; der `DummyModel`-Fallback greift nie.
- Prognose/Refit wird beim Dashboard-Start ausgeführt (lange Startzeit, Seiteneffekt: Dateien werden geschrieben).
- `MultiStepLSTM` verwendet den Namen `OneStepLSTM` (`core/models.py:485`) → Kollision bei der Modellauswahl, falls genutzt.
- Pickles enthalten Keras-Modelle; Kompatibilität bei Versionswechseln von TensorFlow/Keras ist ein Risiko. [A]

### 9.4 Datenbeschaffung (beide Branches)
- FX-Mapping `GBp → GBPEUR=X`: `GBp` sind Pence, der Kurs ist GBP→EUR → Faktor 100 zu hoch. [A] (betrifft z. B. `SGLD.L`, falls in GBp notiert)
- `get_trade_data` ruft pro Ticker zusätzlich `yf.Ticker(t).info` für die Währung ab (langsam), obwohl in 011 `assets.currency` vorliegt.
- `get_stock_infos` setzt bei einem `KeyError` das gesamte Ergebnis-DataFrame zurück (`GetAndProcessData.py:95`).
- `_fundamental_converter`: `converter` bleibt bei FX-Downloadfehler undefiniert; nur `int`-Werte werden umgerechnet.

### 9.5 Datenmodell 011
- `raw_prices` speichert bereits **EUR-konvertierte** Kurse, `assets.currency` enthält jedoch die Originalwährung (z. B. `USD`) → Semantik „raw" ist nicht roh; die Währung der gespeicherten Werte ist nicht dokumentiert.
- `price_features.price` dupliziert `raw_prices.adj_close` (Widerspruch zum Prinzip „keine Duplikate", ggf. bewusst für Join-freie Abfragen). [A]
- `assets.name` und `assets.long_name` sind identisch befüllt.
- Spaltenname `return` ist in vielen SQL-Dialekten reserviert (in SQLite funktionsfähig, in PostgreSQL problematisch). [A]

### 9.6 Pipeline 011
- `INSERT OR IGNORE` überall: bestehende Zeilen werden nie aktualisiert; ohne `dev`-Reset entstehen veraltete Feature-Werte, und neu berechnete Indikatoren werden nicht übernommen. Inkrementeller Abruf existiert nicht (immer ab `base_start`).
- In `env == "dev"` löscht `init_tables` bei jedem Lauf **alle** Tabellen.
- `ewm(PARAMETER["ma_short"])` übergibt den Wert als `com`, nicht `span` (`pipeline/process_prices.py:42-43`).
- `process_prices` verarbeitet alle `asset_id`s, auch inaktive; `clean_data` ist definiert, aber ungenutzt.
- `ingest_assets` mutiert die modulweite `PARAMETER["ticker"]`-Liste per `append` (`pipeline/ingest_assets.py:15`).
- `update_benchmark_flag` nutzt `LIKE` statt `=`.
- `init_tables` liest `"Parameter.json"` (Großschreibung, `db/init_tables.py:5`) → funktioniert nur auf case-insensitiven Dateisystemen.
- `sql/dashboard` wird erwartet, ist aber nicht versioniert (leeres lokales Verzeichnis) → auf frischem Checkout `FileNotFoundError`. [A]
- `run_pipeline.py` lädt `.env` nicht; `DB_TYPE` muss extern gesetzt sein.
- `misc/schema_utils` und `core/asset_adapter` nutzen `pd` nur über Star-Imports.

### 9.7 Dashboard 011
- Portfolio-Section ist ein Stub; Backtesting- und Technical-Stock-Section fehlen komplett.
- `lru_cache` auf Instanzmethode `_load_pivot_returns` (Cache ist an die Adapter-Instanz gebunden, wird nie invalidiert; nach Pipeline-Lauf ist ein Neustart nötig). `load_slider_values` wird einmalig beim Layout-Aufbau berechnet.
- Slider basiert auf `datetime.fromtimestamp` (lokale Zeitzone) → mögliche Datumsverschiebung um einen Tag bei Zeitzonenwechsel. [A]
- Performance- und Korrelationsberechnung liegen im `DashboardAdapter` (Business-Logik und Plotly-Figuren in derselben Klasse).
- Legacy-`Visualization.py` und `RunPipeline.py` sind in 011 nicht mehr lauffähig (Konstruktor-Inkompatibilität).

### 9.8 Repository-Hygiene
- `db/data.db` ist in `main` versioniert, in 011 per `.gitignore` ausgeschlossen.
- `requirements.txt` ist UTF-16-kodiert und unvollständig (SQLAlchemy, python-dotenv fehlen).
- `.claude/settings.json` ist in 011 gitignored, wurde aber im Commit `ecb3590` hinzugefügt (nicht weiter geprüft). [O]

---

## 10. Offene Fragen

1. ✅ **BEANTWORTET (2026-11-29) – LSTM-Zielspalte (9.2):** Ist bekannt bzw. beabsichtigt, dass Spalte 0 (RSI) prognostiziert wird? Soll die Migration das Verhalten 1:1 übernehmen (Regression) oder korrigieren?
   - **Prüfung:** Der Fehler ist empirisch bestätigt (siehe 9.2, Skript `models/MSFT/test/check_lstm_target_column.py`).
   - **Entscheidung:** In der Zielarchitektur wird die Zielspalte immer **bewusst gewählt** und nicht über die Spaltenposition bestimmt. Die Prognose bezieht sich **immer auf den Kurs**, nie auf eine Spalte aus `feature_cols`. Die Bezeichnung der Zielspalte wird in parameter.json definiert.
   - 🏛️ **Langfristige Auswirkung (Architektur/Datenmodell):** Die Modell-Metadaten müssen mindestens Zielspalte, Feature-Liste und -Reihenfolge, Scaler-Typ und Sequenzlänge speichern. Bestehende Modelle mit Features sind nicht mit dem Zielverhalten kompatibel (betrifft Frage 6). Regressionstests gegen `main` dürfen beim Prognosewert nicht auf Gleichheit prüfen.
2. ✅ **BEANTWORTET (2026-11-29) – Annualisierte Volatilität (9.1):** Korrigieren oder als Referenzverhalten beibehalten?
   - **Entscheidung:** Korrektur auf `std · sqrt(252)` in **einer einzigen gemeinsamen Funktion**, die Performance-Tabellen, Sharpe-Anzeige und Portfolio-Optimierung gleichermaßen nutzen. Das wird als bewusste Abweichung von `main` dokumentiert; der Regressionstest prüft gegen die korrigierte Formel.
   - **2a – Risikofreier Zins:** bleibt 0, wird aber als Parameter in `parameter.json` angelegt (z. B. `risk_free_rate: 0.0`) und wirkt in Sharpe-Anzeige und Optimierer gleichermaßen.
   - **2b – Annualisierte Rendite:** unverändert stetig/arithmetisch (`mean(log returns) · 252`), Total Return weiterhin `exp(Σr) − 1`.
   - **2c – Ort der Kennzahlen:** eigenes Modul für Finanzkennzahlen (z. B. `core/metrics.py`) mit Returns, Volatilität, Sharpe und Kumulierung sowie einer zentralen Konstante für die Handelstage (252). Dashboard-Adapter und `PortfolioGenerator` nutzen ausschließlich dieses Modul.
   - **Status:** nur festgehalten, für eine spätere Implementierung vorgesehen; noch nichts umgesetzt.
   - 🏛️ **Langfristige Auswirkung (Architektur):** Kennzahlen werden an genau einer Stelle definiert (2c). Das ist die Grundlage für später eventuell persistierte Kennzahlen bzw. den Dashboard-Cache und für einen neuen Konfigurationsparameter (2a).
3. ✅ **BEANTWORTET (2026-11-29) – Währungssemantik:** Sollen `raw_prices` Originalwährung speichern und FX-Kurse separat (z. B. eigene Tabelle) abgelegt werden, oder bleibt die EUR-Konvertierung beim Ingest?
   - **Entscheidung – Prinzip roh/verarbeitet:**
     - `raw_prices` speichert Kurse in **Originalwährung**, so wie Yahoo Finance sie liefert. `assets.currency` beschreibt diese Werte korrekt.
     - Neue Tabelle **`fx_rates`** (z. B. `currency`, `date`, `rate_to_base`, PK (`currency`, `date`)). Sie wird einmal je Währung geladen und von Preisen und Fundamentaldaten gemeinsam genutzt.
     - Die Umrechnung in die Basiswährung (EUR) erfolgt in der **Verarbeitung** (`process_prices`), nicht mehr im `FinanceAdapter` beim Abruf.
     - `price_features` ist die Tabelle der **verarbeiteten Preise** (EUR) samt Indikatoren. Eine dritte Preistabelle gibt es nicht.
   - **Fundamentaldaten (gleiches Prinzip):** Eine Rohtabelle in `reportedCurrency` (wie FMP liefert) und eine verarbeitete Tabelle in EUR, umgerechnet mit `fx_rates` zum Berichtsdatum. `fx_rates` muss bis zum ältesten Fundamentaldatum zurückreichen (ggf. vor `base_start`). **→ Präzisiert durch 18h:** Währungen und Startdatum je Währung aus Rohpreisen und Fundamentaldaten, Ticker-Regel. Konkrete Struktur siehe Frage 10.
   - **3a – Volume:** `raw_prices` behält `volume` als Rohwert. `price_features` erhält zusätzlich ein verarbeitetes `volume`. Das ist eine bewusste, dokumentierte Doppelung roh/verarbeitet, damit alle von Dashboard und Modellen benötigten Werte in `price_features` liegen.
   - **3b – Preisspalten in `price_features`:** `open`, `high`, `low`, `close`, `adj_close` in EUR; die bisherige Spalte `price` entfällt. Die Zielspalte für Prognose und Returns wird über `quote_id` bewusst gewählt (vgl. Frage 1).
   - **3c – FX-Lücken:** Fehlende Wechselkurse werden mit dem letzten verfügbaren Kurs fortgeschrieben (forward fill). `rate_to_base` = EUR je 1 Einheit Fremdwährung.
   - **Pence (GBp):** Der Faktor 0.01 wird vorerst ignoriert (bekanntes Thema, siehe 9.4).
   - **Status:** nur festgehalten, für eine spätere Implementierung vorgesehen; noch nichts umgesetzt.
   - 🏛️ **Langfristige Auswirkung (Datenmodell/Architektur, hoch):** Neue Tabelle `fx_rates`; Bedeutungswechsel von `raw_prices` zu Originalwährung; Schema-Änderung `price_features` (OHLC + adj_close + volume statt `price`); Verlagerung der FX-Logik vom `FinanceAdapter` in die Pipeline; zweistufiges Fundamentaldaten-Modell. `price_features` wird damit die zentrale Schnittstelle für Dashboard, Modelle und Portfolio. Eine spätere Umstellung würde ein vollständiges Neuladen der Rohdaten erfordern.
4. ✅ **BEANTWORTET (2026-11-29) – SMA-Strategie:** Soll die Grid-Optimierung (SMA1/SMA2) und der Strategie-Backtest aus `main` übernommen werden, oder ersetzen die festen `ma_short`/`ma_long` diese Funktion? Wohin gehören optimale Parameter (z. B. eigene Tabelle je Asset)?
   - **Fachlicher Zweck:** Die **optimierten SMAs** dienen in der Analyse dazu, eine Trading-Strategie abzuleiten (attraktive Kauf- und Verkaufszeitpunkte). Die **festen SMAs** dienen nur als Features für die LSTM-Modelle.
   - **Entscheidung – Alternative C (getrennte Spalten, getrennte Bedeutung):**
     - `price_features.sma_short` / `sma_long`: feste Fenster aus `ma_short`/`ma_long`, ausschließlich für LSTM-Features.
     - `price_features.sma_opt_short` / `sma_opt_long`: optimierte Fenster je Asset, für die Trading-Strategie.
     - Neue Tabelle **`ma_strategy`**: optimale Fenster, `market_return`, `strategy_return`, `outperformance`, `use_train`, `train_ratio`, Stichprobenzeitraum, `optimized_at`.
     - Position sowie kumulierte Strategie- und Marktrendite werden **nicht persistiert**, sondern bei Bedarf berechnet.
     - Grid (SMA1 20–60/Schritt 4, SMA2 180–280/Schritt 10) und Optimierungskriterium (max. Outperformance) wie in `main`; die Grid-Grenzen kommen in die Konfiguration.
   - **Begründung gegen optimierte SMAs als LSTM-Features:** Mit `use_ma_training = false` enthielten sie Wissen aus dem Test-/Validierungszeitraum (Look-ahead), und ihre Fenster können sich je Lauf ändern (instabile Feature-Definition). Ein späterer Vergleich bleibt möglich, indem man `sma_opt_*` in `feature_cols` aufnimmt; fair nur mit `use_ma_training = true`.
   - **Zuständigkeiten:**
     - Eigenes **Strategie-Modul** (z. B. `core/strategy.py`): reine Fachlogik (Grid-Optimierung, vektorisierter Backtest, Position, kumulierte Strategie-/Marktrendite), ohne DB-Zugriff.
     - **Pipeline-Schritt** (z. B. `pipeline/optimize_ma_strategy.py`, nach `process_prices`): ruft die Optimierung auf und persistiert `ma_strategy` und `sma_opt_*`.
     - **`core/dashboard_adapter.py`**: lädt aus der DB und nutzt das Strategie-Modul für Position und kumulierte Renditen; keine eigene Strategieberechnung.
   - **4a – EMAs:** `ema_short`/`ema_long` laufen weiterhin mit den festen Werten `ma_short`/`ma_long`.
   - **4b – Train/Test-Schalter:** `use_ma_training` bleibt erhalten, Default `false`.
   - **4c – Historisierung `ma_strategy`:** nur der aktuelle Stand; eine Zeile je Asset (PK `asset_id`), die bei jedem Lauf überschrieben wird, mit Zeitstempel `optimized_at`.
   - **Status:** nur festgehalten, für eine spätere Implementierung vorgesehen; noch nichts umgesetzt.
   - 🏛️ **Langfristige Auswirkung (Datenmodell/Architektur, mittel):** Neue Tabelle `ma_strategy`; zwei zusätzliche Spalten in `price_features`; neues Strategie-Modul und neuer Pipeline-Schritt. Dazu gilt als Grundsatz, dass LSTM-Features eine stabile, von Optimierungsläufen unabhängige Definition haben.
5. ✅ **BEANTWORTET (2026-11-29) – Modellartefakte:** Sollen Modelle weiterhin als Pickle im Dateisystem liegen (DB nur Metadaten + Pfad) oder im Keras-Format (`.keras`)? Sollen Refits als neue Version (neue Zeile) statt Überschreiben erfasst werden?
   - **Entscheidung – Speicherformat:** Keras-Netz im nativen Format `.keras`, Scaler separat (z. B. `joblib`), Ablage unter `models/<TICKER>/<model_id>/`. Die DB speichert Metadaten und Pfad; keine Modelle als BLOB in der DB.
   - **Entscheidung – Modell-Metadaten in der DB:** u. a. Asset, Modelltyp, Zielspalte, Feature-Liste und -Reihenfolge, Scaler-Typ, Sequenzlänge, Hyperparameter, `data_start`/`data_end`, `trained_at`, `rmse`, Dateipfad, Vorgängerversion. Die Aufteilung auf Konfiguration und Version steht in 5d.
   - **Entscheidung – Refit = neue Version:** neue Zeile mit Verweis auf die Vorgängerversion, neue Dateien, nach dem Refit **neu berechneter RMSE**. Bestehende Dateien werden nicht mehr überschrieben.
   - **5a – Refit-Zeitpunkt:** explizit in einem eigenen Pipeline-Schritt („Forecast/Refit“; **→ nach 19e** in `run_forecast_pipeline.py`). Er prüft auf neue Daten, refittet bei Bedarf, erstellt die Prognose und persistiert sie. Das Dashboard liest nur und trainiert nie.
   - **5b – Aufbewahrung:** Metadaten aller Versionen bleiben erhalten; Dateien werden für die letzten N Versionen je Asset (konfigurierbar, z. B. N = 3) plus das aktuell aktive Modell aufbewahrt.
   - **5c – TensorBoard-Logs:** bleiben erhalten; ihr Pfad wird in den Metadaten referenziert.
     - **Nachtrag (2026-12-19, Vorbereitung AP 11b) – Evaluationsgrafik aus der DB statt als Bild:** Die Grafik „Ist gegen Holdout-Prognose“ (F-08.04, `main`: `create_in_pred_fig`/`plot_to_image` als PNG in TensorBoard) wird nicht mehr als Datei erzeugt. Seit AP 11a stehen Holdout-Prognose (`forecasts`, `kind = 'holdout'`, `target_date` = Handelstag), Ist-Kurse (`price_features`), Kennzahlen (`model_versions`) und Parameter (`model_configs`) in der DB; ein Bild wäre eine starre Kopie (CLAUDE.md §4). Stattdessen: View `v_model_evaluations` (alle Bewertungsversionen je Asset mit Konfiguration, Kennzahlen, Kennzeichen des aktiven Modells) und View `v_holdout_evaluation` (Prognose ⋈ Ist-Kurs der Zielspalte je Version und Handelstag); die interaktive Darstellung entsteht im Dashboard (AP 15) mit **Auswahl aller verfügbaren Modelle** je Asset, damit die Holdout-Performance jeder Version gesehen und verglichen werden kann (Vorgabe Nutzer). TensorBoard-Logs des Trainings bleiben erhalten (`training_log_path`); `model_versions.evaluation_log_path` bleibt ungenutzt (Entscheidung über die Spalte in AP 16). Ist-Kurse in der View entsprechen dem aktuellen Datenstand (rückwirkend angepasste `adj_close` möglich). Verworfen: B (Skalare in TensorBoard), C (statische HTML/PNG je Version), D (PNG in TensorBoard wie `main`).
   - **Zielbild (Vorgabe):** Pro Ticker können mehrere Modelle mit unterschiedlichen Eigenschaften trainiert werden (z. B. Sequenzlänge, exogene Faktoren). Für die Prognose wird immer das Modell mit dem **geringsten RMSE** ausgewählt.
   - **Frage:** Wie wird sichergestellt, dass das Modell mit dem geringsten RMSE auch auf den aktuellsten Daten gefittet ist?
   - **Entscheidung – Konfiguration vs. Version:**
     - Eine **Konfiguration** beschreibt das Modell (Typ, Zielspalte, Features und Reihenfolge, Sequenzlänge, Hyperparameter, Scaler) und ändert sich beim Refit nie. Pro Ticker sind beliebig viele Konfigurationen möglich.
     - Eine **Version** ist ein konkreter Fit einer Konfiguration (Training oder Refit) mit `data_end`, `trained_at`, RMSE und Pfad.
     - Kandidaten für die Auswahl sind nur die **neuesten Versionen** je Konfiguration, und nur, wenn ihr `data_end` dem aktuellen Datenstand entspricht. Ältere Versionen dienen der Nachvollziehbarkeit und dem Rollback.
   - **Ablauf im Pipeline-Schritt „Forecast/Refit“ je Ticker:** (1) Refit aller aktiven Konfigurationen mit veraltetem `data_end` → neue Versionen; (2) Bewertung aller neuesten Versionen auf **demselben aktuellen Testfenster**; (3) Auswahl der Version mit minimalem RMSE, Markierung als aktiv mit Auswahlzeitpunkt; (4) Prognose mit dem aktiven Modell und Persistenz.
   - **5d – Speicherstruktur:** zwei Tabellen. `model_configs` (unveränderliche Definition je Asset) und `model_versions` (ein Fit je Zeile mit `config_id`, `parent_version_id`, `data_end`, `rmse`, Pfad, `is_active`). Ergänzt durch 7c: `mae`, `mape`, `eval_start`, `eval_end`, `eval_n_obs`, `evaluated_version_id`.
   - **5e – Gemeinsame Neubewertung:** Bei neuen Daten werden alle aktiven Konfigurationen eines Tickers refittet und auf demselben Fenster bewertet (fairer Vergleich; höherer Rechenaufwand wird bewusst in Kauf genommen).
   - **5f – Full-Fit:** zweistufig. Zuerst Bewertung mit zurückgehaltenem Testfenster (`prediction_days + seq_length`), daraus der RMSE für die Auswahl. Danach nur für das ausgewählte Modell ein zusätzlicher Fit auf **allen** Daten. Diese Version wird für die Prognose genutzt, übernimmt den RMSE der Bewertung und wird als „full fit“ gekennzeichnet. Hintergrund: Heute fließen die neuesten ~110 Tage nie ins Training ein.
   - **5g – Prognose je Asset steuerbar (ergänzt 2026-12-06):** Ob für ein Asset Modelle trainiert und Prognosen erstellt werden, wird ausdrücklich je Asset festgelegt (z. B. keine Prognose für ETFs).
     - **Ausgangslage [V]:** `assets` hat nur `benchmark_flag` und `active_flag` (`sql/schema/01_assets.sql`). `add_asset` übernimmt aus `yf.Ticker(...).info` nur `longName`, `shortName` und `currency` (`core/asset_adapter.py:25-31`). Die Benchmark ist bisher nur über eine feste Regel vom Training ausgenommen (6e).
     - **Entscheidung – Option A mit zusätzlichem `quote_type`:**
       - Neue Spalte **`assets.forecast_flag BOOLEAN NOT NULL DEFAULT false`**.
       - Gesteuert **ausschließlich über `parameter.json`**: eine Liste von Tickern (Name z. B. `forecast_ticker`, wird bei der Umsetzung festgelegt). Steht ein Ticker in der Liste, wird `forecast_flag = true` gesetzt, alle anderen erhalten `false`. Die Liste darf leer sein, dann wird für kein Asset ein Modell erstellt. Übertragen wird das Flag in `ingest_assets` nach demselben Muster wie `active_flag` (`AssetRepository.update_active_flag`).
       - Der Pipeline-Schritt „Forecast/Refit“ bearbeitet nur Assets mit `active_flag = true AND forecast_flag = true`. **→ Präzisiert durch 17:** `active_flag` entfällt; maßgeblich ist nur `forecast_flag = true`, unabhängig von der Auswahl im Dashboard. Die Benchmark-Ausnahme aus 6e ergibt sich damit aus dem Standardwert `false` und muss nicht mehr fest codiert werden.
       - Neue Spalte **`assets.quote_type`** (z. B. `EQUITY`, `ETF`) als reine Stammdaten, sofern Yahoo Finance sie automatisch liefert. Das Feld hat **zunächst keinen Einfluss** auf `forecast_flag`. [A] Yahoo liefert im Info-Dictionary vermutlich das Feld `quoteType`; das wird bei der Umsetzung geprüft. Fehlt der Wert, bleibt die Spalte `NULL`.
     - **Abschalten:** Wird ein Ticker aus der Liste entfernt, wird seine aktive Version deaktiviert (`model_versions.is_active = false`). Konfigurationen, Versionen, Modelldateien und Prognosen werden **nicht gelöscht** (Historientabellen, Frage 8). Bei erneuter Aufnahme in die Liste wählt der nächste Lauf von „Forecast/Refit“ wieder ein aktives Modell.
     - **Auswirkung auf das Portfolio:**
       - Die **Berechnung und Optimierung der Portfoliogewichte erfolgt ausschließlich auf historischen Renditen**. [V] Das entspricht `main`: `PortfolioGenerator(hist_rets)` liefert die Gewichte; die prognostizierten Renditen fließen nur in die Linie der zukünftigen Portfoliorendite ein (`main:core/dashboard_adapter.py`, ca. Zeilen 905–956).
       - Assets ohne Prognose bleiben im Portfolio. Ihre zukünftigen Renditen werden auf **NaN** gesetzt und gehen weder in die Darstellung noch in die Berechnung der zukünftigen Portfoliorendite ein.
       - **Offenes Detail für die Umsetzung:** `PortfolioGenerator.get_returns` summiert mit `sum(axis=1)` (überspringt NaN). Ein NaN-Asset trägt damit 0 bei, und sein Gewicht wird **nicht** auf die übrigen Assets umverteilt. Die zukünftige Portfoliorendite deckt dann nur den prognostizierten Anteil ab. Hat kein Asset eine Prognose, ergibt die Summe 0 statt NaN; in diesem Fall sollte keine Zukunftslinie angezeigt werden. Wie damit umgegangen wird (Anteil ausweisen oder umverteilen), wird bei der Umsetzung des Portfolio-Arbeitspakets entschieden. **→ Entschieden in 20c (C1):** Anteil ausweisen, keine Umverteilung; ohne jede Prognose keine Zukunftslinie.
     - **Dashboard:** Die Backtesting-Sektion (7b) bietet nur Assets mit vorhandenen Prognosen zur Auswahl an.
     - **Weitere Dokumentation:** In FUNCTION_MATRIX.md (Zeilen „Asset-/Tickerverwaltung“ und „LSTM-Forecasting“) und in MIGRATION_PLAN.md (Arbeitspaket `assets`-Schema/`ingest_assets` und Pipeline-Schritt „Forecast/Refit“) übernehmen.
     - 🏛️ **Langfristige Auswirkung (Datenmodell/Architektur, mittel):** Zwei neue Spalten in `assets`; neuer Parameter in `parameter.json`; das Flag bestimmt, welche Assets der Schritt „Forecast/Refit“ verarbeitet und welche Assets zukünftige Renditen haben. Damit ist festgelegt, dass die Portfoliooptimierung unabhängig von den Prognosen bleibt und zukünftige Renditen Lücken (NaN) haben dürfen.
   - **Status:** nur festgehalten, für eine spätere Implementierung vorgesehen; noch nichts umgesetzt.
   - 🏛️ **Langfristige Auswirkung (Datenmodell/Architektur, hoch):** Neue Tabellen `model_configs` und `model_versions` mit Versionskette und Aktiv-Kennzeichen; neues Speicherformat und neue Verzeichnisstruktur; Training, Refit, Bewertung, Auswahl und Prognose laufen entkoppelt vom Dashboard in einem eigenen Pipeline-Schritt. Die Rechenzeit der Pipeline wächst mit der Zahl der Konfigurationen je Ticker (5e) plus einem Full-Fit je Ticker (5f). Bestehende Pickles sind nicht direkt kompatibel (vgl. Frage 6).
6. ✅ **BEANTWORTET (2026-11-29) – Bestehende Modelle in `models/`:** Übernehmen (Metadaten-Backfill) oder neu trainieren?
   - **Entscheidung:** Kein bestehendes Modell wird übernommen. Der Ordner `models/` wird **gelöscht, ohne Archivierung**. Die Zielarchitektur startet mit neu trainierten Modellen über den Pipeline-Schritt „Forecast/Refit“ (Frage 5). Hier muss sichergestellt werden, dass ein neuer Ordner `models` automatisch erstellt wird, wenn er nicht vorhanden ist. 
   - **Begründung:** Modelle mit exogenen Features prognostizieren den RSI statt des Kurses (Frage 1), alle liegen im alten Pickle-Format vor (Frage 5), und die gespeicherten RMSE-Werte sind nach Refits unzuverlässig.
   - **6b – Prüfskript:** `models/MSFT/test/check_lstm_target_column.py` wird mitgelöscht; die Ergebnisse sind in Befund 9.2 dokumentiert.
   - **6c – Start-Konfigurationen:** `model_configs` wird neu aus `parameter.json` definiert, nicht aus den Altmodellen abgeleitet. **→ Ergänzt durch 19e:** zusätzlich Konfigurationen aus dem Tuning (`origin = 'tuned'`). Die in 9.2 dokumentierten Feature-Sets dienen höchstens als Anregung.
   - **6d – Referenzdaten:** `data/raw`, `data/processed` und `features/` (Ergebnisse von `main`) bleiben vorerst als Referenz für Regressionstests erhalten. Über ihre Löschung wird erst nach der Migration entschieden. Für LSTM-Prognosen sind sie wegen Frage 1 keine gültige Referenz.
   - **6e – Zeitpunkt und Umfang:** Gelöscht wird erst bei Umsetzung des zugehörigen Arbeitspakets und nur nach ausdrücklicher Freigabe. Neu trainiert wird nur für aktive Assets (`active_flag = true`, Benchmark ausgenommen). Präzisiert durch 5g: nur für Assets mit `active_flag = true AND forecast_flag = true`. Modelle für Ticker, die nicht mehr in `parameter.json` stehen, entfallen ersatzlos. **→ Präzisiert durch 17:** Neu trainiert wird für alle Assets mit `forecast_flag = true` (`active_flag` entfällt).
   - **Status:** nur festgehalten, für eine spätere Implementierung vorgesehen; noch nichts umgesetzt, nichts gelöscht.
   - 🏛️ **Langfristige Auswirkung (gering):** Kein Einfluss auf das Schema. Legt den leeren Startzustand von `model_configs`/`model_versions` fest und dass Regressionstests sich für Kennzahlen, SMA-Optimierung und Portfolio auf die Dateien aus `data/` stützen.
7. ✅ **BEANTWORTET (2026-12-05) – Backtesting-Konzept:** In main entsteht ein echter Out-of-Sample-Backtest nur über ein in der Vergangenheit liegendes `base_end`. Wie soll das in der DB-Architektur abgebildet werden (z. B. Prognosen mit Erstellungsdatum persistieren und später gegen Ist-Kurse validieren)?
   - **Ausgangslage:** Der Mechanismus aus `main` ist nicht übertragbar. 011 lädt immer bis heute, und nach 5f wird das ausgewählte Modell auf allen Daten gefittet. Prognose und Ist-Kurs überlappen daher nie.
   - **Entscheidung – persistierte Prognosen + Holdout (Alternative A):**
     - Neue Tabelle **`forecasts`**: `version_id` (FK → `model_versions`), `asset_id`, `kind`, `as_of_date` (letztes Datum der Trainingsdaten), `target_date`, `horizon_step`, `predicted_value`, `created_at`. PK (`version_id`, `as_of_date`, `target_date`).
     - **`kind`** mit `CHECK (kind IN ('holdout','future'))`:
       - `holdout`: Prognose über das zurückgehaltene Testfenster aus 5e/5f, je Konfiguration. Ist-Kurse sind sofort bekannt; dient der Modellauswahl.
       - `future`: produktive Prognose des aktiven Full-Fit-Modells über `prediction_days`. Ist-Kurse kommen erst nach und nach hinzu; daraus entsteht der echte Out-of-Sample-Backtest.
     - **Backtest = Join** `forecasts` ⋈ `price_features` (Ist-Kurs über `quote_id`) auf `target_date`.
     - Alternativen B (simulierter Walk-Forward über einen Stichtag) und C (nur Holdout) wurden verworfen. `kind` lässt eine spätere Erweiterung (z. B. `'walk_forward'`) ohne Schemaänderung zu.
   - **7a – Aufbewahrung:** **Alle** Prognoseläufe werden dauerhaft gespeichert, beide `kind`. Nichts wird überschrieben, auch nicht bei mehreren Läufen am selben Tag. **→ Präzisiert durch 20k:** je Version und `as_of_date` genau eine Prognose; eine Wiederholung ohne neue Daten erzeugt keine Kopie.
   - **7b – Modellvergleich im Dashboard:** Die Backtesting-Sektion zeigt **nur das jeweils aktive Modell**: Holdout der aktiven Version sowie die `future`-Prognosen, die zum jeweiligen Zeitpunkt aktiv waren. Holdout-Prognosen der übrigen Konfigurationen werden gespeichert, aber nicht angezeigt (nur zur Nachvollziehbarkeit der Auswahl). Abweichung von `main`, das alle Modelltypen nebeneinander zeigt. **→ Ergänzt durch 17:** Zur Auswahl stehen die Assets der globalen Dashboard-Auswahl, für die Prognosen vorhanden sind.
   - **7c – Kennzahlen (präzisiert 2026-12-06):** Es gibt zwei getrennte Bewertungen mit unterschiedlicher Speicherregel:
     - **Auswahl-Bewertung (Holdout) – persistiert:** Im Pipeline-Schritt „Forecast/Refit“ werden für jede Version **einmalig** RMSE, MAE und MAPE auf dem Holdout-Fenster (`kind='holdout'`) berechnet und in `model_versions` gespeichert: `rmse`, `mae`, `mape`, `eval_start`, `eval_end`, `eval_n_obs`. Die Werte sind unveränderlich, weil das Fenster und die Ist-Kurse bei der Bewertung feststehen.
       - **Der Holdout-RMSE ist das verbindliche Auswahlkriterium** für das aktive Modell bzw. Produktivmodell. Die Auswahl ist eine reine SQL-Abfrage (minimaler `rmse` unter den Kandidaten aus Frage 5) ohne Neuberechnung. Über `eval_start`/`eval_end` lässt sich prüfen, ob die Kandidaten auf demselben Fenster bewertet wurden und damit vergleichbar sind.
       - Die **Full-Fit-Version (5f)** übernimmt die Kennzahlen der bewerteten Version und verweist über `evaluated_version_id` auf sie. Damit bleibt nachvollziehbar, woher der RMSE stammt.
     - **Out-of-Sample-Backtest (`kind='future'`) – bei Bedarf berechnet, nicht gespeichert:** RMSE, MAE und MAPE der produktiven Prognose gegen die nach und nach eintreffenden Ist-Kurse. Die Werte ändern sich täglich und lassen sich jederzeit aus `forecasts` und den Ist-Kursen ableiten; eine Speicherung wäre redundant. Bedingung ist eine effiziente Integration:
       - Join und Filter (Asset, `kind`, aktive Version, nur Zeilen mit Ist-Kurs) laufen in **SQL**, nicht in pandas über die gesamte Tabelle.
       - Index auf `forecasts (asset_id, kind, target_date)` für den Join.
       - Caching im Dashboard-Adapter je Asset und Version (Detail siehe Frage 9).
     - **Gemeinsame Kennzahlenfunktion:** RMSE, MAE und MAPE werden vektorisiert in genau einer Funktion im Kennzahlenmodul berechnet (vgl. 2c, z. B. `core/metrics.py`). Die Pipeline nutzt sie für die persistierte Holdout-Bewertung, das Dashboard für den `future`-Backtest.
     - Verworfen: B (eigene Tabelle `model_evaluations`; zusätzlicher Join, und ein Out-of-Sample-RMSE existiert nur für das aktive Modell, taugt also nicht zum Vergleich zwischen Konfigurationen) und C (nur `rmse` ohne Fenster; Vergleichbarkeit nicht prüfbar).
     - 🏛️ **Langfristige Auswirkung (Datenmodell, mittel):** `model_versions` erhält Kennzahlen- und Fensterspalten sowie `evaluated_version_id`. Der Holdout-RMSE wird zum festen Auswahlkriterium für das Produktivmodell.
   - **Status:** nur festgehalten, für eine spätere Implementierung vorgesehen; noch nichts umgesetzt.
   - 🏛️ **Langfristige Auswirkung (Datenmodell/Architektur, mittel bis hoch):** Neue, dauerhaft wachsende Tabelle `forecasts` mit FK auf `model_versions`. Sie ist zugleich die Quelle der prognostizierten Portfoliorenditen; `get_future_returns` (Prognose beim Dashboard-Start) entfällt. Da Prognosen und Modellversionen nun eine nicht reproduzierbare Historie bilden, darf die Pipeline diese Tabellen **nicht mehr pauschal löschen** (betrifft Frage 8, Voll-Reset in `dev`). Wachstum: je Lauf und Ticker ca. `prediction_days` Future-Zeilen plus Holdout-Zeilen je Konfiguration.
8. ✅ **BEANTWORTET (2026-12-05) – Refresh-Strategie:** Inkrementelles Laden/Upsert gewünscht, oder bleibt der Voll-Reset im `dev`-Modus? Was ist im Nicht-`dev`-Betrieb vorgesehen?
   - **Ausgangslage [V]:** `init_tables` löscht bei `env == "dev"` alle Tabellen; Rohdaten werden immer ab `base_start` geladen; alle Schreibvorgänge nutzen `INSERT OR IGNORE` (keine Aktualisierung). Nach den Fragen 5–7 enthalten `model_configs`, `model_versions`, `forecasts` und `ma_strategy` Historie, die sich nicht wiederherstellen lässt. Yahoo passt `adj_close` bei Dividenden/Splits rückwirkend an.
   - **Entscheidung – Alternative B („Voll-Abruf + Upsert, Reset nur explizit“):** Die Tabellen werden in drei Arten mit je eigener Schreibregel eingeteilt:
     1. **Rohdaten** (`raw_prices`, `fx_rates`, Fundamentaldaten roh): je Asset komplette Historie ab `base_start` abrufen und per **Upsert** schreiben. Rückwirkende Anpassungen von `adj_close` werden so automatisch übernommen.
     2. **Abgeleitete Tabellen** (`price_features`, `return_features`, Fundamentaldaten in EUR): je Asset **vollständig neu berechnen** und in einer Transaktion ersetzen (Upsert bzw. Delete + Insert je Asset). Keine inkrementelle Berechnung (Vorlaufzeit der Indikatoren, geringe Datenmenge).
     3. **Historientabellen** (`model_configs`, `model_versions`, `forecasts`, `ma_strategy`; ergänzt durch 9 und 11: `pipeline_runs`, Stock-Infos): werden von der Pipeline **nie gelöscht**; `ma_strategy` wird je Asset überschrieben (4c).
     - **Schema-Reset:** nur noch über einen **expliziten Schalter** bzw. Wartungsbefehl, nicht mehr automatisch.
     - Verworfen: A (echt inkrementell, komplex wegen `adj_close`-Anpassungen und Indikator-Vorlauf) und C (Voll-Reset mit Ausnahmen, bleibt implizit).
   - **8a – `env`:** **entfällt** im Zielbild, da es nur eine lokale DB gibt. Der Parameter `env` in `parameter.json` und die Kopplung `RESET_SCHEMA = env == "dev"` in `db/init_tables.py` werden entfernt. (Die DB-Verbindungsvariablen `DB_TYPE`/`SQLITE_PATH` in `db/engine.py` sind davon getrennt; siehe Frage 12.)
   - **8b – Entfernte Ticker:** Asset wird **inaktiv gesetzt, Daten bleiben erhalten** (bei erneuter Aktivierung sofort verfügbar). Die Pipeline verarbeitet nur noch **aktive Assets und die Benchmark** (behebt Befund 9.6: `process_prices` verarbeitet heute auch inaktive Assets).
     - **→ Überholt durch 17 (2026-12-06):** `active_flag` entfällt. Die Pipeline verarbeitet bei jedem Lauf **alle Assets in `assets`**. Wird ein Ticker aus `parameter.json` entfernt, passiert nichts; entfernt wird ein Asset nur per explizitem Wartungsbefehl. Befund 9.6 ist damit **kein Fehler**, sondern gewolltes Verhalten.
   - **8c – Auslösung:** `run_pipeline.py` wird **zunächst manuell** gestartet. Keine Aufgabenplanung, keine Sperre gegen parallele Läufe vorgesehen.
   - **Upsert-Syntax (geklärt durch Frage 12):** `INSERT OR IGNORE` wird durch `INSERT … ON CONFLICT (…) DO UPDATE SET …` ersetzt; die Syntax ist in SQLite (≥ 3.24) und Postgres identisch.
   - **Status:** nur festgehalten, für eine spätere Implementierung vorgesehen; noch nichts umgesetzt.
   - 🏛️ **Langfristige Auswirkung (Datenmodell/Architektur, hoch):** Einteilung aller Tabellen in roh / abgeleitet / Historie mit festen Schreibregeln; Umstellung aller Pipeline-Schreibvorgänge auf Upsert bzw. Ersetzen je Asset; Wegfall von `env`; Reset nur noch explizit. Jeder Pipeline-Lauf ist idempotent. Das ist die Voraussetzung dafür, dass das Dashboard nach einem Lauf ohne Neustart konsistente Daten lesen kann (Frage 9).
9. ✅ **BEANTWORTET (2026-12-06) – Dashboard-Cache:** Was ist mit „Dashboard cache" konkret gemeint – SQL-Views/Tabellen in `sql/dashboard` (Verzeichnis existiert leer), vorberechnete Tabellen oder nur In-Process-Caching?
   - **Ausgangslage [V]:** `sql/dashboard/` und `sql/maintenance/` sind leer. Gecacht wird nur im Prozess über `functools.lru_cache` (`core/dashboard_adapter.py:95` auf der Instanzmethode `_load_pivot_returns`, `dashboard/layout_data.py`). Der Cache wird nie invalidiert; nach einem Pipeline-Lauf ist ein Neustart nötig. Die Datenmenge ist klein; viele Berechnungen hängen vom Slider-Zeitraum ab und lassen sich daher nicht sinnvoll vorab in Tabellen speichern.
   - **Entscheidung – A + B: SQL-Views plus Cache im Prozess, invalidiert über `pipeline_runs`:**
     - **Keine eigene Cache-Datenhaltung.** „Dashboard cache“ (CLAUDE.md §4) bedeutet im Zielbild: Views plus ein Cache im Prozess, der den Datenstand kennt.
     - **B – SQL-Views in `sql/dashboard/`:** Wiederkehrende, stabile Joins werden einmal als View definiert, z. B. Renditen mit Namen (**→ nach 17** ohne Filter auf Assets; die Auswahl kommt aus dem Dashboard), Backtest (`forecasts` ⋈ Ist-Kurse, vgl. 7c) und aktives Modell je Asset. Es werden keine Daten doppelt gespeichert, und der Dashboard-Adapter wird schlanker.
     - **A – Cache im Prozess:** im Dashboard-Adapter. Der Cache-Schlüssel enthält die `run_id` des letzten erfolgreichen Pipeline-Laufs, z. B. `(run_id, Asset, Slider-Zeitraum)`. Der `lru_cache` auf der Instanzmethode wird durch einen Cache auf Modulebene bzw. im Adapter mit festem Schlüssel ersetzt.
     - **Neue Tabelle `pipeline_runs`:** `run_id` (PK), `started_at`, `finished_at`, `status` mit `CHECK (status IN ('running','success','failed'))`. Sie speichert **keine Cache-Daten**, sondern nur eine Zeile pro Lauf. **→ Ergänzt durch 19e:** Spalte `pipeline` (`data` | `forecast`); der Cache wechselt nach jedem erfolgreichen Lauf beider Pipelines.
       - Die Pipeline schreibt beim Start eine Zeile mit `status = 'running'` und setzt am Ende `success` bzw. `failed` sowie `finished_at`.
       - Das Dashboard liest vor jedem Laden `SELECT MAX(run_id) FROM pipeline_runs WHERE status = 'success'`. Gleiche `run_id`: Treffer im Cache. Neue `run_id`: einmaliges Neuladen aus der DB, alte Einträge werden verworfen. Damit ist **kein Neustart** des Dashboards mehr nötig.
       - Laufende oder fehlgeschlagene Läufe ändern den Schlüssel nicht. Das Dashboard schaltet erst nach einem vollständig abgeschlossenen, konsistenten Lauf um (vgl. Frage 8).
     - **Bewusst in Kauf genommen:** Der Cache wird nicht gesperrt. Lädt das Dashboard während eines laufenden Pipeline-Laufs Daten, die noch nicht im Cache sind, kann es einen teilweise aktualisierten Stand sehen. Nach Abschluss des Laufs wird das automatisch korrigiert. Für lokale, manuelle Läufe (8c) ist das vertretbar.
     - **Keine vorberechneten Cache-Tabellen auf Vorrat (C verworfen).** Teure, vom Slider unabhängige Ergebnisse persistiert die Pipeline ohnehin fachlich (`forecasts`, Holdout-Kennzahlen in `model_versions`, `ma_strategy`). Weitere vorberechnete Tabellen nur, wenn eine Messung zeigt, dass sie nötig sind.
     - Ebenfalls verworfen: D (externer Cache wie `flask-caching`/Redis oder `dcc.Store`; neue Abhängigkeit, bei der Datenmenge nicht nötig) sowie für die Invalidierung der Button „Daten neu laden“ (manuell), ein Cache mit Ablaufzeit (veraltet bzw. unnötiges Neuladen), das Änderungsdatum der DB-Datei (ändert sich schon während des Laufs) und `PRAGMA data_version` (umständlich mit dem Verbindungspool von SQLAlchemy, nur SQLite).
   - **9a – Optionaler Nebennutzen** (bei der Umsetzung zu entscheiden): Anzeige „Datenstand“ im Dashboard aus `finished_at`; Fehleranalyse der Läufe; Verweis von `forecasts`/`model_versions` auf die `run_id`, in der sie entstanden sind.
   - **Status:** nur festgehalten, für eine spätere Implementierung vorgesehen; noch nichts umgesetzt.
   - 🏛️ **Langfristige Auswirkung (Architektur/Datenmodell, mittel):** Neue Tabelle `pipeline_runs` als Signal von der Pipeline an das Dashboard. `run_pipeline.py` muss jeden Lauf darin protokollieren. Das Verzeichnis `sql/dashboard/` wird zum Ort der Lese-Views. Der Dashboard-Adapter liest nur über Views bzw. Tabellen mit einem Cache, der den Datenstand kennt. Damit ist festgelegt, dass es keine redundante Cache-Datenhaltung gibt.
10. ✅ **BEANTWORTET (2026-12-06) – Fundamentaldaten:** Jährlich (aktueller Stand) oder quartalsweise? Long-Format (asset_id, date, measure, value) oder breite Tabelle?
   - **Ausgangslage [V]:** `main` ruft über `FinanceAdapter.get_fundamental` drei FMP-Endpunkte ab (Gewinn- und Verlustrechnung, Bilanz, Cashflow; `/stable/...`). Die URL enthält keinen `period`-Parameter, deshalb kommen **Jahresdaten**; die Docstrings von `get_fundamentals` und `_establish_fmb_connection` sprechen dagegen von „quarterly“. Übernommen werden 9 Kennzahlen aus `constant.json`; doppelte Spalten entfernt `drop_duplicate_fundamental_cols`. Gespeichert wird als Pickle (Dict) und als `fundamentals.csv` im Long-Format. Das Dashboard wählt Kennzahlen per `checklist_fundamentals` und zeigt sie in `fundamentals_bar` je Berichtsdatum. Aus Frage 3 und 8 steht fest: Rohtabelle in Berichtswährung (Upsert) und verarbeitete Tabelle in EUR über `fx_rates` (je Asset neu berechnet).
   - **10a – Häufigkeit:** vorerst **jährlich** wie in `main`. Beide Tabellen erhalten eine Spalte **`period`** (`FY`, `Q1`–`Q4`), damit Quartalsdaten später ohne Schemaänderung ergänzt werden können (über einen Parameter steuerbar). [A] Quartalsdaten und lange Historie sind im kostenlosen FMP-Tarif vermutlich eingeschränkt; das ist vor einer Umstellung anhand des Tarifs zu prüfen.
   - **10b – Format: Long-Format** für beide Tabellen.
     - Rohtabelle: `asset_id`, `report_date`, `period`, `measure`, `value`, `reported_currency`; PK (`asset_id`, `report_date`, `period`, `measure`).
     - EUR-Tabelle: `asset_id`, `report_date`, `period`, `measure`, `value` (in EUR); gleicher PK.
     - Begründung: Kennzahlen werden in `constant.json` konfiguriert, neue Kennzahlen brauchen keine Schemaänderung. Die Auswahl im Dashboard wird zu `WHERE measure IN (...)`. Entspricht dem Format von `main`. Doppelte Kennzahlen aus mehreren Abrechnungen schließt der PK aus (ersetzt `drop_duplicate_fundamental_cols`).
     - Verworfen: Wide-Format (eine Spalte je Kennzahl; jede neue Kennzahl erfordert eine Schemaänderung).
     - Tabellennamen werden bei der Umsetzung festgelegt.
   - **10c – Umfang der Rohdaten:** In der Rohtabelle werden nur die **in `constant.json` konfigurierten Kennzahlen** gespeichert, nicht die gesamte FMP-Antwort. Verworfen: gesamte Antwort als JSON (aufgebläht, in SQL schlecht abfragbar).
   - **10d – Welche Assets (Variante 1):** Die Pipeline lädt Fundamentaldaten für **alle Assets, die sie verarbeitet, also alle aktiven Assets einschließlich Benchmark** (gleiche Regel wie 8b), unabhängig vom Typ (Aktie, ETF, Benchmark). Es gibt keine Typprüfung und kein eigenes Flag. FMP wird immer angefragt; eine **leere Antwort** (z. B. bei ETFs) wird protokolliert und führt nicht zum Abbruch. Fundamentaldaten inaktiver Assets bleiben erhalten (8b), werden aber nicht mehr abgefragt. **→ Präzisiert durch 17:** Fundamentaldaten werden für **alle Assets in `assets`** geladen; inaktive Assets gibt es nicht mehr. **→ Präzisiert durch 20o (2026-12-13):** ohne die Benchmark (`benchmark_flag = true`).
     - Verworfen: Variante 2 (auch inaktive Assets laden; Ausnahme von 8b, verbraucht API-Aufrufe für bewusst entfernte Ticker).
     - Das Dashboard lädt nichts von FMP, sondern liest nur aus den Tabellen.
   - **Status:** nur festgehalten, für eine spätere Implementierung vorgesehen; noch nichts umgesetzt.
   - 🏛️ **Langfristige Auswirkung (Datenmodell, mittel):** Zwei neue Tabellen im Long-Format mit festem PK und Spalte `period`. Neue Kennzahlen und Quartalsdaten sind damit ohne Schemaänderung möglich. Fundamentaldaten folgen derselben Regel für die Asset-Auswahl wie alle übrigen Pipeline-Tabellen.
11. ✅ **BEANTWORTET (2026-12-06) – Stock-Infos (trailingPE, forwardPE):** Als Snapshot in `assets`, als eigene Zeitreihe oder entfallen?
   - **Ausgangslage [V]:** `main:GetAndProcessData.get_stock_infos` liest je Ticker `yf.Ticker(...).info` und übernimmt die Felder aus `parameter.json["stock_infos"]` (`trailingPE`, `forwardPE`); die Datei wird bei jedem Lauf überschrieben. Yahoo liefert nur den aktuellen Wert, keine Historie. Das Dashboard (`stock_infos_bar`) zeigt die gewählten Kennzahlen als gruppierte Balken für alle Ticker nebeneinander.
   - **Befund [V]:** Fehlt bei einem Ticker ein Feld (`KeyError`), wird die gesamte Tabelle geleert (`df_infos = pd.DataFrame(columns=ticker_list)`). Ein ETF ohne `forwardPE` löscht so die Werte aller Assets.
   - **Entscheidung – Option B: eigene Tabelle im Long-Format mit Stichtag:**
     - Spalten `asset_id`, `as_of_date`, `measure`, `value`; PK (`asset_id`, `as_of_date`, `measure`). Tabellenname wird bei der Umsetzung festgelegt.
     - Jeder Pipeline-Lauf schreibt die aktuellen Werte mit dem Datum des Laufs per Upsert; bei mehreren Läufen am selben Tag gewinnt der letzte. Mit der Zeit entsteht eine Zeitreihe der Kennzahlen.
     - Die Felder werden weiterhin über `parameter.json["stock_infos"]` konfiguriert; neue Felder brauchen keine Schemaänderung.
     - Fehlende Werte (z. B. bei ETFs) ergeben **keine Zeile je Asset und Kennzahl**; die übrigen Werte bleiben erhalten (behebt den Befund).
     - Keine Währungsumrechnung (KGV ist ein Verhältnis).
     - **Assets:** dieselbe Regel wie 10d, also alle aktiven Assets einschließlich Benchmark. **→ Präzisiert durch 17:** alle Assets in `assets`.
     - **Einordnung nach Frage 8:** **Historientabelle**, da die Werte nicht reproduzierbar sind; wird von der Pipeline nie gelöscht.
     - **Dashboard:** zeigt den **neuesten Wert je Asset** (Vergleich zwischen den Assets wie in `main`). Eine Darstellung der Zeitreihe ist optional und nicht Teil der Migration.
   - **Hinweis zur Umsetzung:** `yf.Ticker(...).info` wird heute an mehreren Stellen einzeln aufgerufen (`add_asset`, Währungsermittlung im `FinanceAdapter`, künftig `quote_type` aus 5g). Stock-Infos, `quote_type` und Stammdaten sollten aus **einem Aufruf je Asset und Lauf** stammen.
   - Verworfen: A (Spalten in `assets`; vermischt Stammdaten und Marktdaten, keine Historie), B' (nur aktueller Stand; Historie geht verloren) und C (Funktion entfällt).
   - **Status:** nur festgehalten, für eine spätere Implementierung vorgesehen; noch nichts umgesetzt.
   - 🏛️ **Langfristige Auswirkung (Datenmodell, gering bis mittel):** Neue, langsam wachsende Historientabelle. Die Historie entsteht erst ab Einführung und lässt sich nicht nachträglich beschaffen.
12. ✅ **BEANTWORTET (2026-12-06) – PostgreSQL:** Ist Postgres ein reales Ziel? Dann müssen SQLite-spezifische Konstrukte (`INSERT OR IGNORE`, `sqlite_master`, Spalte `return`) berücksichtigt werden.
   - **Ausgangslage [V]:** `db/engine.py` unterstützt `DB_TYPE=sqlite` und `DB_TYPE=postgres` (`psycopg2`); `psycopg2` ist in `.venv` **nicht installiert**, der Postgres-Zweig ist also nie gelaufen. Lokal: Python 3.12.4 mit SQLite 3.45.3. SQLite-spezifische Stellen:
     - `INSERT OR IGNORE` in `pipeline/ingest_raw_prices.py:31` und `pipeline/process_prices.py:123/135`
     - `sqlite_master` und `PRAGMA foreign_keys` in `misc/schema_utils.py:16-28`
     - `active_flag = 1` / `benchmark_flag = 0` in `core/dashboard_adapter.py:104-105` (Postgres vergleicht BOOLEAN nicht mit Zahlen)
     - `asset_id INTEGER PRIMARY KEY` in `sql/schema/01_assets.sql` (automatische ID nur in SQLite)
     - Spalte `return` in `sql/schema/04_return_features.sql` (SQL-Schlüsselwort)
     - `LIKE` in `core/asset_adapter.py:94` (in SQLite ohne, in Postgres mit Beachtung von Groß-/Kleinschreibung)
   - **Entscheidung – Option B: SQLite ist das einzige Ziel, SQL wird aber portabel geschrieben (Programmierregel für die gesamte Migration):**
     - **Upsert** einheitlich mit `INSERT … ON CONFLICT (…) DO UPDATE SET …` (bzw. `DO NOTHING`). Die Syntax ist in SQLite ab 3.24 und in Postgres identisch. Damit ist der offene Punkt aus Frage 8 geklärt.
     - Tabellen werden über `sqlalchemy.inspect` ermittelt statt über `sqlite_master`; kein `PRAGMA` außerhalb klar gekennzeichneter SQLite-Stellen.
     - Boolesche Spalten werden mit `true`/`false` verglichen, nicht mit `1`/`0`.
     - Neue Tabellen mit automatisch vergebenen IDs (z. B. `model_configs`, `model_versions`, `pipeline_runs`) werden so definiert, dass beide Datenbanken die ID vergeben (konkrete DDL bei der Umsetzung). **→ Präzisiert durch 20j:** `INTEGER PRIMARY KEY` (SQLite); die ID-Spalten werden für einen Postgres-Wechsel als anzupassen markiert.
     - Keine SQL-Schlüsselwörter als Spaltennamen.
     - **Spalte `return` wird in `daily_returns` umbenannt** (`return_features`). [V] Die Werte sind logarithmische Tagesrenditen (`misc/utils.calculate_returns`: `np.log(quotes / quotes.shift(1))`). Betroffen: `sql/schema/04_return_features.sql`, `pipeline/process_prices.py:109/114`, `core/dashboard_adapter.py:100/121`. Die Umbenennung erfolgt zusammen mit dem Neuaufbau der Tabellen (Frage 3 und 8).
     - Der Postgres-Zweig in `db/engine.py` bleibt unverändert und wird als „nicht getestet“ dokumentiert.
     - Keine Tests gegen Postgres, keine neue Abhängigkeit.
   - **Spätere Umstellung auf Postgres** (nicht Teil der Migration): `psycopg2` installieren, `DB_TYPE` und Verbindungsdaten über `.env` setzen, Schema anlegen, Roh- und abgeleitete Tabellen neu laden, **Historientabellen per einmaligem Skript kopieren** (nicht reproduzierbar, Frage 8), Tests gegen Postgres ausführen. Erst dabei fallen Unterschiede auf, die B nicht verhindert (strenge Typen, Datumstypen, `LIKE`, `GROUP BY`). Sinnvoll, wenn das Dashboard auf einem Server/für mehrere Nutzer laufen soll, die Pipeline automatisch parallel zum Dashboard läuft oder die Datenmenge deutlich wächst.
   - Verworfen: A (nur SQLite ohne Portabilitätsregel; späterer Wechsel erfordert die Suche nach allen Stellen) und C (Postgres als zweites Testziel; hoher Aufwand für Einrichtung, Betrieb und Tests ohne aktuellen Nutzen).
   - **Status:** nur festgehalten, für eine spätere Implementierung vorgesehen; noch nichts umgesetzt.
   - 🏛️ **Langfristige Auswirkung (Architektur/Datenmodell, mittel):** Verbindliche Regel für portables SQL in allen neuen und überarbeiteten Abfragen; einheitliche Upsert-Syntax; Definition der automatisch vergebenen IDs aller neuen Tabellen; Umbenennung `return` → `daily_returns`. Ein späterer Wechsel zu Postgres bleibt ein überschaubares Projekt statt eines Umbaus.
13. ✅ **BEANTWORTET (2026-12-06) – `MultiStepLSTM` / `ArimaModel`:** Bestandteil des Zielumfangs oder Altlast?
   - **Ausgangslage [V]:** `main:ForecastModeling.py:7` importiert alle drei Klassen, erzeugt wird nur `OneStepLSTM()` (Zeile 301).
     - `MultiStepLSTM` (`core/models.py:483`): falscher `model_name="OneStepLSTM"` (Befund 9.3); `preprocess_data` skaliert nur, ohne Aufteilung in Trainings-, Validierungs- und Testdaten ([A] unfertig); `predict()` ohne aktuelle Daten, also kein Refit.
     - `ArimaModel` (`core/models.py:813`): Zielspalte über die Position (`y_train = train_set.iloc[:, 0]`, gleiches Problem wie Frage 1); `predict()` fittet bei jedem Aufruf neu auf allen Daten (passt nicht zum Versionskonzept aus Frage 5); benötigt `pmdarima` (`core/models.py:11`).
     - `DummyModel` (`core/models.py:997`): NaN-Prognose als Ersatz; greift nie (Befund 9.3).
   - **Entscheidung – Option A:** Zum Migrationsumfang gehört **nur `OneStepLSTM`**.
     - `MultiStepLSTM` und `ArimaModel` werden **nicht übernommen**; sie bleiben in `main` als Referenz erhalten.
     - **`DummyModel` entfällt:** Assets ohne Modell erhalten nach 5g NaN als zukünftige Rendite; ein Ersatzmodell ist überflüssig.
     - **ARIMA als Vergleichsmodell wird nicht weiter verfolgt** und **nicht in MIGRATION_PLAN.md** aufgenommen.
     - Das Datenmodell bleibt für weitere Modelltypen offen (`model_configs` mit Modelltyp, gemeinsame Schnittstelle über `BaseModel`).
     - Ob `pmdarima` in `requirements.txt` bleibt, wird bei der Umsetzung entschieden.
   - Verworfen: B (`ArimaModel` als zweiter Typ; eigenes Arbeitspaket mit Korrektur der Zielspalte und Anpassung an das Versionskonzept) und C (alle drei; `MultiStepLSTM` müsste erst fertig entwickelt werden).
   - **Status:** nur festgehalten, für eine spätere Implementierung vorgesehen; noch nichts umgesetzt.
   - 🏛️ **Langfristige Auswirkung (Architektur, gering bis mittel):** Der Modellumfang der Migration ist auf `OneStepLSTM` festgelegt. Grundsatz: Jeder künftige Modelltyp muss die gemeinsame Schnittstelle erfüllen – Zielspalte ausdrücklich gewählt (Frage 1), Version statt Überschreiben (Frage 5), Holdout-Bewertung mit persistierten Kennzahlen (7c).
14. ✅ **BEANTWORTET (2026-12-06) – `PortfolioConstruction.py` und Legacy-Skripte:** Sollen sie nach der Migration entfernt werden? (Entscheidung erst im Migrationsplan.)
   - **Ausgangslage [V]:** Die Altskripte `GetAndProcessData.py`, `DataAnalysis.py`, `ForecastModeling.py`, `PortfolioConstruction.py`, `Visualization.py` und `RunPipeline.py` sind auf `013_FeatureIntegration` byte-identisch zu `main`. `Visualization.py`/`RunPipeline.py` sind in 011 defekt (alter `DashboardAdapter`-Konstruktor, Abschnitt 1); `PortfolioConstruction.py` ist nicht Teil der Pipeline und ruft `get_future_returns` ohne Pflichtargument `model_data` auf (`PortfolioConstruction.py:46`). Gemeinsam genutzte Altmodule: `core/file_adapter.py` (genutzt von `core/models.py` und `misc/utils.py`), Altfunktionen in `misc/utils.py` (z. B. `get_best_modelid`, `get_future_returns`), Abschnitte `datamodel`/`columns` in `config/constant.json`. `scripts/ingest/` und `scripts/process/` enthalten nur `__init__.py` und veraltete `.pyc`-Dateien. Der alte Code bleibt in `main` (schreibgeschützt) jederzeit verfügbar; Regressionstests stützen sich auf die Ergebnisdateien in `data/` (6d).
   - **Entscheidung – Option A: Entfernen am Ende der Migration:**
     - Eigenes, **abschließendes Arbeitspaket „Altcode-Bereinigung“**, wenn alle Funktionen übernommen sind und die Regressionstests grün sind. Bis dahin bleibt der Altcode unverändert als Referenz im Arbeitsverzeichnis.
     - Jedes Arbeitspaket vermerkt in MIGRATION_STATUS.md, **welche Altteile es ersetzt**. Daraus entsteht die Checkliste für die Bereinigung.
     - **Umfang der Bereinigung:** die sechs Altskripte; `core/file_adapter.py`; die Altfunktionen in `misc/utils.py`; die Abschnitte `datamodel`/`columns` in `config/constant.json`; die nach Frage 13 entfallenen Klassen `MultiStepLSTM`, `ArimaModel` und `DummyModel`; die leeren Ordner unter `scripts/`.
     - **Voraussetzung vor jeder Löschung (Vorgabe):** Alle Altmodule bzw. -funktionen, die die neue Pipeline oder das Dashboard noch mitnutzen (u. a. `core/models.py`, `core/base_model.py`, `core/finance_adapter.py`, `core/portfolio_generator.py`, `misc/utils.py`), müssen **vorher an ihrer Zielstelle aufgebaut und korrekt integriert** sein. Die Bereinigung beginnt mit einer Prüfung der Abhängigkeiten (Importe und Aufrufe im gesamten Projekt). Gelöscht wird nur, was nachweislich von keinem verbleibenden Modul mehr genutzt wird; die Tests müssen danach weiterhin grün sein.
     - Gelöscht wird erst nach **ausdrücklicher Freigabe** im Arbeitspaket (wie 6e).
   - Verworfen: B (sofort entfernen; direkter Vergleich fehlt, gemeinsam genutzte Module müssten vorzeitig aufgeteilt werden) und C (dauerhaft behalten, z. B. `legacy/`; doppelter Code, unklar, welche Implementierung gilt).
   - **Status:** nur festgehalten, für eine spätere Implementierung vorgesehen; noch nichts umgesetzt, nichts gelöscht.
   - 🏛️ **Langfristige Auswirkung (Architektur, gering):** Nach der Migration gibt es nur noch eine Pipeline (`run_pipeline.py`) und einen Dashboard-Einstiegspunkt (`app.py`). **→ Präzisiert durch 19e:** zwei Pipeline-Einstiegspunkte, `run_pipeline.py` (Daten) und `run_forecast_pipeline.py` (Modelle). Die Abhängigkeit von Dateien als Speicher (`FileAdapter`) fällt vollständig weg.
15. ✅ **BEANTWORTET (2026-12-06) – `origin/012_IntegrationBranch`:** Enthält dieser Branch relevante Vorarbeiten, die berücksichtigt werden sollen? (Nicht analysiert.)
   - **Befund [V]** (nur lesend, ohne `git fetch`, Stand des lokalen Remote-Verweises): `origin/012_IntegrationBranch` zeigt auf `98f7941` „Build correlation heatmap“ (25.01.2026). Commits nur in 012 und nicht in `011_Database`: **0**. 012 ist ein reiner Vorgänger von 011; die gemeinsame Basis ist der letzte Commit von 012. 011 hat gegenüber 012 nur `ecb3590` „Add claude settings“ (ändert ausschließlich `.gitignore`).
   - **Entscheidung:** 012 enthält nichts, was nicht schon in `011_Database` bzw. `013_FeatureIntegration` steckt, und wird bei der Migration **nicht berücksichtigt**. Über eine Löschung des Remote-Branches entscheidet der Nutzer außerhalb der Migration.
   - **Einschränkung [O]:** Änderungen an 012 auf dem Server nach dem letzten lokalen Abgleich sind nicht geprüft (kein `git fetch` ausgeführt).
   - **Nebenbefund [V]:** `ecb3590` liegt auf `011_Database`, obwohl dieser Branch laut CLAUDE.md §6 unverändert bleiben soll; betrifft nur `.gitignore` und ist fachlich unkritisch.
   - 🏛️ **Langfristige Auswirkung:** keine.
16. ✅ **BEANTWORTET (2026-12-06) – Anzeigenamen:** `shortName` (main) oder `longName` (011) im Dashboard?
   - **Ausgangslage [V]:** `main` holt bei jedem Start live den `shortName` (`Visualization.py:42/45`, `FinanceAdapter.get_company_name()`, mehrfache Leerzeichen werden zusammengefasst) und ersetzt die Ticker per `rename_dataframe`. 011 speichert beim ersten Anlegen `long_name`, `short_name` und `name = longName` in `assets` (`core/asset_adapter.py:39-40`), danach keine Aktualisierung; das Dashboard pivotiert auf `assets.name` (`core/dashboard_adapter.py:100/121`). Bei gleichen Namen würden Spalten im Pivot zusammenfallen.
   - **Entscheidung:**
     - `assets` enthält **in jedem Fall beide Namen** (`long_name`, `short_name`).
     - Das Dashboard zeigt **immer den `shortName`** an.
     - **Flexibel modelliert:** Welches Namensfeld angezeigt wird, steuert **ein globaler Parameter** in `parameter.json` (Name z. B. `display_name_field`, Werte `short_name` | `long_name`, Standard `short_name`). Ein Wechsel auf den `longName` erfordert keine Codeänderung. Der Name wird an genau einer Stelle aufgelöst (z. B. in der Dashboard-View bzw. im Dashboard-Adapter, vgl. Frage 9), nicht in einzelnen Callbacks.
     - **Ersatzregel:** fehlt das gewählte Feld, wird das andere Namensfeld verwendet, zuletzt der Ticker. Mehrfache Leerzeichen werden wie in `main` zusammengefasst.
     - **Keine Pflege einzelner Namen** (Option C mit Zuordnung je Asset in `parameter.json` verworfen, Pflegeaufwand).
     - **Schlüssel = ID, Name = Beschriftung:** Daten werden intern über `asset_id`/`ticker` geschlüsselt (betrifft u. a. das Pivot in `_load_pivot_returns`); der Name dient nur der Anzeige. **→ Ergänzt durch 17:** Auch die globale Asset-Auswahl im Dashboard zeigt den Anzeigenamen, speichert aber den Ticker.
     - **Aktualisierung:** `long_name` und `short_name` werden bei jedem Lauf per Upsert aus dem einen `.info`-Aufruf je Asset aktualisiert (Frage 8 und 11).
   - **16a – Spalte `assets.name` entfällt:** Die bisherige Spalte `name` (Kopie von `longName`, `core/asset_adapter.py:39-40`) wird entfernt, um doppelte Datenhaltung zu vermeiden (CLAUDE.md §4). Das Dashboard liest das per Parameter gewählte Feld direkt aus `long_name` bzw. `short_name`. Die Spalte wird beim Neuaufbau der Tabellen entfernt (Frage 8 und 12). Betroffen sind u. a. `sql/schema/01_assets.sql`, `AssetRepository.add_asset` und die Abfrage in `core/dashboard_adapter.py:100`. Verworfen: Spalte behalten und je Lauf nach dem Parameter befüllen (Wert wäre nach einer Parameteränderung erst nach dem nächsten Lauf korrekt).
   - Verworfen: A/B als feste Wahl ohne Umschaltmöglichkeit und C (Zuordnung je Asset).
   - **Status:** nur festgehalten, für eine spätere Implementierung vorgesehen; noch nichts umgesetzt.
   - 🏛️ **Langfristige Auswirkung (gering):** Ein neuer globaler Parameter; Wegfall der Spalte `assets.name`; Grundsatz „Schlüssel = ID, Name = Beschriftung“ für alle Dashboard-Abfragen.
17. ✅ **BEANTWORTET (2026-12-06) – Asset-Steuerung: Laden vs. Anzeigen:** Wie wird gesteuert, welche Assets die Pipeline lädt und welche im Dashboard angezeigt bzw. in der Portfolioanalyse berücksichtigt werden?
   - **Ausgangslage [V]:** `ingest_assets` legt jeden Ticker aus `parameter.json["ticker"]` an und setzt danach `active_flag` bei allen Assets auf `false` und bei den Tickern der Liste auf `true` (`pipeline/ingest_assets.py:13-18`, `core/asset_adapter.py:52-75`). `ingest_raw_prices` (`get_tickers()`, `pipeline/ingest_raw_prices.py:13`) und `process_prices` (`get_ids()`, `pipeline/process_prices.py:143`) verarbeiten **alle** Assets der Tabelle, auch inaktive. Das Dashboard (Market-Section) filtert auf `active_flag = 1 AND benchmark_flag = 0` (`core/dashboard_adapter.py:104-105`). `main` bietet in der Portfoliosektion zusätzlich die Checkliste `portfolio_constituents` (vorbelegt: alle Assets, `main:core/dashboard_adapter.py:200-204`).
   - **Ziel (Vorgabe):** Die Daten aller Assets werden immer aktuell gehalten, damit jedes Asset jederzeit angezeigt werden kann. Welche Assets in die Analyse eingehen, wird **direkt in der App** gesteuert, damit das Dashboard nicht überladen wird.
   - **Entscheidung:**
     - **17a – Pipeline verarbeitet alle Assets:** Bei jedem Lauf werden alle Eingangsdaten aller Assets in `assets` aktualisiert und verarbeitet (Rohpreise, Features, Renditen, Fundamentaldaten, Stock-Infos). Prognosen nur für Assets mit `forecast_flag = true` (5g), unabhängig von der Auswahl im Dashboard.
     - **17b – `assets.active_flag` entfällt.** `benchmark_flag` und `forecast_flag` (5g) bleiben.
     - **17c – Neue Assets:** werden wie bisher über die Liste `ticker` in `parameter.json` und `ingest_assets` angelegt und ab dann bei jedem Lauf aktualisiert. Die Liste **fügt nur hinzu**: Wird ein Ticker aus der Liste entfernt, bleibt das Asset erhalten und wird weiter aktualisiert. Assets werden nicht im Dashboard angelegt (Dashboard liest nur, 5a/9).
     - **17d – Entfernen:** nur über einen **expliziten Wartungsbefehl** (`sql/maintenance/` bzw. Wartungsskript), der Asset und zugehörige Daten bewusst löscht. Die Ausgestaltung (u. a. Umgang mit Historientabellen) wird bei der Umsetzung festgelegt; gelöscht wird nur nach ausdrücklicher Freigabe.
     - **17e – Fehlende Daten:** Liefert Yahoo oder FMP für ein Asset keine Daten (z. B. Delisting, ETF ohne Fundamentaldaten), wird das protokolliert und der Lauf fortgesetzt, ohne Abbruch.
     - **17f – Globale Asset-Auswahl im Dashboard:** eine Mehrfachauswahl oben im Dashboard, deren Wert als Input in alle Bereiche eingeht (Market Analysis, Portfolio, Backtesting, Technical Analysis). Angezeigt wird der Anzeigename (16), gespeichert wird der **Ticker** (stabil auch nach einem Neuaufbau der DB, bei dem sich `asset_id` ändern kann). Die Benchmark ist nicht auswählbar; sie wird wie bisher gesondert als Vergleich angezeigt und ist nie Teil des Portfolios.
     - **17g – Speicherung der Auswahl:** im Browser per `dcc.Store(storage_type="local")`. Das Dashboard bleibt rein lesend; keine Schemaänderung. **Vorbelegung**, wenn noch nichts gespeichert ist: alle Assets außer der Benchmark.
       - **Haltbarkeit:** `localStorage` hat kein Ablaufdatum; die Auswahl bleibt über Neuladen, App-, Browser- und Rechnerneustart erhalten. Sie geht nur verloren bzw. ist getrennt bei gelöschten Browserdaten, anderem Browser/Profil/Gerät, privatem Fenster (nur bis zum Schließen), geänderter Adresse der App (z. B. anderer Port oder `localhost` statt `127.0.0.1`) und geänderter `id` des Store-Elements im Code.
       - **Abgleich beim Laden:** Die gespeicherte Auswahl wird mit den aktuell vorhandenen Assets abgeglichen; unbekannte Ticker (z. B. nach Entfernen per Wartungsbefehl, 17d) werden ignoriert.
       - **Neu hinzugefügte Assets werden nicht automatisch ausgewählt:** Sie erscheinen in der Auswahlliste, bis sie im Dashboard selbst angehakt werden. Die gespeicherte Auswahl bleibt dadurch stabil, und das Dashboard wird nicht ungefragt voller. Die Vorbelegung „alle Assets“ gilt nur, solange noch keine Auswahl gespeichert ist. Verworfen: automatisches Hinzufügen (erfordert zusätzlich die Speicherung der zum Auswahlzeitpunkt bekannten Assets).
     - **17h – Checkliste `portfolio_constituents` bleibt** (wie in `main`), um bei der Portfolioerstellung flexibel zu sein. Sie bietet nur die Assets der globalen Auswahl an und bildet daraus eine Untermenge für die Portfolioanalyse.
     - **17i – Cache (Frage 9):** Daten werden je Asset gecacht; die Auswahl wird erst danach angewendet. Eine Änderung der Auswahl lädt nicht alles neu, nur von der Gesamtmenge abhängige Ergebnisse (z. B. Korrelation, Optimierung) werden neu berechnet.
   - **Verworfen:** B (zwei Flags `load_flag`/`dashboard_flag` mit zwei Listen in `parameter.json`; Steuerung der Anzeige über die Konfiguration statt über die App); Speicherung der Auswahl nur je Sitzung (geht beim Neuladen verloren) oder in der DB (widerspricht „Dashboard liest nur“, erst bei mehreren Geräten sinnvoll); Anlegen von Assets im Dashboard.
   - **Auswirkungen auf bestehende Entscheidungen** (dort jeweils vermerkt): 5g und 6e (Training nur nach `forecast_flag`), 7b (Auswahl im Backtesting), 8b (überholt: alle Assets, Entfernen per Wartungsbefehl, Befund 9.6 kein Fehler), 9 (Views ohne Asset-Filter), 10d und 11 (alle Assets), 16 (Auswahl zeigt Namen, speichert Ticker).
   - **Status:** nur festgehalten, für eine spätere Implementierung vorgesehen; noch nichts umgesetzt.
   - 🏛️ **Langfristige Auswirkung (Architektur/Datenmodell, mittel):** Die Steuerung der Anzeige wandert aus der Konfiguration in die App. `assets` wird zum wachsenden Universum aller jemals aufgenommenen Assets; seine Größe bestimmt die Laufzeit der Pipeline und die Zahl der API-Aufrufe. Wegfall von `active_flag`; das Dashboard bleibt rein lesend.
18. ✅ **BEANTWORTET (2026-12-08) – Offene Punkte der Funktionsmatrix, Block A (FUNCTION_MATRIX Kap. 5, K-01 bis K-06):** Detailentscheidungen, die bei der Erstellung der Funktionsmatrix aufgefallen sind.
   - **18a – Handelskalender und `base_end` (K-01):**
     - **Ausgangslage [V]:** `main` legt alle Kurse auf ein gemeinsames Werktagsraster `freq="B"` von `base_start` bis `base_end` (`main:GetAndProcessData.py:42-63`) und berechnet `log(P_t / P_t-1)` ohne vorheriges `dropna` (`misc/utils.py:42-53`). An einem Feiertag sind die Rendite des Feiertags **und** die des Folgetags NaN; die Kursbewegung über die Lücke geht verloren. `base_end` wird in `main` nur an dieser Stelle verwendet. `013` berechnet die Renditen je Asset auf echten Handelstagen (`pipeline/process_prices.py:102-118`) und ignoriert `base_end`.
     - **Auswirkung in den Referenzdaten [V]:** `data/raw/closing_quotes.csv` (36 ETFs, 2020-01-01 bis 2026-02-20) hat nach dem jeweiligen Listing 1.143 Kurslücken, daraus 1.866 NaN-Renditen. Beispiel LYP6.DE: Gesamtrendite `main` 29,8 %, auf echten Handelstagen 36,1 %. Betroffen sind damit Gesamtrendite, ann. Rendite, Kovarianz und Optimierer.
     - **Entscheidung:**
       - Renditen werden **je Asset auf echten Handelstagen** berechnet (wie `013`); das Werktagsraster entfällt.
       - Der Parameter **`base_end` entfällt**. Sein einziger Zweck (Backtest-Stichtag) wird durch `forecasts` abgedeckt (Frage 7).
       - Kennzahlen über mehrere Assets (Korrelation, Kovarianz, Portfoliorendite) arbeiten im breiten Format mit NaN an Tagen, an denen eine Börse geschlossen ist; `corr`/`cov` paarweise wie in `main`. **Kein ffill** über Assets hinweg.
       - Bewusste Abweichung von `main` (FUNCTION_MATRIX A-06). Regression für tägliche Renditen nur auf Tagen, an denen in `main` weder `t` noch `t-1` eine Lücke ist; Gesamtrendite, ann. Kennzahlen und Korrelation gegen eine auf echten Handelstagen neu berechnete Referenz mit Toleranz.
     - Verworfen: Werktagsraster wie `main` (Renditeverlust an Lücken bleibt); `base_end` als optionales Enddatum behalten.
     - 🏛️ **Langfristige Auswirkung (gering):** Ein Parameter weniger in `parameter.json`; Grundsatz „keine künstliche Zeitachse, Lücken bleiben NaN“ für alle Kennzahlen über mehrere Assets.
   - **18b – Fehlende Kurswerte (K-02):**
     - **Ausgangslage [V]:** `main` verwirft NaN-Zeilen per `dropna` vor dem MA-Backtest (`DataAnalysis.py:94, 102, 115`) und vor dem Training (`ForecastModeling.py:66, 151`); `ffill` nur in Grafiken (`main:core/dashboard_adapter.py:391, 577`). Diese NaN stammen fast ausschließlich aus dem Werktagsraster (entfällt nach 18a). In `013` ist `clean_data` (ffill, `pipeline/process_prices.py:30-33`) definiert, aber ungenutzt; Indikatoren und Renditen werden ungefiltert berechnet. `raw_prices` erlaubt NULL in allen Wertspalten. Tatsächliches Vorkommen: lokale DB 0 von 5.218 Zeilen mit `adj_close`/`close` NULL, `features/daily_trading_data.pkl` 0 NaN-Zeilen; eine Zeile mit `volume = 0` (gültiger Wert).
     - **Entscheidung:**
       - `raw_prices` speichert unverändert, was Yahoo liefert, einschließlich NULL (Rohdaten-Prinzip, Frage 3 und 8).
       - `process_prices` **verwirft je Asset Zeilen ohne Kurs nach `quote_id`** (nach der EUR-Umrechnung), bevor Indikatoren und Renditen berechnet werden, und protokolliert die Anzahl je Asset (vgl. 17e).
       - **Kein ffill** von Kursen: ffill erzeugt künstliche Nullrenditen und verzerrt Volatilität und Sharpe.
       - Fehlende Einzelwerte in `high`/`low`/`volume` bei vorhandenem Kurs bleiben NaN; die Zeile bleibt erhalten (ATR/OBV dort lokal NaN). `volume = 0` ist ein gültiger Wert.
       - `clean_data` entfällt.
       - FX-Lücken werden weiterhin per ffill geschlossen (3c); das ist eine Umrechnungsgröße, keine Rendite.
     - Keine Abweichung von `main` (auch dort werden Zeilen ohne Kurs verworfen).
     - Verworfen: Schwellwert je Asset für den Anteil fehlender Kurse; begrenzter ffill einzelner Lücken.
     - 🏛️ **Langfristige Auswirkung (gering):** Grundsatz „Rohdaten vollständig, Bereinigung genau an einer Stelle (`process_prices`)“.
   - **18c – EMA: `com` oder `span` (K-03):**
     - **Ausgangslage [V]:** `013` ruft `ewm(PARAMETER["ma_short"])` bzw. `ewm(PARAMETER["ma_long"])` auf (`pipeline/process_prices.py:42-43`). Das erste Positionsargument von `ewm` ist in pandas 2.2.2 `com`; bei 40/120 entspricht das `span` 81/241. Der MACD nutzt ausdrücklich `span=` (`pipeline/process_prices.py:56-57`, ebenso `main:ForecastModeling.py`). `main` hat keine EMA außer im MACD; `ema_short`/`ema_long` werden in `013` nur gespeichert (LSTM-Features, 4a).
     - **Entscheidung:** `ewm(span=ma_short)` bzw. `ewm(span=ma_long)`, damit „Fenster n“ bei SMA, EMA und MACD dieselbe Bedeutung hat. Übrige Defaults (`adjust=True`, kein `min_periods`) wie beim MACD; Vorlauf durch Berechnung über die gesamte Historie (A-04).
     - Korrektur gegenüber `013`, keine Abweichung von `main` (dort keine Referenz). Unit-Test gegen eine Referenz mit α = 2/(n+1).
     - Verworfen: `com` beibehalten (nur explizit benannt); eigene Parameter `ema_short`/`ema_long` in `parameter.json`.
     - 🏛️ **Langfristige Auswirkung (gering):** Feature-Definition der LSTM-Modelle; da `models/` ohnehin neu aufgebaut wird (Frage 6), entsteht kein Kompatibilitätsproblem.
   - **18d – MA-Strategie: Asset-Umfang und Mindesthistorie (K-04):**
     - **Ausgangslage [V]:** `main` optimiert nur die Tickerliste ohne Benchmark (`main:DataAnalysis.py:180-215`); das Dashboard zeigt die MA-Charts nur für Aktien-Ticker. Nach 17f ist die Benchmark in keinem Dashboard-Bereich auswählbar. 17a bezieht „alle Assets“ auf die Eingangsdaten; die MA-Strategie ist ein Analyseergebnis. Ist die Kursreihe kürzer als SMA2, liefert `vectorized_backtesting` ein leeres DataFrame; `exp(sum())` ergibt dann 1 für Markt und Strategie und die Sortierung gibt stillschweigend 20/180 als „optimal“ zurück (`main:DataAnalysis.py:94-161`).
     - **Entscheidung:**
       - Die MA-Strategie läuft für **alle Assets mit `benchmark_flag = false`** (einschließlich Assets, die nicht mehr in der Tickerliste stehen, 17c). Für die Benchmark bleiben `ma_strategy` leer und `sma_opt_short/long` NULL; es gibt keinen Verbraucher.
       - **Mindesthistorie:** Hat ein Asset im Stichprobenzeitraum (abhängig von `use_ma_training`) weniger als `max(SMA2-Grid) + 2` gültige Kurse, wird die Optimierung übersprungen und protokolliert (17e). Keine Zeile in `ma_strategy`, `sma_opt_*` bleibt NULL. Korrektur gegenüber `main` (FUNCTION_MATRIX A-07).
     - Verworfen: alle Assets einschließlich Benchmark (Berechnung ohne Verbraucher); Verhalten bei kurzer Historie wie `main`.
     - Nebenbefund: unterschiedliche Bewertungsfenster je Grid-Kombination → FUNCTION_MATRIX K-07.
     - 🏛️ **Langfristige Auswirkung (gering):** Grundsatz „Analyseergebnisse nur für Assets mit Verbraucher, Eingangsdaten für alle Assets“; `ma_strategy` kann für einzelne Assets fehlen, das Dashboard muss das abfangen.
   - **18e – Letzter Kurs für Long-Positionen (K-05):**
     - **Ausgangslage [V]:** `main` lädt beim Dashboard-Start je Ticker live den Kurs des aktuellen bzw. vorherigen Werktags inkl. `.info`-Aufruf und EUR-Umrechnung (`FinanceAdapter.get_last_quote`, `core/finance_adapter.py:46-77`; `main:Visualization.py:70-79`), Spalte nach `quote_id`. Daraus berechnet `PortfolioGenerator.get_actual_invest` die ganzzahlige Stückzahl, das angepasste Gewicht und den Betrag (`core/portfolio_generator.py:124-141`). Das widerspricht 5a/9 („Dashboard liest nur“). Am letzten verfügbaren Tag gilt `adj_close = close` (lokale DB 3/3, `features/daily_trading_data.pkl` 36/36).
     - **Entscheidung:**
       - Der letzte Kurs je Asset kommt aus **`price_features`**: neueste Zeile je Asset, Spalte **`close`** (EUR; gehandelter Kurs, am letzten Tag identisch mit `adj_close`). Kein Live-Abruf; `get_last_quote` entfällt.
       - Das Kursdatum wird je Asset mitgeliefert und im Dashboard angezeigt (vgl. 9a; Ausgestaltung in Block C).
       - Asset ohne Kurs: keine Long-Position, als fehlend gekennzeichnet, kein Abbruch (17e).
       - `get_actual_invest` bleibt fachlich unverändert (Block C, Bereich 11).
     - Bewusste Abweichung von `main` (FUNCTION_MATRIX A-08): Stand des letzten Pipeline-Laufs statt Live-Kurs beim Start.
     - Verworfen: Kursspalte nach `quote_id`; optionaler Live-Abruf per Button (bricht „Dashboard liest nur“).
     - 🏛️ **Langfristige Auswirkung (gering):** Kein Yahoo-Zugriff mehr aus dem Dashboard; die Aktualität der Long-Positionen hängt vom letzten Pipeline-Lauf ab.
   - **18f – Ungenutzte Parameter `sma_short`/`sma_long` (K-06):**
     - **Ausgangslage [V]:** Die Schlüssel stehen nur in `config/parameter.json:24-25`; weder `main` noch `013` lesen sie. SMA und EMA nutzen `ma_short`/`ma_long` (`pipeline/process_prices.py:37-43`). Die gleichnamigen **Spalten** `price_features.sma_short`/`sma_long` sind davon unabhängig und bleiben (Frage 4).
     - **Entscheidung:** Die Schlüssel `sma_short`/`sma_long` entfallen. Die Umsetzung wird mit den übrigen Parameteränderungen im Konfigurations-Arbeitspaket gebündelt (Block C, `X:Konfiguration`). Da `parameter.json` nicht versioniert ist, betrifft das die lokale Datei.
     - Verworfen: `sma_*` behalten und stattdessen `ma_*` entfernen.
     - 🏛️ **Langfristige Auswirkung (keine):** reine Bereinigung der Konfiguration.
   - **18g – MA-Grid: gemeinsames Bewertungsfenster (K-07, Nebenbefund aus 18d):**
     - **Ausgangslage [V]:** `vectorized_backtesting` verwirft per `dropna` die Zeilen, bis SMA2 definiert ist (`main:DataAnalysis.py:102`). Jede Grid-Kombination wird damit auf einem anderen Zeitraum bewertet (SMA2 = 180 startet ~100 Handelstage früher als SMA2 = 280); das Ranking in `ma_optimization` vergleicht unterschiedliche Zeiträume. Nachbau auf `data/raw/closing_quotes.csv`: identisches Optimum wie `optimal_moving_averages.csv` bei 34 von 36 Assets; mit gemeinsamem Fenster ändert sich das Optimum bei **14 von 36** Assets (z. B. MTH.PA: `main` 40/220 mit +17,7 % Outperformance, gemeinsames Fenster bestes Ergebnis 20/190 mit −2,2 %).
     - **Entscheidung:**
       - Die Grid-Optimierung bewertet alle Kombinationen auf **demselben Fenster**, beginnend an dem Tag, ab dem die längste SMA2 des Grids definiert ist (bei `use_ma_training` innerhalb der Trainingsstichprobe). Passend zur Mindesthistorie aus 18d.
       - `ma_strategy` speichert den tatsächlich verwendeten Bewertungszeitraum (Stichprobenzeitraum, Frage 4).
       - Der Backtest einer einzelnen Kombination (Grafik) bleibt wie in `main` und beginnt ab der eigenen SMA2.
     - Bewusste Abweichung von `main` (FUNCTION_MATRIX A-09).
     - Verworfen: ungleiche Fenster wie `main`; gemeinsames Fenster auch für den Einzel-Backtest.
     - 🏛️ **Langfristige Auswirkung (gering):** Optimale Fenster und Outperformance-Werte weichen bei rund 40 % der Referenz-Assets von `main` ab; die Werte sind dafür über die Kombinationen vergleichbar.
   - **18h – FX-Kurse: Währungen, Historie und Ticker (Nachtrag zu F-02.02, präzisiert Frage 3):**
     - **Ausgangslage [V]:** `main` ermittelt den FX-Ticker ausschließlich über `config/exchange_rates.json` (`USD → EUR=X`, `GBp → GBPEUR=X`; beide notieren EUR je Einheit Fremdwährung, passend zu `rate_to_base`). Fehlt eine Währung, wird nur gewarnt und mit Faktor 1 weitergerechnet (`core/finance_adapter.py:206-210`); schlägt der Download fehl, ist `converter` undefiniert (`:155`, `:204`). Fundamentaldaten tragen eine eigene `reportedCurrency`, die von `assets.currency` abweichen kann.
     - **Entscheidung:**
       - **Währungen:** alle Währungen aus `assets.currency` **und** aus der Berichtswährung der rohen Fundamentaldaten, ohne die Basiswährung.
       - **Historie je Währung:** Start = frühestes Datum aus den Rohpreisen der Assets dieser Währung und den Berichtsdaten der Fundamentaldaten dieser Währung, **minus 7 Kalendertage** (damit ffill auch für Stichtage am Wochenende einen Vorgängerwert hat); Ende = heute; je Lauf voller Abruf mit Upsert (Frage 8). Ersetzt die Formulierung „bis zum ältesten Fundamentaldatum“ aus Frage 3.
       - **Reihenfolge:** FX-Abruf nach dem Laden von Rohpreisen und rohen Fundamentaldaten, vor `process_prices` und der EUR-Umrechnung der Fundamentaldaten.
       - **Ticker:** Standardregel `<Währung><Basiswährung>=X` (z. B. `CHFEUR=X`); Ausnahmen in `exchange_rates.json`, die bestehenden Einträge `USD → EUR=X` und `GBp → GBPEUR=X` bleiben. [A] Die Verfügbarkeit der Regel-Ticker bei Yahoo wird bei der Umsetzung per Testabruf geprüft.
       - **Fehlerfall:** Kein FX-Kurs ermittelbar → protokollieren, Lauf fortsetzen (17e); betroffene EUR-Werte bleiben **NaN**, nie Faktor 1. Korrektur gegenüber `main` (FUNCTION_MATRIX A-10).
     - Verworfen: Ticker nur über die Konfigurationsdatei; ein gemeinsames Startdatum für alle Währungen.
     - 🏛️ **Langfristige Auswirkung (gering):** `fx_rates` deckt automatisch alle benötigten Währungen und Zeiträume ab; neue Währungen erfordern in der Regel keinen Konfigurationseintrag.
   - **Status:** nur festgehalten, für eine spätere Implementierung vorgesehen; noch nichts umgesetzt.
   - 🏛️ **Langfristige Auswirkung (gesamt, gering bis mittel):** Fünf bewusste Abweichungen von `main` (A-06 bis A-10); Wegfall der Parameter `base_end`, `sma_short`, `sma_long`; kein Yahoo-Zugriff mehr aus dem Dashboard.
19. ✅ **BEANTWORTET (ab 2026-12-08) – Offene Punkte der Funktionsmatrix, Block B (FUNCTION_MATRIX Kap. 5, K-08 bis K-16):** Detailentscheidungen zum ML-Teil, die bei der Erstellung der Funktionsmatrix aufgefallen sind.
   - **19a – Holdout-Bewertung: Ausrichtung von Prognose und Ist-Wert (K-08):**
     - **Ausgangslage [V]:** `_data_split` legt den Holdout als die letzten `prediction_days + sequence_length` Beobachtungen fest (`core/base_model.py:44-46`). `evaluate` startet die rekursive Prognose mit den letzten `sequence_length` Tagen des Validierungssets (`core/models.py:222-225`), vergleicht aber mit `y_test`, also den letzten `prediction_days` Tagen des Holdouts (`core/models.py:227`, `:439-441`). Die Prognose für Tag h wird damit mit dem Ist-Wert von Tag h + `sequence_length` verglichen (aktuell 20 Tage; nachgestellt mit der Index-Logik aus `main`). Der Versatz hängt von `sequence_length` ab, Konfigurationen mit unterschiedlicher Sequenzlänge würden auf unterschiedlich verschobenen Fenstern bewertet (Widerspruch zu 5e).
     - **Entscheidung – Alternative A (Kontext aus dem Holdout):**
       - Die Holdout-Prognose startet mit den ersten `sequence_length` Tagen des Holdouts und wird mit den letzten `prediction_days` Tagen verglichen.
       - Die Aufteilung in Train/Val/Holdout bleibt wie in `main`.
       - Das Bewertungsfenster (letzte `prediction_days` Handelstage) ist für alle Konfigurationen eines Assets identisch.
       - In `forecasts` (`kind='holdout'`) ist `as_of_date` der letzte Kontexttag.
     - Bewusste Abweichung von `main` (FUNCTION_MATRIX A-15). Unit-Test: synthetische Reihe mit „perfektem“ Prognostiker ergibt RMSE = 0.
     - Verworfen: B (Holdout nur aus dem Bewertungsfenster, Kontext aus dem Validierungsset; ändert die Aufteilung); C (Verhalten wie `main`).
     - 🏛️ **Langfristige Auswirkung (mittel):** Der Holdout-RMSE wird erst dadurch ein gültiges Auswahlkriterium (Q7c); alle Konfigurationen eines Assets sind auf demselben Fenster vergleichbar.
   - **19b – Datenbasis des Scaler-Fits (K-09):**
     - **Ausgangslage [V]:** `preprocess_data` skaliert die gesamten Modelldaten (`core/models.py:45`), aufgeteilt wird erst danach (`core/models.py:62-66`); beim Refit ebenso (`core/models.py:458`). Mittelwert und Standardabweichung enthalten damit den Holdout; die Bewertung ist leicht geschönt, am stärksten bei Assets mit Trend.
     - **Entscheidung – Alternative A (nur Train):**
       - Bewertungsversion: Scaler je Spalte nur auf dem Trainingsteil gefittet; Val, Holdout-Kontext und Rücktransformation der Prognose nutzen denselben Scaler.
       - Full-Fit-Version (5f): Scaler auf allen Daten.
       - Werte außerhalb des Trainingsbereichs (z. B. > 1 beim `MinMaxScaler`) sind zulässig und entsprechen der Situation in der Produktion.
     - Bewusste Abweichung von `main` (FUNCTION_MATRIX A-16). Unit-Test: Scaler-Parameter der Bewertungsversion = Kennzahlen des Trainingsteils, beim Full-Fit = Kennzahlen aller Daten.
     - Verworfen: B (Fit auf Train + Val); C (Fit auf allen Daten wie `main`).
     - 🏛️ **Langfristige Auswirkung (gering):** Der gespeicherte Scaler gehört zur Version und hängt von deren Datenbasis ab; Bewertungs- und Full-Fit-Version haben unterschiedliche Scaler.
   - **19c – Anwendung der Hyperparameter im Netzaufbau (K-10):**
     - **Ausgangslage [V]:** `build_model` (`core/models.py:84-117`) erzeugt LSTM-Schichten ohne Dropout-Argumente und je Schicht eine eigene `Dropout(drop_rates[i])`-Schicht. `drop_rates_recurrent` wird gelesen, aber nie angewendet; `dense_activation` wird gespeichert, die Dense-Schicht ist aber immer linear. Zu kurze Listen `neurons`/`drop_rates` führen still zu Ersatzwerten (50 Neuronen, Dropout 0). `model_facts` liest Dropout-Werte aus den LSTM-Schichten (immer 0) und beschreibt das Modell falsch (`core/models.py:181-186`). `_build_model_hp` baut das Netz anders (Dropout als LSTM-Argument).
     - **Entscheidung – Alternative A (alles Konfigurierte anwenden):**
       - `Dropout`-Schicht nach `drop_rates` wie bisher; zusätzlich `recurrent_dropout` aus `drop_rates_recurrent` in der LSTM-Schicht und `activation` aus `dense_activation` in der Dense-Schicht.
       - Die Konfiguration wird beim Einlesen geprüft (Listenlängen = `n_layers`, gültige Wertebereiche). Eine fehlerhafte Konfiguration wird abgelehnt und protokolliert; keine stillen Ersatzwerte.
       - Metadaten stammen aus der Konfiguration, nicht aus dem Netz.
       - Hinweis: `recurrent_dropout > 0` deaktiviert in Keras den cuDNN-Kern (nur für GPU-Training relevant).
     - Bewusste Abweichung von `main` (FUNCTION_MATRIX A-17). Unit-Test: Schichten des gebauten Netzes entsprechen der Konfiguration; unvollständige Konfiguration wird abgelehnt.
     - Verworfen: B (Dropout als LSTM-Argument wie im HP-Tuning; ändert die Bedeutung von `drop_rates`); C (Netz wie `main`, ungenutzte Parameter entfernen).
     - 🏛️ **Langfristige Auswirkung (gering):** Grundsatz „jede Angabe der Konfiguration wirkt und wird geprüft“; die gespeicherte Konfiguration beschreibt das Netz vollständig.
   - **19d – Refit als Neutraining, Full-Fit mit fester Epochenzahl (K-11):**
     - **Ausgangslage [V]:** `_refit_model` (`core/models.py:454-481`) trainiert das vorhandene Netz mit `refit_epochs` (40) weiter, EarlyStopping auf dem neuen Validierungsteil; der Scaler wird vorher auf den neuen Daten neu gefittet (`:458`). Eine Version hängt damit von ihrer gesamten Vorgängerkette ab und ist aus Konfiguration, Daten und Seed nicht reproduzierbar. Für den Full-Fit (5f) gibt es kein Validierungsset, EarlyStopping greift dort nicht. [A] Aufwand je Training auf der CPU grob 1–3 Minuten; wird bei der Umsetzung gemessen.
     - **Entscheidung – Alternative A (Neutraining je Version):**
       - Jede Version (Erst-Training und Refit) wird von Grund auf mit demselben Verfahren trainiert: `epochs` + EarlyStopping auf Val, Seed nach K-14.
       - `parent_version_id` dokumentiert die Reihenfolge der Versionen einer Konfiguration, nicht die Herkunft der Gewichte.
       - Die beste Epoche aus EarlyStopping wird in `model_versions` gespeichert (`best_epoch`).
       - Full-Fit: Neutraining auf allen Daten mit genau `best_epoch` Epochen der bewerteten Version.
       - Der Parameter `refit_epochs` entfällt.
       - Höherer Rechenaufwand wird bewusst in Kauf genommen (wie 5e).
     - Ergänzt die Abweichung A-12 (FUNCTION_MATRIX). Integrationstest: gleiche Konfiguration, Daten und Seed → gleiche Holdout-Kennzahlen im Rahmen einer Toleranz; Full-Fit läuft genau `best_epoch` Epochen.
     - Verworfen: B (Weitertraining wie `main`; nicht reproduzierbar, Gewichte driften); C (Mischform mit periodischem Neutraining; komplexe Logik und Metadaten).
     - 🏛️ **Langfristige Auswirkung (mittel):** `model_versions` erhält `best_epoch`; jede Version ist unabhängig reproduzierbar; die Laufzeit des Schritts „Forecast/Refit“ wächst linear mit der Zahl der Konfigurationen je Asset.
   - **19e – Hyperparameter-Tuning und eigene Forecast-Pipeline (K-12):**
     - **Ausgangslage [V]:** `hyperparameter_tuning`/`_build_model_hp` (`core/models.py:120-144, 318-425`) nutzen Hyperband aus keras-tuner 1.4.7 (Import über den alten Modulnamen `kerastuner`); Schalter `use_hp_tuning` in `parameter.json` aktuell `false`. Das Tuning sucht die Konfiguration selbst (`seq_length` 10–90, `batch_size`, 1–4 Schichten, Neuronen, Dropout, Dense-Aktivierung, Optimierer, Lernrate); der Suchraum ist fest im Code, das Ergebnis liegt nur im Modellobjekt. `_build_model_hp` baut das Netz anders als `build_model`, das fest `adam` verwendet.
     - **Entscheidung – Alternative B (Tuning als eigener Schritt, erzeugt neue Konfigurationen):**
       - **Zwei Einstiegspunkte:** `run_pipeline.py` bleibt die Datenpipeline. Neu ist **`run_forecast_pipeline.py`** mit den Schritten (a) Tuning, nur auf ausdrücklichen Aufruf für bestimmte Assets (Option je Ticker, nur Assets mit `forecast_flag = true`), (b) „Forecast/Refit“ (Refit, Bewertung, Auswahl, Full-Fit, Prognose; Frage 5), (c) Aufbewahrung der Modelldateien (5b). Eine frisch getunte Konfiguration wird im selben Lauf trainiert, bewertet und kann ausgewählt werden.
       - Die Forecast-Pipeline setzt einen erfolgreichen Datenlauf voraus; sonst Abbruch mit Protokolleintrag. Beide Pipelines sollen nicht parallel laufen (Regel dokumentiert, keine Sperre, vgl. 8c).
       - **`pipeline_runs`** erhält eine Spalte `pipeline` (`data` | `forecast`). Der Dashboard-Cache wechselt nach jedem erfolgreichen Lauf beider Pipelines (Frage 9).
       - **Getunte Konfigurationen:** Herkunft `model_configs.origin = 'tuned'` (Standardkonfigurationen: `'parameter'`); eindeutiger Name (z. B. `tuned_<TICKER>_<Zeitstempel>`); gelten nur für ihr Asset. Je Asset ist höchstens eine getunte Konfiguration aktiv; ein neues Tuning deaktiviert die vorherige (bleibt als Historie); zusätzlich per Wartungsbefehl abschaltbar. Die Regel „aus `parameter.json` entfernt → inaktiv“ gilt nur für `origin = 'parameter'`.
       - **Tuning-Metadaten** in `model_configs` (nur bei `origin = 'tuned'`): `tuned_at`, `tuning_data_end`, `tuning_search_space` (JSON-Kopie des verwendeten Suchraums), `tuning_best_val_loss`, `tuning_trials`. Über `config_id` ist für jede Version und das aktive Modell erkennbar, ob es aus einem Tuning stammt.
       - **Suchraum** in `parameter.json` (eigener Abschnitt; Startwerte = bisheriger Suchraum aus dem Code).
       - **Datenbasis:** Tuning nur auf Train/Val, nie auf dem Holdout (faire Auswahl über den Holdout-RMSE, 7c).
       - **Einheitlicher Netzaufbau:** Tuning und Training nutzen denselben Aufbau (19c). `optimizer` und `learning_rate` werden Teil jeder Konfiguration (Standard `adam` / 0.001 wie bisher).
       - Der Schalter `use_hp_tuning` entfällt (ersetzt durch die Option der Forecast-Pipeline); der Import wird auf `keras_tuner` umgestellt.
       - **Zusatz (2026-12-08, Rückfrage im Review):**
         - **Erst-Training:** Eine aktive Konfiguration ohne Version (neue Konfiguration, Asset neu mit `forecast_flag = true`, Start mit leerem `models/`) wird im Schritt „Forecast/Refit“ erstmalig trainiert, mit demselben Verfahren wie ein Refit (19d). Die Standardkonfigurationen werden damit bei jedem Lauf ohne Tuning erstellt bzw. aktualisiert.
         - **Steuerung über Optionen:** `--ticker <T…>` (nur die genannten Assets), `--force-refit` (Neutraining auch ohne neue Daten; neue Versionen, nichts wird überschrieben), `--tune <T…>` (Tuning für die genannten Assets). Ohne Option: alle Assets mit `forecast_flag = true`, Training nur bei Bedarf, kein Tuning.
         - **Zusatz (2026-12-19, AP 11b, Nutzer):** `--tune-all` tuned alle Assets mit `forecast_flag = true`, ohne die Ticker aufzuzählen (schließt `--tune <T…>` aus). Je getuntem Asset entstehen im selben Lauf zwei bewertete Modelle (Standardkonfiguration und getunte Konfiguration); ausgewählt wird nach Holdout-RMSE. Jeder Tuning-Aufruf erzeugt eine neue getunte Konfiguration; die laufende Aktualisierung erfolgt ohne Tuning-Option.
         - Der Ablauf je Asset (Refit bzw. Erst-Training → Bewertung → Auswahl → Full-Fit → Prognose) bleibt immer vollständig; es gibt keine einzeln aufrufbaren Stufen und damit keine Zwischenzustände. Verworfen: zusätzliche Einzelstufen (`--only-refit`, `--only-forecast`).
     - Keine Abweichung im Regressionssinn (Tuning ist in `main` ausgeschaltet).
     - Verworfen: A (Tuning nicht migrieren); C (Tuning beim Training wie `main`, widerspricht unveränderlichen Konfigurationen); Tuning als Skript außerhalb beider Pipelines; eine Pipeline mit Stufen-Optionen.
     - **Auswirkungen auf bestehende Entscheidungen** (dort vermerkt): 5a (Schritt „Forecast/Refit“ liegt in der Forecast-Pipeline), 6c (Konfigurationen auch aus dem Tuning), 9 (`pipeline_runs.pipeline`), 14 (zwei Pipeline-Einstiegspunkte).
     - 🏛️ **Langfristige Auswirkung (Architektur/Datenmodell, mittel):** Zwei getrennte Pipelines für Daten und Modelle mit eigenem Rhythmus; `model_configs` erhält Herkunft und Tuning-Metadaten sowie `optimizer`/`learning_rate`; `pipeline_runs` erhält die Spalte `pipeline`.
   - **19f – Datumsachse der Prognose und Zuordnung im Backtest (K-13):**
     - **Ausgangslage [V]:** `predict` legt die Prognose auf Werktage `freq="B"` ab dem Folgetag (`core/models.py:279-287`). Das Modell lernt auf Handelstagen (18a); Schritt h ist der h-te nächste Handelstag. Jeder Börsenfeiertag im Horizont verschiebt die Zuordnung um einen Tag (bei 90 Werktagen typischerweise 1–3 Tage am Ende [A]). Ein Join auf `target_date` vergleicht danach mit dem falschen Schritt. Holdout-Prognosen sind nicht betroffen (Handelstage bekannt). `forecasts` enthält `horizon_step` und `target_date` (Frage 7).
     - **Entscheidung – Alternative A (`horizon_step` maßgeblich):**
       - `kind='future'`: `target_date` bleibt ein Werktag wie in `main`; dient der Anzeige (Zukunftslinie, zukünftige Portfoliorendite) und ist über alle Assets einheitlich.
       - Der Out-of-Sample-Backtest verbindet Schritt h mit dem h-ten tatsächlichen Handelstag des Assets nach `as_of_date` (Fensterfunktion `ROW_NUMBER()` in der Backtest-View; SQLite ≥ 3.25, vorhanden 3.45.3).
       - `kind='holdout'`: `target_date` = tatsächlicher Handelstag.
       - Keine neue Abhängigkeit.
     - Bewusste Abweichung von `main` (FUNCTION_MATRIX A-18). Integrationstest: synthetische Kurse mit Feiertag im Horizont; Schritt h wird dem h-ten Handelstag zugeordnet.
     - Verworfen: B (Join auf `target_date` wie `main`); C (Börsenkalender-Bibliothek mit Zuordnung Asset → Börse).
     - 🏛️ **Langfristige Auswirkung (gering):** `target_date` hat bei `future` nur Anzeigecharakter; maßgeblich für die Bewertung ist `horizon_step`. Der Backtest ist als View mit Fensterfunktion definiert.
   - **19g – Zufalls-Seed je Konfiguration (K-14):**
     - **Ausgangslage [V]:** Weder `main` noch `013` setzen einen Seed (keine Fundstelle `seed` in den `.py`-Dateien von `main`). Startgewichte, Dropout, Mischung in `fit` und Versuchsauswahl im Tuning sind damit zufällig. Installiert: TensorFlow 2.17.0, Keras 3.4.1 (`keras.utils.set_random_seed`; volle Bit-Gleichheit nur zusätzlich mit `tf.config.experimental.enable_op_determinism()`, langsamer). CLAUDE.md §8 verlangt dokumentierte Seeds; 19d setzt Reproduzierbarkeit voraus.
     - **Entscheidung – Alternative A (Seed je Konfiguration):**
       - Jede Konfiguration hat einen `seed`, gespeichert in `model_configs`. Standardkonfigurationen: Standardwert aus `parameter.json`, je Konfiguration überschreibbar. Getunte Konfigurationen übernehmen den Seed des Tuning-Laufs.
       - Der Seed wird vor jedem Fit (Bewertungsversion, Full-Fit) und beim Tuning gesetzt.
       - Ein geänderter Seed ergibt eine neue Konfiguration (Unveränderlichkeit, Frage 5).
       - `enable_op_determinism` wird nicht standardmäßig aktiviert; Restunterschiede werden in Tests über Toleranzen abgefangen und dokumentiert.
     - Keine fachliche Abweichung von `main`. Tests: gleicher Seed → identische Startgewichte (U); zwei Trainings auf kleinen synthetischen Daten mit wenigen Epochen → RMSE innerhalb einer festgelegten Toleranz (I); Seed und Parameter im Test dokumentiert.
     - Verworfen: B (globaler Seed, nur in `model_versions` mitgeschrieben); C (Seed nur in Tests).
     - 🏛️ **Langfristige Auswirkung (gering):** `model_configs` erhält `seed`; jede Version ist aus Konfiguration und Daten reproduzierbar.
   - **19h – Standardkonfigurationen: Deklaration und Lebenszyklus (K-15):**
     - **Ausgangslage [V]:** `main` kennt eine globale Konfiguration je Lauf (`parameter.json`: `model`, `target_col`, `feature_cols`, `model_start`, `prediction_days`, `train_ratio`, `scaler`, `sequence_length`, `patience`, `epochs`, `batch_size`, `n_layers`, `neurons`, `drop_rates`, `drop_rates_recurrent`, `dense_activation`; dazu `refit_epochs`, `use_hp_tuning`, `use_model_training`). Q5 verlangt mehrere unveränderliche Konfigurationen je Asset, 6c deren Definition aus `parameter.json`; wann eine Konfiguration „aktiv“ ist, war offen. Featurenamen in `main` aus `constant.json` (`RSI` …), in `013` Spaltennamen `rsi`, `atr`, `obv`, `macd`, `return_vola` usw. `prediction_days` bestimmt das Bewertungsfenster (19a) und muss für einen fairen Vergleich (5e) global sein; die Zielspalte ist nach Q1/Q3b immer der Kurs nach `quote_id`.
     - **Entscheidung – Alternative A (benannte Liste mit gemeinsamen Standardwerten):**
       - **Deklaration:** Block mit Standardwerten und Liste von Konfigurationen in `parameter.json`; jede Konfiguration hat einen eindeutigen `name` und überschreibt nur Abweichungen.
       - **Inhalt je Konfiguration:** Modelltyp, Features (Spaltennamen aus `price_features`/`return_features`, Reihenfolge maßgeblich), `sequence_length`, `train_ratio`, Scaler, Netz-Hyperparameter (19c), `optimizer`, `learning_rate`, `epochs`, `patience`, `batch_size`, `data_start` (ersetzt das globale `model_start`), `seed` (19g).
       - **Global:** `prediction_days` und die Zielspalte (Kurs nach `quote_id`); die Zielspalte wird je Konfiguration als Metadatum gespeichert.
       - **Geltungsbereich:** Jede Standardkonfiguration gilt für alle Assets mit `forecast_flag = true`; je Asset und Konfiguration eine Zeile in `model_configs`, angelegt beim ersten Lauf der Forecast-Pipeline.
       - **Identität:** Fingerabdruck (Hash) der vollständigen, normalisierten Definition. Gleicher Name und Fingerabdruck → bestehende Konfiguration; geänderter Fingerabdruck → neue Konfiguration, die alte wird inaktiv (Historie). Geänderte Standardwerte wirken auf alle Konfigurationen, die sie nicht überschreiben.
       - **Entfernen:** Name nicht mehr in der Liste → `is_active = false`, nichts wird gelöscht. Gilt nur für `origin = 'parameter'` (19e).
       - **Vorlauf:** Zeilen mit fehlenden Feature- oder Zielwerten werden vor dem Training verworfen und protokolliert (wie 18b).
       - **Startzustand:** eine Konfiguration `default` aus den heutigen Werten (Features `rsi`, `atr`, `obv`, `macd`); `model_configs` ist anfangs leer (6) und wird beim ersten Lauf gefüllt.
     - Keine fachliche Abweichung im Regressionssinn. Unit-Tests: Zusammenführen der Standardwerte; Fingerabdruck stabil bzw. geändert; Entfernen deaktiviert; `prediction_days` je Konfiguration wird abgelehnt.
     - Verworfen: B (geänderte Definition unter bestehendem Namen ablehnen); C (Konfigurationen je Asset in `parameter.json`).
     - 🏛️ **Langfristige Auswirkung (Datenmodell/Konfiguration, mittel):** `model_configs` erhält `name`, `fingerprint`, `is_active`; die globalen Modellparameter in `parameter.json` werden durch Standardwerte plus Konfigurationsliste ersetzt.
   - **19i – Änderung des Prognosehorizonts `prediction_days` (K-16, Nachtrag 2026-12-09):**
     - **Ausgangslage [V]:** `prediction_days` steht in `config/parameter.json` (90; Datei gitignored, nicht versioniert) und wird von `BaseModel.__init__` gelesen (`core/base_model.py:12-13`). Der Wert bestimmt den Holdout (`prediction_days + sequence_length`, `core/base_model.py:44`), das Bewertungsfenster (`core/models.py:227`) und den Prognosehorizont (`core/models.py:274, 284`). Das Netz des `OneStepLSTM` hängt nicht davon ab (rekursive 1-Schritt-Prognose); die horizontabhängige Dense-Schicht gibt es nur im entfallenden `MultiStepLSTM` (`core/models.py:545`). Nach 19h ist der Wert global und nicht Teil des Fingerabdrucks. Offen war, was bei einer Änderung geschieht: kein Refit-Auslöser (F-09.04), Kandidaten mit unterschiedlichen Bewertungsfenstern in der Auswahl (F-09.06), der verwendete Wert ist nachträglich nicht feststellbar. Der RMSE einer rekursiven Prognose wächst mit dem Horizont; Kennzahlen unterschiedlicher Horizonte sind nicht vergleichbar.
     - **Entscheidung – Alternative A (Horizont ist Teil des Bewertungskontexts, nicht der Konfiguration):**
       - `model_versions` speichert den bei der Bewertung verwendeten `prediction_days` ausdrücklich (eigene Spalte, zusätzlich zu `eval_n_obs`); die Full-Fit-Version übernimmt ihn von der bewerteten Version.
       - Refit-Auslöser (F-09.04) zusätzlich: Horizont der neuesten Version ≠ aktueller `prediction_days` → Neutraining beim nächsten Lauf der Forecast-Pipeline, ohne `--force-refit`.
       - Modellauswahl (F-09.06): nur Kandidaten mit Horizont = aktueller `prediction_days`.
       - Konfigurationen bleiben unverändert (kein neuer Fingerabdruck, keine Aufspaltung der Historie).
       - Mindesthistorie: Reichen die Zeilen ab `data_start` nicht für Holdout (`prediction_days + sequence_length`) plus Train/Val, wird die Konfiguration für das Asset übersprungen und protokolliert, kein Abbruch. Die Mindestgröße für Train/Val wird bei der Umsetzung festgelegt.
       - Bestehende `forecasts` bleiben gültig (Zuordnung über `horizon_step`, 19f). Das Dashboard zeigt und aggregiert nur die neueste `future`-Prognose je Asset; historische Kennzahlen werden nur innerhalb desselben Horizonts verglichen (Block C).
     - Keine fachliche Abweichung von `main` (dort kein Mechanismus). Tests: Änderung des Horizonts löst Refit aus (U); Auswahl ignoriert Versionen mit anderem Horizont (U, SQL gegen synthetische Metadaten); zu kurze Historie wird übersprungen und protokolliert (U).
     - Verworfen: B (`prediction_days` im Fingerabdruck; erzeugt neue Konfigurationen ohne Modelländerung); C (nur Dokumentation, manuell `--force-refit`; fehleranfällig, nicht prüfbar).
     - 🏛️ **Langfristige Auswirkung (gering):** zusätzliche Spalte in `model_versions`; der Horizont lässt sich ohne Eingriff in die Konfigurationen ändern, um den Preis eines einmaligen Neutrainings aller Prognose-Assets.
   - **Status:** nur festgehalten, für eine spätere Implementierung vorgesehen; noch nichts umgesetzt.
   - 🏛️ **Langfristige Auswirkung (gesamt, mittel):** Holdout-Bewertung und Skalierung werden methodisch korrigiert (A-15, A-16), Netzaufbau und Konfiguration vollständig wirksam (A-17), jede Version ist reproduzierbar (Neutraining, Seed), Modelle entstehen in einer eigenen Forecast-Pipeline mit optionalem Tuning; Backtest-Zuordnung über `horizon_step` (A-18).
20. ✅ **BEANTWORTET (2026-12-09 bis 2026-12-11) – Funktionsmatrix Block C (FUNCTION_MATRIX Kap. 5, K-17 bis K-23) und Anmerkungen aus dem Review:** Detailentscheidungen zu Portfolio, Dashboard und Querschnitt.
   - **20a – Portfoliotyp Gleichgewichtung entfällt (Review-Anmerkung, 2026-12-09):**
     - **Ausgangslage [V]:** `main` bietet vier Portfoliotypen an: Min-Varianz, Max-Sharpe, Custom und Gleichgewichtung (`get_equal_weights`, `core/portfolio_generator.py:117-122`; `constant.json["port_keys"]["equal"]`; `main:core/dashboard_adapter.py:907-911`). Unabhängig davon starten beide Optimierer mit einer Gleichgewichtung als Startwert für SLSQP (`_init_params`, `core/portfolio_generator.py:19-33`).
     - **Entscheidung:** Der Portfoliotyp Gleichgewichtung entfällt im Zielbild. Es bleiben Min-Varianz, Max-Sharpe und Custom. `get_equal_weights` und der Schlüssel `equal` in `port_keys` entfallen.
     - Der **Startwert der Optimierer** (Gleichgewichtung in `_init_params`) bleibt unverändert; er ist kein Portfoliotyp, sondern nur ein technischer Startpunkt.
     - Bewusste Abweichung von `main` (FUNCTION_MATRIX A-22).
     - 🏛️ **Langfristige Auswirkung (gering):** ein Portfoliotyp weniger in Auswahl, Gewichtstabelle, Kennzahlen und Long-Positionen.
   - **20b – Portfolio: Renditebasis bei Lücken und unterschiedlicher Historie (K-17, 2026-12-11):**
     - **Ausgangslage [V]:** `main` filtert die Renditen auf den Reglerzeitraum, verwirft die erste Zeile und setzt danach alle NaN auf 0, bevor optimiert, die Portfoliorendite gebildet und die Kennzahlen berechnet werden; die Benchmark wird ebenso behandelt (`_filter_time_range`, `_return_cleaning`, `main:core/dashboard_adapter.py:892-902, 1142-1158`). Auf echten Handelstagen (Q18a) ist 0 am Börsenfeiertag eines Assets korrekt. Vor dem ersten Kurs eines Assets erzeugt 0 dagegen eine scheinbar risikolose Phase. Referenzdaten (`data/raw/stock_returns.csv`): 15 von 36 Assets beginnen nach 2020-01-02, das späteste (PEML.DE) am 2024-10-08. Min-Varianz über den vollen Zeitraum nach `main`-Logik gibt PEML.DE 58,7 % (spät notierte Assets zusammen 65,8 %), im gemeinsamen Fenster ab 2024-10-08 4,6 % (zusammen 4,6 %).
     - **Entscheidung – Variante A (gemeinsames Fenster):**
       - Fensterstart = spätester erster gültiger Renditetag der gewählten Bestandteile, frühestens der Start des Reglers; Fensterende = Ende des Reglers.
       - Das Fenster gilt für die gesamte Portfolio-Sektion: Optimierung von Min-Varianz und Max-Sharpe, historische Portfoliorendite und Kennzahlen aller drei Portfoliotypen (einschließlich Custom) sowie Benchmark-Linie und Benchmark-Zeile.
       - Nicht betroffen: Custom-Gewichte (Eingabe des Nutzers), tatsächliche Gewichte und Long-Positionen (`get_actual_invest` nutzt keine Renditen, `core/portfolio_generator.py:124-141`), Market-Sektion (jedes Asset mit eigener Historie). Die zukünftige Portfoliorendite schließt am Fensterende an (K-18).
       - Innerhalb des Fensters NaN → 0 wie in `main` (Börsenfeiertage einzelner Assets).
       - Wurde gekürzt, zeigt das Dashboard einen Hinweis mit tatsächlichem Start und dem Asset, das ihn bestimmt.
       - Kein gemeinsamer Tag im Fenster: keine Berechnung, leere Ausgaben mit Hinweis (analog A-20).
       - Fensterbestimmung als reine Funktion im Portfolio-Modul, nicht im Callback.
     - Bewusste Abweichung von `main` (FUNCTION_MATRIX A-23); wirkt nur bei unterschiedlichen Historien der Bestandteile. Tests: U mit synthetischen Reihen unterschiedlicher Länge (Fensterstart, NaN → 0 an Feiertagen, kein gemeinsamer Tag); R gegen `main` nur für Auswahlen mit gleicher Historie, dort identisch.
     - Verworfen: B (paarweise Kovarianz über vorhandene Daten; Matrix nicht sicher positiv semidefinit, Kennzahlen über unterschiedliche Zeiträume); C (wie `main`; belegt verzerrte Gewichte); Gewichte im Fenster, Performance über den vollen Reglerzeitraum mit 0 vor dem ersten Kurs (Anteil wirkt wie Bargeld, Rendite und Vola zu niedrig, Gewichte und Kennzahlen auf unterschiedlichen Zeiträumen).
     - 🏛️ **Langfristige Auswirkung (gering):** Ein spät notiertes Asset verkürzt das Fenster für alle Bestandteile (Referenzdaten: 1.601 → 358 Tage); der Hinweis macht das sichtbar, der Nutzer kann das Asset abwählen.
   - **20c – Zukünftige Portfoliorendite aus `forecasts` (K-18, 2026-12-11):**
     - **Ausgangslage [V]:** `main` erzeugt die Prognose beim Dashboard-Start und bildet Log-Renditen nur innerhalb der Prognosereihe; `calculate_returns` verwirft die erste Zeile, der Schritt vom letzten Ist-Kurs zur ersten Prognose fehlt (`misc/utils.py:42-53, 381-383`). Gewichte aus den historischen Renditen (5g); `get_returns` summiert mit `sum(axis=1)`, NaN zählt als 0 (`core/portfolio_generator.py:35-53`); die Zukunft enthält nur Daten nach dem letzten historischen Datum, die kumulierte Linie setzt am letzten historischen Wert an (`main:core/dashboard_adapter.py:956-962`). Ohne jede Prognose ergäbe sich eine flache Linie aus Nullen. Offenes Detail aus 5g (Assets ohne Prognose).
     - **Entscheidung:**
       - **(a) Schritt 1 ab dem Ist-Kurs:** je Asset r₁ = ln(F₁ / Ist-Kurs am `as_of_date`), danach rₕ = ln(Fₕ / Fₕ₋₁). Ist-Kurs = Kurs nach `quote_id` in EUR aus `price_features`, dieselbe Größe wie die Zielspalte (F-07.01).
       - **(b) Zuordnung über `target_date`:** je Asset die neueste `future`-Prognose (19i). Die Asset-Renditen werden über `target_date` (Werktag, 19f) zusammengeführt; verwendet werden nur Schritte mit `target_date` > Fensterende (wie `main`). Eine Prognose mit `as_of_date` vor dem letzten Kursdatum des Assets wird verwendet und im Dashboard mit ihrem `as_of_date` gekennzeichnet; ihre Schritte bis zum Fensterende entfallen, die erste verwendete Rendite bezieht sich auf die eigene Vorgängerprognose. Die Zukunftslinie wird nur gezeigt, wenn das Reglerende auf dem Datenrand (neuester Kurs der Zeitachse) liegt; sonst keine Zukunftslinie, mit Hinweis.
       - **(c) Variante C1 – Assets ohne Prognose:** Beitrag 0, keine Umverteilung der Gewichte (wie `main`); der prognostizierte Gewichtsanteil je Portfoliotyp wird ausgewiesen. Gilt auch für Tage, an denen der Horizont eines Assets bereits geendet hat. Hat kein Bestandteil eine Prognose, wird keine Zukunftslinie gezeigt.
       - Unverändert wie `main`: Gewichte je Portfoliotyp aus der Historie bzw. der Custom-Eingabe, Umschalter optimale/tatsächliche Gewichte, gestrichelte Linie, keine Kennzahlen für die Zukunft. Berechnung als reine Funktion im Portfolio-Modul; Daten über eine Lese-View (neueste `future`-Prognose je Asset mit Ist-Kurs am `as_of_date`).
     - Bewusste Abweichung von `main` (FUNCTION_MATRIX A-24): Schritt 1, keine Zukunftslinie ohne Prognose oder bei Reglerende vor dem Datenrand. Tests: U mit synthetischen Prognosen (Schritt 1, abweichende `as_of_date`, Asset ohne Prognose, kein Asset mit Prognose, Reglerende vor dem Datenrand); keine Regression der Werte gegen `main` (A-11).
     - Verworfen: Verhalten wie `main` für Schritt 1; veraltete Prognosen wie „keine Prognose“ behandeln (nach jedem Datenlauf ohne Forecast-Lauf verschwände die Zukunftslinie); C2 (Umnormierung auf Assets mit Prognose, überzeichnet bei kleinem Anteil); C3 (Zukunftslinie nur bei vollständiger Prognose, bei gemischten Portfolios praktisch nie sichtbar).
     - 🏛️ **Langfristige Auswirkung (gering):** Die Zukunftslinie ist an den Ist-Kurs angeschlossen und als Teilaussage gekennzeichnet; keine Persistenz von Portfolio-Prognosen.
   - **20d – Gewichte: ungültige Eingaben und Fehlerfälle (K-19, 2026-12-11):**
     - **Ausgangslage [V]:** (a) Custom Weights werden in der Anzeige mit Toleranz 0,001 geprüft (`main:core/dashboard_adapter.py:824-852`), gehen aber unverändert in Rendite, Kennzahlen und Long-Positionen ein (`:889-890, 910`); neue Bestandteile starten mit 0, Custom hat nach der Auswahl meist die Summe 0 (flache Linie). Die Umverteilung beim Entfernen normiert selbst auf 1 (`:813-817`). (b) `opt.success` wird nicht geprüft (`core/portfolio_generator.py:63-73, 83-93`); an den Referenzdaten 0 Fehlschläge bei 400 Zufallsauswahlen. (c) Ein einzelner Bestandteil ergibt mit SLSQP korrekt Gewicht 1,0 (`success = True`). (d) Optimierte Gewichte werden auf 3 Stellen gerundet und gerundet weiterverwendet; Summe z. B. 1,001 bzw. 0,999.
     - **Entscheidung:**
       - **(a)** Custom wird nur berechnet, wenn die Summe innerhalb der Toleranz 0,001 liegt; sonst keine Linie, keine Kennzahlenzeile, keine Gewichte und Long-Positionen für Custom. Die Validierungsmeldung bleibt der Hinweis. Keine automatische Normierung.
       - **(b)** `success = false` oder nicht-endliche Gewichte: protokollieren, den Typ nicht anzeigen (Linie, Zeile, Gewichte, Long-Positionen), Hinweis im Dashboard; kein Abbruch, die übrigen Typen bleiben sichtbar.
       - **(c)** Kein Sonderfall für einen einzelnen Bestandteil.
       - **(d)** Gerechnet wird mit ungerundeten Gewichten; gerundet wird nur in der Anzeige.
     - Bewusste Abweichung von `main` (FUNCTION_MATRIX A-25). Tests: U für Summe außerhalb der Toleranz, simuliertes `success = false`, ungerundete Gewichte; R gegen `main` für die Gewichte mit Toleranz 0,001.
     - Verworfen: automatische Normierung der Custom Weights (verändert Eingaben stillschweigend); Sonderfall für einen Bestandteil (SLSQP liefert bereits das richtige Ergebnis).
     - 🏛️ **Langfristige Auswirkung (gering):** Angezeigte Portfolios sind immer voll investiert und gültig optimiert.
   - **20e – Tabellen-Styling (K-20, 2026-12-11):**
     - **Ausgangslage [V]:** `main` hat ein statisches Grundstyling für alle fünf Tabellen (`_styled_table`, `main:core/dashboard_adapter.py:1199-1257`: Kopfzeile, Zellen, Zebra, Hover, Asset-Spalte) und eine zentrale Konfiguration je Tabelle (`:67-110`) mit drei Stilarten: divergierend in 7 Stufen über `filter_query`, Heatbar für Gewichte, Volatilitätsskala in 7 Stufen (`:1259-1441`); ein gemeinsamer Callback für vier Tabellen (`:1028-1070`). Dieser Callback ersetzt `style_data_conditional` vollständig, Zebra und Hover gehen dabei verloren; die Heatbar-Spalten der Gewichtstabelle sind als feste Texte eingetragen (einschließlich `EQUAL WEIGHTS`). `013`: `PerformanceTableStyler` (`dashboard/styles/table_styles.py`) mit vereinfachten Stilarten, fest verdrahteten Spalten, nur für die Market-Tabelle; Styler wird in die Callbacks der Sektion injiziert (`app.py:25`, `dashboard/callbacks.py:28-33`).
     - **Entscheidung:**
       - Struktur aus `013` (Styling-Modul unter `dashboard/styles/`, Styler in die Sektions-Callbacks injiziert), Stilarten aus `main` (divergierend, Heatbar, Volatilitätsskala); die vereinfachten Stilarten aus `013` entfallen.
       - Konfiguration je Tabelle (Spalte → Stilart) wie `main`; Spaltennamen aus `constant.json["dashboard"]`, Gewichtsspalten aus `port_keys`; keine fest verdrahteten Spaltennamen.
       - Gemeinsame Tabellenfabrik für das statische Grundstyling aller fünf Tabellen einschließlich Backtesting.
       - Ein Styling-Callback je Tabelle, registriert über eine gemeinsame Funktion in den Callbacks der jeweiligen Sektion.
       - Die Callback-Ausgabe enthält Grundstyles (Zebra, Hover) und dynamische Styles.
       - **Verbesserungen der Stilarten (Rückfrage des Nutzers, 2026-12-11):**
         - S1: Stufen als halboffene Intervalle; 0 und Werte nahe 0 neutral. In `main` sind die Intervalle geschlossen, 0 erfüllt die letzte rote und die erste grüne Stufe.
         - S2: divergierende Skala bleibt relativ zur aktuellen Tabelle und wird als relativ gekennzeichnet (Legende oder Tooltip); keine festen Schwellen.
         - S3: Korrelation zur Benchmark nicht rot/grün, sondern neutral nach Betrag eingefärbt (eine Farbe).
         - S4: Heatbar-Länge proportional zum Gewicht (absolute Skala 0–100 %), statt Normierung min → max mit Mindestlänge 12 %; Spalten sind damit vergleichbar.
         - S5: gefärbte Zellen in normaler Schriftstärke; fett nur Asset-Spalte und Kopfzeile.
         - S6: Zahlenformat über die `columns`-Definition der DataTable: Rendite und Vola einheitlich in Prozent mit Einheit, Renditen mit Vorzeichen, Sharpe und Korrelation als Zahl; gerechnet wird ungerundet, gerundet nur in der Anzeige (wie 20d (d)). In `main` stehen Renditen ×100 ohne Einheit, die Vola als Anteil (`main:core/dashboard_adapter.py:977-979`).
         - S7: Rot/Grün bleibt; Unterscheidbarkeit bei Rot-Grün-Schwäche über das Vorzeichen aus S6.
     - Keine fachliche Abweichung von `main` (nur Darstellung; S6 ändert die angezeigte Einheit der Vola, nicht die Berechnung). Tests: U für die Konfigurationsauflösung (Spalten aus `port_keys`, unbekannte Spalten werden ignoriert) und die Stufenbildung (0 neutral, Randwerte genau einer Stufe zugeordnet, Heatbar proportional); M Sichtprüfung.
     - Verworfen: `PerformanceTableStyler` aus `013` unverändert erweitern (vereinfachte Stilarten weichen vom Erscheinungsbild in `main` ab); ein gemeinsamer Callback für alle Tabellen wie `main` (koppelt die Sektionen).
     - 🏛️ **Langfristige Auswirkung (gering):** neue Tabellen werden über einen Konfigurationseintrag gestylt.
   - **20f – Zeitraumregler (K-21, 2026-12-11):**
     - **Ausgangslage [V]:** `main` hat drei Regler (Market, Portfolio, Technical; `main:core/dashboard_adapter.py:169, 223, 296`) über den Positionsindex der Datumsachse des jeweiligen Datensatzes mit Jahresmarken (`:1082-1092, 1142-1149`). Das setzt eine gemeinsame Datumsachse voraus, die es nach 18a nicht mehr gibt. `013` hat einen Regler (Market) auf Unix-Zeitstempeln mit Schritt 1 Tag (`dashboard/layout_data.py:24-56`); hin über `pd.Timestamp.timestamp()` (naiv = UTC), zurück über `datetime.fromtimestamp` (lokale Zeit, `core/dashboard_adapter.py:126-129`): in UTC+1 ohne Folgen, westlich von UTC um einen Tag verschoben (9.7). Wertebereich über `lru_cache` einmalig je Prozess.
     - **Entscheidung:**
       - Drei Regler wie `main` (Market, Portfolio, Technical), erzeugt über eine gemeinsame Funktion; Technical wirkt wie in `main` auf Kurs/SMA und MA-Strategie, nicht auf das Histogramm.
       - Zeitstempel wie `013`; Umrechnung in beide Richtungen durchgehend in UTC über eine gemeinsame Hilfsfunktion; kein `datetime.fromtimestamp`.
       - Wertebereich = frühestes bis spätestes Datum in `return_features` über alle Assets, unabhängig von der Auswahl; Lücken einzelner Assets behandeln die Sektionen selbst (Portfolio: 20b).
       - Wertebereich aus dem Dashboard-Cache (F-13.02) statt `lru_cache`; Layout als Funktion, damit der Bereich nach einem neuen Lauf beim Neuladen der Seite stimmt; Vorbelegung voller Bereich.
       - „Reglerende am Datenrand“ (20c) = oberer Reglerwert gleich Maximum des Bereichs.
       - Textanzeige des gewählten Zeitraums je Sektion (wie `build_dash_annotation` in `013`).
     - Keine fachliche Abweichung von `main` (andere Kodierung, technische Korrektur der Zeitzone). Tests: U für die Umrechnung (Datum → Zeitstempel → Datum unverändert, auch bei gesetzter Zeitzone `TZ` westlich von UTC) und den Wertebereich nach einem neuen Lauf; M.
     - Verworfen: Positionsindex wie `main` (bräuchte eine künstliche gemeinsame Achse); ein globaler Regler (verliert unabhängige Zeiträume je Sektion); Wertebereich je Auswahl (Regler springt bei Auswahländerung).
     - 🏛️ **Langfristige Auswirkung (gering):** Regler sind unabhängig vom Handelskalender und von der Zeitzone des Servers.
   - **20g – Konfiguration: Vorlage, Prüfung, `get_data` (K-22, 2026-12-11):**
     - **Ausgangslage [V]:** `parameter.json` ist gitignored (`.gitignore:9`), versioniert sind nur `constant.json` und `exchange_rates.json`; die Datei enthält keine Secrets (§3.1). Der Umbau aus F-X.05 wäre damit nirgends versioniert. `read_json` liest relativ zu `os.getcwd()` und gibt bei fehlender Datei nach einem Log-Eintrag `None` zurück (`misc/utils.py:14-26`); 38 Aufrufe, teils auf Modulebene; Werte werden ungeprüft gelesen. `get_data` überspringt in `main` den Datenabruf (`RunPipeline.py`). In `.venv` sind weder `pydantic` noch `jsonschema` installiert.
     - **Entscheidung:**
       - **(a) Versionierte Vorlage** `config/parameter.example.json` mit allen Schlüsseln und neutralen Standardwerten; sie dokumentiert den Aufbau der Konfiguration. `parameter.json` bleibt lokal und gitignored und ist die einzige Datei, die die Anwendung liest. Fehlt sie, bricht der Start mit einem Hinweis auf die Vorlage ab; kein automatisches Kopieren.
       - **(b) Zentrales Laden und Prüfen:** ein Konfigurationsmodul lädt `parameter.json` und `constant.json` einmal, Pfad relativ zum Projekt, prüft und übergibt die Werte an die Einstiegspunkte. Prüfung mit Standardbibliothek, ohne neue Abhängigkeit:
         - Pflichtschlüssel und Typen; alle Schlüssel sind Pflicht, keine Ersatzwerte im Code (wie 19c).
         - Unbekannte Schlüssel sind ein Fehler (Tippfehler, entfallene Schlüssel wie `env`, `base_end`, `get_data`).
         - Regeln über mehrere Werte: `data_start` ≥ `base_start` je Konfiguration; `prediction_days` nur global; Konfigurationsnamen eindeutig; Prognose-Ticker ⊆ `ticker`, Benchmark nicht zulässig; MA-Grid-Grenzen aufsteigend, kurz < lang; `display_name_field` aus der zulässigen Menge.
         - Prüfungen gegen die Datenbank (z. B. Feature-Spalten) bleiben beim jeweiligen Schritt.
         - Abbruch vor dem ersten Schreibzugriff mit allen gefundenen Fehlern auf einmal, in allen drei Einstiegspunkten (`run_pipeline.py`, `run_forecast_pipeline.py`, `app.py`).
         - Neuer Code nutzt das Konfigurationsmodul; die `read_json`-Aufrufe im Altcode entfallen mit der Altcode-Bereinigung (F-X.09).
       - **(c) `get_data` entfällt ersatzlos.** Eine spätere Option `--skip-fetch` ist möglich, aber nicht vorgesehen.
     - Keine fachliche Abweichung von `main`. Tests: U je Prüfregel (Regelverstoß wird gemeldet, mehrere Fehler zugleich); U, dass die versionierte Vorlage die Prüfung besteht (Vorlage und Prüfung bleiben synchron).
     - Verworfen: `parameter.json` versionieren (persönliche Werte im Repository); automatisches Kopieren der Vorlage (stilles Arbeiten mit Beispielwerten); `pydantic`/`jsonschema` (neue Abhängigkeit, Prüfumfang gering); Option `--skip-fetch` (kein Bedarf, Tests laufen gegen eine Test-DB).
     - 🏛️ **Langfristige Auswirkung (gering bis mittel):** Der Aufbau der Konfiguration ist versioniert und wird bei jedem Start geprüft; Konfigurationsfehler fallen vor dem ersten Schreibzugriff auf.
   - **20h – Einstiegspunkte und Test-Infrastruktur (K-23, 2026-12-11):**
     - **Ausgangslage [V]:** `app.py` ruft `load_dotenv()` und `create_app()` beim Import auf (`app.py:11-12, 30`); `run_pipeline.py` lädt keine `.env`, `get_engine` wirft ohne `DB_TYPE` einen `ValueError`; Standardpfad `db/data.db` relativ zum Arbeitsverzeichnis; modulweite Engine `_ENGINE` (`db/engine.py:6-53`). `core/logging_config.py` konfiguriert das Logging als Import-Nebeneffekt; `run_pipeline.py` verlässt sich darauf. Kein `tests/`, kein `pytest`; `SQLAlchemy` 2.0.45 und `python-dotenv` 1.2.1 installiert, aber nicht in `requirements.txt`. `requirements.txt` ist ein vollständiger `pip freeze` in UTF-16 (130 Pakete, u. a. Jupyter, `pywin32`, `tensorflow-intel`, `alpha_vantage`, `pmdarima`, `sktime`). `data/`, `features/`, `models/`, `db/data.db` sind gitignored; die Referenzdaten aus `main` existieren nur lokal und werden durch einen erneuten Lauf der Altskripte überschrieben.
     - **Entscheidung:**
       - **(a) Einstiegspunkte:** `load_dotenv()`, Logging-Setup und das Laden der Konfiguration (20g) ausdrücklich am Anfang der Startfunktion von `app.py`, `run_pipeline.py` und `run_forecast_pipeline.py`, nicht beim Import; ein Test liest damit nie die `.env`. Der Import-Nebeneffekt in `core/logging_config.py` bleibt, solange Altcode darauf angewiesen ist, und entfällt mit F-X.09. Fehlt `DB_TYPE`: klare Fehlermeldung, kein Standardwert. `SQLITE_PATH`-Standard relativ zum Projekt.
       - **(b) Abhängigkeiten:** `requirements.txt` in UTF-8 nur mit direkten Abhängigkeiten in den Versionen aus `.venv` (u. a. dash, pandas, numpy, scipy, yfinance, tensorflow/keras, keras-tuner, scikit-learn, joblib, plotly, matplotlib, requests, SQLAlchemy, python-dotenv); neu `requirements-dev.txt` mit `pytest`. Altabhängigkeiten entfallen mit den Arbeitspaketen, die ihren Code entfernen (13, 14). Installation von `pytest` im ersten Arbeitspaket.
       - **(c) Test-DB:** Tests unter `tests/` (`unit/`, `integration/`, `regression/`); Fixture in `conftest.py` setzt `DB_TYPE=sqlite` und `SQLITE_PATH` auf `tmp_path`, setzt `_ENGINE` vor und nach jedem Test zurück und legt das Schema an (F-X.01). Schutzprüfung für jeden Test (autouse): zeigt die Engine auf `db/data.db`, schlägt der Test fehl.
       - **(d) Referenzdaten, Variante D1:** Hilfsfunktionen laden `data/` und `features/` (H-01, H-02); fehlen die Dateien, werden R-Tests übersprungen. Versioniertes Prüfsummen-Manifest `tests/regression/reference_manifest.json`; weicht eine Datei ab, schlagen die R-Tests mit Hinweis fehl. Die Dateien bleiben lokal. Empfehlung an den Nutzer: Sicherungskopie von `data/` und `features/` außerhalb des Projekts (nach F-X.09 nicht mehr erzeugbar).
       - **(e) Testmarker:** `regression` (braucht Referenzdaten) und `slow` (ML-Training); schneller Lauf mit `pytest -m "not slow"`. ML-Tests nach 19g: fester Seed, wenige Epochen, Toleranzen.
     - Keine fachliche Abweichung von `main`. Tests: I, dass kein Einstiegspunkt beim Import `.env` lädt oder die DB öffnet; die Schutzprüfung selbst wird mit einem absichtlich auf `db/data.db` gesetzten Pfad geprüft (ohne Verbindung).
     - Verworfen: D2 (nur `skip`, erkennt keine Veränderung der Referenz); D3 (zusätzliche Kopie nach `tests/reference_data/`, Mehraufwand ohne Nutzen gegenüber dem Manifest); vollständiger `pip freeze` als `requirements.txt` (plattformabhängig, Altpakete).
     - 🏛️ **Langfristige Auswirkung (mittel):** Tests laufen isoliert von den echten Daten; Regressionstests sind an den analysierten Referenzstand gebunden.
   - **20i – MA-Strategie im Dashboard: Bezugszeitraum (MIGRATION_PLAN P-03, Rückfrage zu F-05.06, 2026-12-11):**
     - **Ausgangslage [V]:** Die optimierten Fenster sind gegenüber dem Dashboard statisch: `main` optimiert je Lauf von `DataAnalysis.py` über die gesamte Historie bzw. den Trainingsteil; im Zielbild je Datenpipeline-Lauf (4, 4c). Im Dashboard von `main` werden Kurs, SMA-Linien, Position sowie kumulierte Markt- und Strategierendite aus `moving_averages.csv` nur auf den Reglerzeitraum zugeschnitten (`main:core/dashboard_adapter.py:360-367`); die kumulierten Renditen beginnen am Reglerstart also mit dem bis dahin aufgelaufenen Stand. Die Outperformance im Titel stammt aus `optimal_moving_averages.csv` und gilt für den gesamten Optimierungszeitraum (`:380-382, 470`); der Titel der Kursgrafik rechnet Gesamt- und ann. Rendite dagegen für den Reglerzeitraum (`:388-390`). F-12.11 legte den Bezugszeitraum der Berechnung bei Bedarf nicht fest.
     - **Entscheidung – Variante A (wie `main`):**
       - Die optimierten Fenster ändern sich nur mit einem neuen Datenlauf, nie im Dashboard.
       - Position und kumulierte Markt- und Strategierendite werden über die gesamte Historie des Assets berechnet (F-05.04) und im Dashboard nur auf den Reglerzeitraum zugeschnitten.
       - Die Outperformance im Titel kommt aus `ma_strategy` und wird mit ihrem Optimierungszeitraum (`sample_start`–`sample_end`) beschriftet.
       - Der Titel der Kursgrafik zeigt Gesamt- und ann. Rendite wie in `main` für den Reglerzeitraum (F-12.10).
     - Keine fachliche Abweichung von `main` (nur Beschriftung ergänzt). Tests: R für Position und kumulierte Renditen gegen `moving_averages.csv` (wie F-05.04); M für Zuschnitt und Beschriftung.
     - Verworfen: B (Strategie im Reglerzeitraum neu bewerten; neue Fachlogik, mögliche spätere Erweiterung); C (Fenster je Reglerzeitraum im Dashboard neu optimieren; widerspricht 4/4c, Optimierung und Bewertung auf denselben Daten).
     - 🏛️ **Langfristige Auswirkung (gering):** Das Dashboard bleibt bei der MA-Strategie rein darstellend.
   - **20j – Automatisch vergebene IDs und Portabilität (MIGRATION_PLAN P-01, präzisiert 12, 2026-12-11):**
     - **Ausgangslage [V]:** 12 verlangt, dass Tabellen mit automatisch vergebener ID „so definiert [werden], dass beide Datenbanken die ID vergeben“. Eine gemeinsame DDL-Syntax gibt es nicht: `INTEGER PRIMARY KEY` vergibt nur in SQLite automatisch eine ID, `GENERATED BY DEFAULT AS IDENTITY` ist in SQLite ein Syntaxfehler. Betroffen: `assets.asset_id`, `pipeline_runs.run_id`, `model_configs.config_id`, `model_versions.version_id`. Das Schema liegt als SQL-Dateien in `sql/schema/` vor.
     - **Entscheidung – Variante A:** SQL-Dateien wie bisher mit `INTEGER PRIMARY KEY`. Die vier ID-Spalten werden in MIGRATION_PLAN Kap. 2 und als Kommentar in der jeweiligen DDL-Datei als „bei Postgres-Wechsel anpassen“ markiert. Alle übrigen Regeln aus 12 gelten unverändert.
     - Keine fachliche Abweichung von `main`.
     - Verworfen: B (Tabellen als SQLAlchemy-Metadaten; neues Muster neben den SQL-Dateien, ID-Vergabe ohne Postgres-Tests ebenfalls ungeprüft); C (eigener DDL-Satz je Datenbank; doppelte Pflege, ungetestet).
     - 🏛️ **Langfristige Auswirkung (gering):** Ein späterer Postgres-Wechsel (12) erfordert zusätzlich die Anpassung der vier markierten ID-Spalten.
   - **20k – Primärschlüssel von `forecasts` und wiederholte Läufe (MIGRATION_PLAN P-02, präzisiert 7a, 2026-12-11):**
     - **Ausgangslage [V]:** 7 legt den PK (`version_id`, `as_of_date`, `target_date`) fest, 7a verlangt die Speicherung aller Läufe, „auch bei mehreren Läufen am selben Tag“. Läuft die Forecast-Pipeline ohne neue Daten erneut, gibt es keinen Refit (19i); aktive Version und `as_of_date` bleiben gleich, die Prognose hätte denselben Schlüssel. Gleiche Version und gleiche Eingabedaten ergeben dieselbe Prognose (`predict` ohne Zufall). Mit `--force-refit` oder neuen Daten entsteht eine neue Version und damit ein neuer Schlüssel; Holdout-Prognosen entstehen je Version einmal. Sonderfall: Ein Datenlauf am selben Tag mit rückwirkend angepasstem `adj_close` ändert die Eingabewerte, ohne `data_end` zu ändern.
     - **Entscheidung – Variante A:** PK wie 7. Existiert für (`version_id`, `as_of_date`) bereits eine Prognose, wird keine neue erzeugt (`ON CONFLICT DO NOTHING`, Protokolleintrag). Nichts wird überschrieben (7a). Im Sonderfall bleibt die zuerst erstellte Prognose bestehen; eine bewusste Neuprognose erfolgt über `--force-refit` (neue Version).
     - Keine fachliche Abweichung von `main` (dort keine Persistenz). Test: I, ein zweiter Lauf ohne neue Daten erzeugt keine neuen Zeilen und protokolliert das.
     - Verworfen: B (`created_at` im PK; identische Duplikate, jede Abfrage müsste deduplizieren); C (Überschreiben; widerspricht 7a).
     - 🏛️ **Langfristige Auswirkung (gering):** `forecasts` enthält je Version und Stichtag genau eine Prognose.
   - **20l – Abnahme gegen die echte lokale Datenbank (MIGRATION_PLAN P-04, 2026-12-11):**
     - **Ausgangslage [V]:** Die Abnahme jedes AP verlangt einen Lauf der Pipelines (Regel 6). Dieser schreibt in `db/data.db` und ruft Yahoo/FMP mit dem API-Key aus der `.env` auf. CLAUDE.md §7 verbietet Claude den Zugriff auf produktive Datenbanken und Dienste ohne ausdrückliche Freigabe.
     - **Entscheidung – Variante A, Aufgabenteilung:**
       - **Claude:** Umsetzung; alle automatisierten Tests (`pytest` mit U/I/R, inkl. `slow`). Diese laufen auf der temporären Test-Datenbank, mit gefälschtem `FinanceAdapter` und lesend gegen die Referenzdateien in `data/` und `features/` (20h); sie berühren weder `db/data.db` noch Yahoo/FMP. Je AP liefert Claude eine **Abnahme-Checkliste**: Befehle für die Läufe, schreibgeschützte Prüfabfragen auf `db/data.db` mit Sollergebnis und die manuellen Prüfpunkte im Dashboard (M-Tests).
       - **Nutzer:** führt die Läufe (`run_pipeline.py`, ab AP 11 `run_forecast_pipeline.py`, ggf. `run_maintenance.py`), die Prüfabfragen und die M-Tests im Dashboard aus und meldet Ausgaben und Auffälligkeiten.
       - **Claude:** wertet die gemeldeten Ergebnisse aus, behebt Fehler und schreibt MIGRATION_STATUS fort.
       - Auch die einmaligen Testabrufe gegen die echten Dienste (MIGRATION_PLAN 6.4) führt der Nutzer aus.
     - Verworfen: B (Claude führt die Läufe mit Freigabe je Lauf aus); C (Claude führt sie mit einmaliger Freigabe aus).
     - 🏛️ **Langfristige Auswirkung (gering):** Claude greift während der Migration nie auf `db/data.db` oder die externen Dienste zu.
   - **20m – Umfang der Testdaten: Test-Ticker (Nutzer, 2026-12-12, bei der Vorbereitung von AP 01):**
     - **Ausgangslage [V]:** Die Referenzdaten aus `main` umfassen 36 Ticker (H-01). Q20h (d) ließ offen, ob R-Tests alle Ticker prüfen.
     - **Entscheidung:** Tests prüfen nicht alle Ticker, sondern eine feste Auswahl von **2–3 Test-Tickern**. Das gilt für AP 01 und alle folgenden APs (R-Tests gegen `data/`/`features/` sowie I-Tests mit synthetischen oder gefälschten Daten).
       - Festgelegt: `4GLD.DE` und `GAGG.MI` (Historie ab 2020-01-02, zwei Börsenplätze) sowie `LYP6.DE` (kurze Historie ab 2024-02-19, Beispiel aus H-02). Zentral definiert als `TEST_TICKERS` in `tests/regression/reference.py`; `select_tickers()` beschränkt Referenzdaten darauf.
       - Das Prüfsummen-Manifest umfasst weiterhin alle 23 Referenzdateien, weil eine Prüfsumme immer die ganze Datei abdeckt.
     - Keine fachliche Abweichung von `main`.
     - 🏛️ **Langfristige Auswirkung (gering):** Kürzere Testläufe; neue Tests verwenden `TEST_TICKERS`, statt eigene Ticker zu wählen.
   - **20n – Neuaufbau und stabile `asset_id` (MIGRATION_PLAN P-05, 2026-12-12, aus der Umsetzung von AP 03):**
     - **Ausgangslage [V]:** Nach E-10 löschte `reset-schema --raw` auch `assets`, behielt aber die Historientabellen. `stock_infos` (ab AP 03) und später `ma_strategy`, `model_configs`, `model_versions` und `forecasts` verweisen auf `asset_id`. `asset_id` ist `INTEGER PRIMARY KEY` (20j) und wird beim Neuaufbau in der Reihenfolge der Tickerliste neu vergeben; Historie könnte danach auf ein falsches Asset zeigen.
     - **Entscheidung – Variante A:** `--raw` leert nur Roh- und abgeleitete Tabellen, `assets` bleibt; `assets` wird nur mit `--all` gelöscht (zusammen mit der Historie). Strukturänderungen an `assets` (wie an allen Historientabellen) erfolgen nicht per Neuaufbau, sondern per Migrationsschritt, der Zeilen und IDs erhält (`ALTER TABLE … ADD/RENAME/DROP COLUMN` bzw. Umkopieren in einer Transaktion), als Unterbefehl von `run_maintenance.py` mit Rückfrage, Test auf der Test-DB und Sicherungskopie durch den Nutzer. Der einmalige Umbau von `assets` in AP 03 erfolgt mit `--all` (es geht nur das Laufprotokoll der Testläufe verloren).
     - Keine fachliche Abweichung von `main`.
     - Verworfen: B (`--raw` löscht `assets` weiter, verweigert aber bei vorhandener Historie; blockiert jeden späteren `--raw`-Lauf); C (IDs beim Neuaufbau über den Ticker neu zuordnen; aufwendig, ungetestet gegen die Modelltabellen).
     - 🏛️ **Langfristige Auswirkung (gering):** `asset_id` ist dauerhaft stabil; Schemaänderungen an Stammdaten und Historie brauchen einen eigenen Migrationsschritt. Ein Mechanismus mit Schemaversion erst bei Bedarf.
   - **20o – Fundamentaldaten ohne Benchmark (Nutzer, 2026-12-13, bei der Umsetzung von AP 05; präzisiert 10d und 17a):**
     - **Ausgangslage [V]:** Nach 10d/17a lädt die Pipeline Fundamentaldaten für alle Assets in `assets` einschließlich Benchmark (FUNCTION_MATRIX A-05). `main` lädt sie nur für die Tickerliste ohne Benchmark (`main:GetAndProcessData.py:160`). Testabruf: Die heutige Benchmark IWDA.L liefert bei FMP ohnehin Status 402.
     - **Entscheidung:** Die Benchmark dient nur dem Vergleich in der Portfolioanalyse. Für Assets mit `benchmark_flag = true` werden **keine Fundamentaldaten** abgerufen; alle übrigen Assets wie 17a. Die Auswahl erfolgt bei jedem Lauf über `benchmark_flag`.
     - Wechselt die Benchmark, bleiben bereits gespeicherte Rohdaten des neuen Benchmark-Assets in `fundamentals_raw` erhalten (Rohtabelle, nie gelöscht), werden aber nicht mehr aktualisiert. Das frühere Benchmark-Asset wird ab dem nächsten Lauf geladen.
     - Unverändert für die Benchmark: Stammdaten und Stock-Infos (11/17), Rohpreise und Renditen.
     - Damit entspricht der Asset-Umfang der Fundamentaldaten bezüglich der Benchmark wieder `main`; A-05 gilt für Fundamentaldaten nur noch für Assets, die nicht mehr in der Tickerliste stehen.
     - 🏛️ **Langfristige Auswirkung (gering):** 3 FMP-Anfragen je Lauf weniger; keine Fundamentaldaten der Benchmark im Dashboard (die Benchmark ist ohnehin nicht auswählbar, 17f).
   - **Status:** nur festgehalten, für eine spätere Implementierung vorgesehen; noch nichts umgesetzt.
   - 🏛️ **Langfristige Auswirkung (gesamt, gering bis mittel):** Portfolio-Berechnung auf einer konsistenten Renditebasis mit geprüften Gewichten (A-23, A-25), zukünftige Portfoliorendite aus persistierten Prognosen (A-24); einheitliches Tabellen-Styling und zeitzonenneutrale Regler; versionierte, geprüfte Konfiguration und eine von den echten Daten isolierte Test-Infrastruktur.
