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
| Weitere Branches | `001_…` bis `010_…` (historische Feature-Branches), `origin/012_IntegrationBranch` (nur remote, nicht analysiert) [V] / [O] |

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
   - **Fundamentaldaten (gleiches Prinzip):** Eine Rohtabelle in `reportedCurrency` (wie FMP liefert) und eine verarbeitete Tabelle in EUR, umgerechnet mit `fx_rates` zum Berichtsdatum. `fx_rates` muss bis zum ältesten Fundamentaldatum zurückreichen (ggf. vor `base_start`). Konkrete Struktur siehe Frage 10.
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
   - **5a – Refit-Zeitpunkt:** explizit in einem eigenen Pipeline-Schritt („Forecast/Refit“). Er prüft auf neue Daten, refittet bei Bedarf, erstellt die Prognose und persistiert sie. Das Dashboard liest nur und trainiert nie.
   - **5b – Aufbewahrung:** Metadaten aller Versionen bleiben erhalten; Dateien werden für die letzten N Versionen je Asset (konfigurierbar, z. B. N = 3) plus das aktuell aktive Modell aufbewahrt.
   - **5c – TensorBoard-Logs:** bleiben erhalten; ihr Pfad wird in den Metadaten referenziert.
   - **Zielbild (Vorgabe):** Pro Ticker können mehrere Modelle mit unterschiedlichen Eigenschaften trainiert werden (z. B. Sequenzlänge, exogene Faktoren). Für die Prognose wird immer das Modell mit dem **geringsten RMSE** ausgewählt.
   - **Frage:** Wie wird sichergestellt, dass das Modell mit dem geringsten RMSE auch auf den aktuellsten Daten gefittet ist?
   - **Entscheidung – Konfiguration vs. Version:**
     - Eine **Konfiguration** beschreibt das Modell (Typ, Zielspalte, Features und Reihenfolge, Sequenzlänge, Hyperparameter, Scaler) und ändert sich beim Refit nie. Pro Ticker sind beliebig viele Konfigurationen möglich.
     - Eine **Version** ist ein konkreter Fit einer Konfiguration (Training oder Refit) mit `data_end`, `trained_at`, RMSE und Pfad.
     - Kandidaten für die Auswahl sind nur die **neuesten Versionen** je Konfiguration, und nur, wenn ihr `data_end` dem aktuellen Datenstand entspricht. Ältere Versionen dienen der Nachvollziehbarkeit und dem Rollback.
   - **Ablauf im Pipeline-Schritt „Forecast/Refit“ je Ticker:** (1) Refit aller aktiven Konfigurationen mit veraltetem `data_end` → neue Versionen; (2) Bewertung aller neuesten Versionen auf **demselben aktuellen Testfenster**; (3) Auswahl der Version mit minimalem RMSE, Markierung als aktiv mit Auswahlzeitpunkt; (4) Prognose mit dem aktiven Modell und Persistenz.
   - **5d – Speicherstruktur:** zwei Tabellen. `model_configs` (unveränderliche Definition je Asset) und `model_versions` (ein Fit je Zeile mit `config_id`, `parent_version_id`, `data_end`, `rmse`, Pfad, `is_active`).
   - **5e – Gemeinsame Neubewertung:** Bei neuen Daten werden alle aktiven Konfigurationen eines Tickers refittet und auf demselben Fenster bewertet (fairer Vergleich; höherer Rechenaufwand wird bewusst in Kauf genommen).
   - **5f – Full-Fit:** zweistufig. Zuerst Bewertung mit zurückgehaltenem Testfenster (`prediction_days + seq_length`), daraus der RMSE für die Auswahl. Danach nur für das ausgewählte Modell ein zusätzlicher Fit auf **allen** Daten. Diese Version wird für die Prognose genutzt, übernimmt den RMSE der Bewertung und wird als „full fit“ gekennzeichnet. Hintergrund: Heute fließen die neuesten ~110 Tage nie ins Training ein.
   - **Status:** nur festgehalten, für eine spätere Implementierung vorgesehen; noch nichts umgesetzt.
   - 🏛️ **Langfristige Auswirkung (Datenmodell/Architektur, hoch):** Neue Tabellen `model_configs` und `model_versions` mit Versionskette und Aktiv-Kennzeichen; neues Speicherformat und neue Verzeichnisstruktur; Training, Refit, Bewertung, Auswahl und Prognose laufen entkoppelt vom Dashboard in einem eigenen Pipeline-Schritt. Die Rechenzeit der Pipeline wächst mit der Zahl der Konfigurationen je Ticker (5e) plus einem Full-Fit je Ticker (5f). Bestehende Pickles sind nicht direkt kompatibel (vgl. Frage 6).
6. ✅ **BEANTWORTET (2026-11-29) – Bestehende Modelle in `models/`:** Übernehmen (Metadaten-Backfill) oder neu trainieren?
   - **Entscheidung:** Kein bestehendes Modell wird übernommen. Der Ordner `models/` wird **gelöscht, ohne Archivierung**. Die Zielarchitektur startet mit neu trainierten Modellen über den Pipeline-Schritt „Forecast/Refit“ (Frage 5). Hier muss sichergestellt werden, dass ein neuer Ordner `models` automatisch erstellt wird, wenn er nicht vorhanden ist. 
   - **Begründung:** Modelle mit exogenen Features prognostizieren den RSI statt des Kurses (Frage 1), alle liegen im alten Pickle-Format vor (Frage 5), und die gespeicherten RMSE-Werte sind nach Refits unzuverlässig.
   - **6b – Prüfskript:** `models/MSFT/test/check_lstm_target_column.py` wird mitgelöscht; die Ergebnisse sind in Befund 9.2 dokumentiert.
   - **6c – Start-Konfigurationen:** `model_configs` wird neu aus `parameter.json` definiert, nicht aus den Altmodellen abgeleitet. Die in 9.2 dokumentierten Feature-Sets dienen höchstens als Anregung.
   - **6d – Referenzdaten:** `data/raw`, `data/processed` und `features/` (Ergebnisse von `main`) bleiben vorerst als Referenz für Regressionstests erhalten. Über ihre Löschung wird erst nach der Migration entschieden. Für LSTM-Prognosen sind sie wegen Frage 1 keine gültige Referenz.
   - **6e – Zeitpunkt und Umfang:** Gelöscht wird erst bei Umsetzung des zugehörigen Arbeitspakets und nur nach ausdrücklicher Freigabe. Neu trainiert wird nur für aktive Assets (`active_flag = true`, Benchmark ausgenommen). Modelle für Ticker, die nicht mehr in `parameter.json` stehen, entfallen ersatzlos.
   - **Status:** nur festgehalten, für eine spätere Implementierung vorgesehen; noch nichts umgesetzt, nichts gelöscht.
   - 🏛️ **Langfristige Auswirkung (gering):** Kein Einfluss auf das Schema. Legt den leeren Startzustand von `model_configs`/`model_versions` fest und dass Regressionstests sich für Kennzahlen, SMA-Optimierung und Portfolio auf die Dateien aus `data/` stützen.
7. **Backtesting-Konzept:** In main entsteht ein echter Out-of-Sample-Backtest nur über ein in der Vergangenheit liegendes `base_end`. Wie soll das in der DB-Architektur abgebildet werden (z. B. Prognosen mit Erstellungsdatum persistieren und später gegen Ist-Kurse validieren)?
8. **Refresh-Strategie:** Inkrementelles Laden/Upsert gewünscht, oder bleibt der Voll-Reset im `dev`-Modus? Was ist im Nicht-`dev`-Betrieb vorgesehen?
9. **Dashboard-Cache:** Was ist mit „Dashboard cache" konkret gemeint – SQL-Views/Tabellen in `sql/dashboard` (Verzeichnis existiert leer), vorberechnete Tabellen oder nur In-Process-Caching?
10. **Fundamentaldaten:** Jährlich (aktueller Stand) oder quartalsweise? Long-Format (asset_id, date, measure, value) oder breite Tabelle?
11. **Stock-Infos (trailingPE, forwardPE):** Als Snapshot in `assets`, als eigene Zeitreihe oder entfallen?
12. **PostgreSQL:** Ist Postgres ein reales Ziel? Dann müssen SQLite-spezifische Konstrukte (`INSERT OR IGNORE`, `sqlite_master`, Spalte `return`) berücksichtigt werden.
13. **`MultiStepLSTM` / `ArimaModel`:** Bestandteil des Zielumfangs oder Altlast?
14. **`PortfolioConstruction.py` und Legacy-Skripte:** Sollen sie nach der Migration entfernt werden? (Entscheidung erst im Migrationsplan.)
15. **`origin/012_IntegrationBranch`:** Enthält dieser Branch relevante Vorarbeiten, die berücksichtigt werden sollen? (Nicht analysiert.)
16. **Anzeigenamen:** `shortName` (main) oder `longName` (011) im Dashboard?
