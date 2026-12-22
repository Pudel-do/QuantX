# QuantX – Project Overview

Status: after the completed architectural migration (branch `013_FeatureIntegration`, December 2026). Details: `MIGRATION_REPORT.md`; decisions and deviations from `main`: `FUNCTION_MATRIX.md`, `MIGRATION_PLAN.md`, `PROJECT_ANALYSIS.md`.

## 1. Project Description

QuantX is a personal investment analytics application developed in Python.

Its purpose is to collect, store, process and analyze financial market data with focus on ETFs and stocks and provide investment-related insights through an interactive dashboard.

The application uses:
- Python with pandas, NumPy and SciPy
- Yahoo Finance (`yfinance`) for master data, prices, exchange rates and stock infos; Financial Modeling Prep (REST API via `requests`) for annual fundamental data
- SQLite as local database (`db/data.db`), accessed through SQLAlchemy and repositories
- Dash and plotly for interactive visualization
- LSTM models (Keras 3 on TensorFlow, optional Hyperband tuning with `keras-tuner`) for price forecasting
- SLSQP portfolio optimization (SciPy)
- pytest with unit, integration and regression tests

## 2. Main Application Workflow

The application consists of four entry points. The two pipelines run one after the other (not in parallel), the dashboard only reads.

1. **Configuration:** The user maintains `config/parameter.json` (local, not versioned; template `config/parameter.example.json`). It holds the ticker universe, benchmark, forecast tickers, analysis start date, indicator windows, MA strategy grid, investment amount, risk-free rate and forecast settings. `config/settings.py` loads and validates it centrally. The FMP API key is read from an environment variable (`.env`, not versioned).
2. **Data pipeline – `run_pipeline.py`:**
   1. Create the schema (tables and dashboard views, `CREATE … IF NOT EXISTS`).
   2. Assets and master data (name, currency, quote type) plus stock infos from Yahoo Finance.
   3. Raw prices in original currency (upsert, retroactive adjustments are taken over).
   4. Raw fundamental data from FMP.
   5. Exchange rates.
   6. `process_prices`: conversion to EUR, technical indicators, returns.
   7. MA strategy optimization.
   8. Fundamental data in EUR.

   Each run is logged in `pipeline_runs`. Missing data of a single asset is logged and skipped without aborting the run.
3. **Forecast pipeline – `run_forecast_pipeline.py`:** for every asset with `forecast_flag`: training only when needed (new data, new or changed configuration, `--force-refit`), holdout evaluation, selection of the configuration with minimal RMSE, full fit on all data, `future` forecast over `prediction_days`, retention of model files. Optional tuning with `--tune` / `--tune-all`. Requires a successful preceding data run.
4. **Dashboard – `app.py`:** reads views and tables through `core/dashboard_adapter.py` and shows the sections Market, Portfolio, Technical and Backtesting.
5. **Maintenance – `run_maintenance.py`:** `reset-schema --derived | --raw | --all`, `remove-asset <TICKER>`, `deactivate-tuned <TICKER>`; every command asks for confirmation.

## 3. Asset Management

Assets are managed through their ticker symbols in `parameter.json`:
- `universe.ticker`: assets of the analysis
- `universe.benchmark_tick`: benchmark (e.g. `IWDA.L`)
- `universe.forecast_ticker`: assets with LSTM forecasts

Table `assets` holds per asset: `asset_id`, `ticker`, `long_name`, `short_name`, `currency`, `quote_type`, `benchmark_flag` and `forecast_flag`. There is no `active_flag`.

Assets are created or updated by the data pipeline (upsert). An asset removed from the ticker list stays in the database and continues to be processed. It is removed completely only with `run_maintenance.py remove-asset`, which is refused as long as the ticker is still configured. The dashboard shows the display name according to `dashboard.display_name_field` (fallback: other name field, then ticker); data stays keyed by ticker.

## 4. Data Management

The data model separates master data, raw data, derived data and history (`sql/schema/`, 13 tables and 1 index).

| Category | Tables | Behavior |
|---|---|---|
| Master data | `assets` | upsert; kept on `reset-schema --raw` |
| Raw data | `raw_prices` (original currency), `fundamentals_raw`, `fx_rates` | upsert |
| Derived data | `price_features`, `return_features`, `fundamentals`, `ma_strategy` | recalculated per asset and run |
| History | `stock_infos`, `pipeline_runs`, `model_configs`, `model_versions`, `forecasts` | never deleted automatically |

### 4.1 Assets

`assets`: asset master data and flags (see section 3).

### 4.2 Raw Prices and Exchange Rates

`raw_prices`: historical OHLC, adjusted close and volume in original currency. `fx_rates`: daily exchange rates for the conversion to EUR. A missing exchange rate is handled explicitly (no silent conversion).

### 4.3 Fundamental Data and Stock Infos

`fundamentals_raw`: annual (FY) fundamental data from FMP for all assets except the benchmark, limited to the configured measures. `fundamentals`: the same data converted to EUR with the exchange rate at the report date. `stock_infos`: configured Yahoo measures (e.g. `trailingPE`, `forwardPE`) as history per run day; a missing value produces no row.

### 4.4 Processed Price Features

`price_features`: prices in EUR plus technical indicators (SMA/EMA short and long, RSI, MACD, ATR, OBV) and the optimal MA windows `sma_opt_short` / `sma_opt_long`. Indicators are calculated over the full history of each asset, on the asset's own trading calendar.

### 4.5 Return Features and MA Strategy

`return_features`: daily log returns and rolling return volatility. `ma_strategy`: one row per asset with the optimal SMA window pair, market return, strategy return, outperformance and optimization sample.

### 4.6 Model Metadata and Forecasts

- `model_configs`: immutable model configurations per asset (origin `parameter` or `tuned`, fingerprint of the normalized definition, tuning metadata).
- `model_versions`: one fit per row – evaluation versions (holdout metrics RMSE, MAE, MAPE, `best_epoch`, evaluation window) and full fits (refer to the evaluated version). Also holds parent version, data range, artifact paths and active flag. At most one active version per asset.
- `forecasts`: holdout and `future` forecasts per version and as-of date.
- Model files: `models/<TICKER>/<model_id>/` (`.keras` network and scalers via `joblib`, TensorBoard logs).

### 4.7 Pipeline Runs and Dashboard Cache

`pipeline_runs` logs each run of the data and forecast pipeline (`running`, `success`, `failed`). There is no cache table. The dashboard adapter caches in process (`DataCache`); the key is the `run_id` of the latest successful run of both pipelines. A new successful run invalidates the cache once; running or failed runs change nothing.

### 4.8 Dashboard Views

`sql/dashboard/` defines 8 read views: `v_returns`, `v_latest_price`, `v_active_model`, `v_latest_future_forecast`, `v_forecast_backtest`, `v_model_evaluations`, `v_holdout_evaluation`, `v_latest_stock_info`. Changed views are only recreated with `reset-schema`.

## 5. Financial Analytics

All financial measures are defined only in `core/metrics.py`. They are calculated on daily log returns on each asset's real trading days, with 252 trading days per year:
- Total return, annualized return and annualized volatility (standard deviation × √252)
- Sharpe ratio with configurable risk-free rate
- Cumulative returns and correlation matrix
- Forecast errors (RMSE, MAE, MAPE)

Further analytics:
- Technical indicators (`core/indicators.py`)
- Moving average crossover strategy (`core/strategy.py`): grid optimization of the SMA window pair by maximal outperformance, all combinations evaluated on a common window; backtest of the selected pair for the dashboard
- Fundamental data and stock infos in EUR

The implementation in `main` was the functional reference. Intentional deviations (e.g. corrected volatility and Sharpe formulas, asset-specific trading calendars) are documented as A-01 to A-25 in `FUNCTION_MATRIX.md` and covered by tests.

## 6. Machine Learning

QuantX uses the `OneStepLSTM` model (`core/models.py`): recursive one-step forecasts of all features with a multivariate dense output; the forecast value comes from the configured target column.

Process per asset with `forecast_flag` (`pipeline/forecast/`):
- **Configurations:** defaults in `forecast.defaults`, variants in `forecast.configs`, tuned configurations from `--tune`. Every change creates a new immutable configuration.
- **Training when needed:** new data, new configuration or `--force-refit`. Every fit becomes a new version; nothing is overwritten. The seed of the configuration is applied before each fit, so results are reproducible within tolerances.
- **Evaluation:** holdout over the last `prediction_days` trading days. The scaler is fitted per column on training data only.
- **Selection:** minimal holdout RMSE among the latest evaluation versions with the current data range and horizon.
- **Full fit:** the selected version is retrained on all data with `best_epoch` epochs and becomes the only active version.
- **Forecast:** `future` forecast over `prediction_days` from the last data date.
- **Retention:** model files are kept for the last `model_files_keep` versions per asset plus the active version. Metadata, forecasts and logs stay permanently.

## 7. Portfolio Optimization

The portfolio logic is in `core/portfolio.py`. It has no database or Dash access; results are calculated on demand and not stored.

Portfolio types (equal weights from `main` is no longer a separate type, only the optimizer start value, A-22):
- Minimum variance and maximum Sharpe (SLSQP, long-only, weights sum to 1, start at equal weights; an unsuccessful optimization gives no result)
- Custom weights entered by the user in percent; valid only if the sum is within 0.001, redistribution as in `main`, last valid state per composition is restored

Rules:
- **Return basis:** common window from the latest first valid return of the constituents within the selected period; the benchmark stays on its own trading days.
- **Rounding:** optimized weights are rounded to 0.1 % before use, so equal displayed weights give equal measures.
- **Long positions:** whole number of shares per asset (`floor(investment · weight / latest price)`), resulting actual weight and amount.
- **Future portfolio returns:** based on the latest LSTM forecasts (`v_latest_future_forecast`); assets without forecast contribute 0.

## 8. Dashboard

The Dash dashboard (`app.py`, `dashboard/`) consists of:
- **Header:** data status (date and time of the latest successful run of each pipeline) and a global multi-selection of assets, stored in the browser. The benchmark is not selectable.
- **Market:** cumulative returns, performance table and correlation matrix of the selected assets (without benchmark) for the selected period.
- **Portfolio:**
  - selection of constituents and portfolio types, custom weights
  - performance against the benchmark, measures, long positions
  - future portfolio returns
- **Technical:**
  - price with optimal moving averages, MA strategy against the market, return histogram, each with KPI tiles
  - fundamental data of the selected asset
  - stock infos of all selected assets
- **Backtesting:**
  - holdout evaluation of all model versions; configuration parameters appear as a tooltip on the "Model" column
  - out-of-sample comparison of past forecast runs with actual prices and RMSE/MAE/MAPE; the run used by the portfolio is marked "◆ Portfolio"

Responsibilities are separated:
- `core/dashboard_adapter.py` is the only data source of the dashboard. It reads views and tables, calls the business logic and returns DataFrames.
- `dashboard/sections/` contains layout and callbacks.
- `dashboard/figures.py` builds the figures; plotly express calls are serialized by a lock to work around a thread issue in plotly 5.23.
- `dashboard/components/` contains tables, KPI tiles and sliders.

## 9. Migration Result

The migration combined the full relevant functionality of `main` with the architecture and data model of `011_Database`. It was carried out on branch `013_FeatureIntegration` in work packages AP 01 to AP 16, followed by a regression check (phase 8) and the final report (phase 9).

- `main` remains read-only as functional reference; `011_Database` remains unchanged.
- The test suite comprises 626 tests (386 unit, 166 integration, 74 regression). Tests never use `db/data.db` and never call Yahoo Finance or FMP.
- Regression tests compare against frozen copies of `main` functions and against reference data in `data/` and `features/` (local, secured by a checksum manifest). They cover 3 tickers by default; `QUANTX_REGRESSION_ALL=1` runs them over all 36 tickers.
- Results match `main` within the defined tolerances, except for the documented intentional deviations.

## 10. Open Points

See `MIGRATION_REPORT.md` section 9. In short:
- Unused column `model_versions.evaluation_log_path`.
- A switch to PostgreSQL requires adapting the ID columns and is a separate project.
- Forecast runs are not limited; the out-of-sample selection grows by about one entry per data update.
- The plotly lock can be reviewed on a future plotly update.
- A backup of the local reference data is required for the regression tests.
- `notebooks/` is not part of the application, and its dependencies are not in `requirements.txt`.
- Whether and how `013_FeatureIntegration` is merged into `main` is decided by the user.
