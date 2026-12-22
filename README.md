# QuantX

QuantX is a personal investment analytics application for ETFs and stocks. It retrieves market and fundamental data, stores and processes it in a local SQLite database, calculates financial metrics, trains LSTM price forecasts, optimizes portfolios and presents everything in an interactive Dash dashboard.

## Features

- **Data pipeline:** asset master data, historical prices, exchange rates and stock infos from Yahoo Finance; annual fundamental data from Financial Modeling Prep. All amounts are converted to EUR.
- **Technical analysis:** moving averages, EMA, RSI, MACD, ATR, OBV and an optimized moving-average crossover strategy.
- **Financial metrics:** total and annualized return, annualized volatility, Sharpe ratio, cumulative returns and correlations.
- **Forecasting:** LSTM models (Keras / TensorFlow) work as follows:
  - each model is evaluated on a holdout period and the configuration with the lowest RMSE is selected
  - the selected model is refitted on all data
  - it produces a forecast over a configurable horizon
  - model versions and metadata are stored in the database
  - optional hyperparameter tuning
- **Portfolio:**
  - minimum-variance, maximum-Sharpe and custom weights
  - performance compared with a benchmark
  - long positions for a given investment amount
  - future portfolio returns based on the forecasts
- **Dashboard:** four sections – Market, Portfolio, Technical and Backtesting. It has a global asset selection and shows the time of the latest data update.

## Tech Stack

| Area | Libraries |
|---|---|
| Data | pandas, NumPy, SciPy, yfinance, requests |
| Storage | SQLite, SQLAlchemy |
| Machine learning | TensorFlow, Keras 3, keras-tuner, scikit-learn |
| Dashboard | Dash, plotly |
| Tests | pytest |

Exact versions are pinned in `requirements.txt`.

## Project Structure

```
QuantX/
├── app.py                    # Dash dashboard
├── run_pipeline.py           # data pipeline
├── run_forecast_pipeline.py  # forecast pipeline (LSTM)
├── run_maintenance.py        # maintenance commands
├── config/                   # settings loader, parameter template, constants, FX tickers
├── core/                     # business logic: metrics, indicators, FX, strategy, portfolio, models,
│                             # data source adapter, dashboard adapter
├── pipeline/                 # data pipeline steps; forecast/ with refit, tuning, retention
├── db/                       # database engine, schema initialization, repositories
├── sql/
│   ├── schema/               # table definitions
│   └── dashboard/            # read views for the dashboard
├── dashboard/                # layout, sections with callbacks, figures, components, styles
├── misc/                     # utilities
└── tests/                    # unit, integration and regression tests
```

Not versioned (local only): `config/parameter.json`, `.env`, `db/data.db`, `models/`, `data/`, `features/`, `notebooks/`.

## Prerequisites

- Python 3.12. The pinned packages include Windows-specific builds (`tensorflow-intel`, `pywin32`).
- An API key for Financial Modeling Prep. You only need it for fundamental data.

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
pip install -r requirements-dev.txt   # for running the tests
```

## Configuration

1. **Parameters:** copy `config/parameter.example.json` to `config/parameter.json` and enter your own values. The application does not copy the file automatically; it stops with a hint if the file is missing.

   | Section | Content |
   |---|---|
   | `universe` | `ticker` (assets), `benchmark_tick` (benchmark), `forecast_ticker` (assets with LSTM forecasts) |
   | `data` | start date, quote column, stock info measures |
   | `indicators` | windows of the technical indicators |
   | `ma_strategy` | search grid and sample of the moving-average strategy |
   | `portfolio` | investment amount, risk-free rate |
   | `dashboard` | displayed name field |
   | `forecast` | horizon (`prediction_days`), number of kept model files, model defaults, configurations, tuning search space |

2. **Environment:** create a `.env` file in the project root. It is loaded at startup and must not be committed.

   ```
   DB_TYPE=sqlite
   SQLITE_PATH=          # optional, default: db/data.db
   API_KEY_FMP=<your key>
   ```

`config/constant.json` holds display labels and the fundamental data measures. `config/exchange_rates.json` holds the base currency and the FX tickers.

## Usage

Run the steps in this order and do not run the pipelines in parallel.

```bash
# 1. Load and process data (creates the schema on the first run)
python run_pipeline.py

# 2. Train, evaluate and forecast (training only when needed)
python run_forecast_pipeline.py
python run_forecast_pipeline.py --ticker MSFT      # only selected assets
python run_forecast_pipeline.py --force-refit      # retrain without new data
python run_forecast_pipeline.py --tune MSFT        # hyperparameter tuning (or --tune-all)

# 3. Start the dashboard (opens http://127.0.0.1:8050/)
python app.py
```

The forecast pipeline requires a successful preceding data run. The dashboard refreshes its cache automatically after the next successful pipeline run.

### Maintenance

Every command asks for confirmation.

```bash
python run_maintenance.py reset-schema --derived   # recreate derived tables
python run_maintenance.py reset-schema --raw       # raw and derived tables, assets are kept
python run_maintenance.py reset-schema --all       # all tables incl. history (irreversible)
python run_maintenance.py remove-asset <TICKER>    # delete an asset with all data and model files
python run_maintenance.py deactivate-tuned <TICKER>
```

`remove-asset` is refused while the ticker is still listed in `parameter.json`.

## Data Model

The database contains 13 tables and 8 views:

| Category | Tables |
|---|---|
| Master data | `assets` |
| Raw data | `raw_prices`, `fundamentals_raw`, `fx_rates` |
| Derived data | `price_features`, `return_features`, `fundamentals`, `ma_strategy` |
| History | `stock_infos`, `pipeline_runs`, `model_configs`, `model_versions`, `forecasts` |

Model files are stored under `models/<TICKER>/<model_id>/`. Details: [PROJECT_OVERVIEW.md](PROJECT_OVERVIEW.md).

## Testing

```bash
python -m pytest                    # full suite
python -m pytest -m "not slow"      # without ML training
python -m pytest tests/unit         # unit tests only
```

- Tests use temporary databases and never touch `db/data.db`. They never call Yahoo Finance or Financial Modeling Prep.
- Regression tests (marker `regression`) compare results with the previous implementation. They need the local reference data in `data/` and `features/`, which is verified by a checksum manifest.
- Regression tests cover 3 tickers by default. Set `QUANTX_REGRESSION_ALL=1` to run them over all tickers of the reference data.

## Documentation

| File | Content |
|---|---|
| [PROJECT_OVERVIEW.md](PROJECT_OVERVIEW.md) | functional and technical overview |
| [MIGRATION_REPORT.md](MIGRATION_REPORT.md) | result of the architectural migration |
| [FUNCTION_MATRIX.md](FUNCTION_MATRIX.md) | function comparison and documented deviations |
| [MIGRATION_PLAN.md](MIGRATION_PLAN.md), [MIGRATION_STATUS.md](MIGRATION_STATUS.md), [PROJECT_ANALYSIS.md](PROJECT_ANALYSIS.md) | migration plan, log and analysis |
| [CLAUDE.md](CLAUDE.md) | project rules for AI-assisted development |

## Disclaimer

QuantX is a personal analytics tool. Its results and forecasts are not investment advice.
