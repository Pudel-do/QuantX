# QuantX – Project Overview

## 1. Project Description

QuantX is a personal investment analytics application developed in Python.

Its purpose is to collect, store, process and analyze financial market data with focus on ETFs and stocks and provide investment-related insights through an interactive dashboard.

The application uses:
- Python
- Yahoo Finance and Financial Modeling Prep as market data source
- SQLite as local database
- Dash for interactive visualization
- Machine learning, including LSTM models, for price forecasting
- Portfolio optimization algorithms

## 2. Main Application Workflow

The general application workflow is:

1. User enters tickers, analysis period and investment amount in parameter json file.
2. Asset information is retrieved, including name and currency.
3. Historical price data and exchange rates are retrieved from Yahoo Finance.
4. Annual fundamental data is retrieved from Financial Modeling Prep.
5. Data is processed and enriched with technical indicators.
6. Data is stored in SQLite database.
7. Returns and financial features are calculated.
8. Forecasting models are trained or updated when required.
9. Portfolio optimization is performed.
10. Results are presented through the Dash dashboard.

The exact implementation and sequence must be verified against the source code.

## 3. Asset Management

The application should allow assets to be managed primarily through their ticker symbols.

Relevant asset information includes:
- Ticker
- Asset name
- Currency
- Active status
- Benchmark status

The application uses `active_flag` and `benchmark_flag` to distinguish relevant assets and benchmarks.

The exact database schema must be verified.

## 4. Data Management

The target architecture separates different types of financial data.

### 4.1 Assets

Stores asset master data and related metadata.

### 4.2 Raw Prices

Stores historical price and volume data retrieved from Yahoo Finance.

### 4.3 Fundamental data

Stores historical fundamental data retrieved from Financial Modeling Prep.

### 4.4 Processed Price Features

Stores processed price information and technical indicators, such as moving averages.

### 4.5 Return Features

Stores calculated returns and derived financial metrics.

### 4.6 Model Metadata

Stores information about machine-learning models, including:
- Model identifiers
- Training parameters
- Training timestamps
- Evaluation metrics
- Model version information (e.g. if the model was already refitted)

### 4.6 Dashboard Cache

Stores or manages prepared data for efficient dashboard rendering.

The actual data model and relationships are determined by the development branch.

## 5. Financial Analytics

The application provides financial calculations and analytical functionality.

Examples include:
- Historical returns
- Moving averages
- Technical price indicators
- Fundamental stock data
- Stock forecasting performance and future prices
- Asset comparisons and correlation analysis
- Portfolio performance and constitution
- Portfolio weights
- Future portfolio returns

The existing implementation in `main` is the functional reference.

## 6. Machine Learning

QuantX uses LSTM-based models for price forecasting.

Relevant functionality includes:
- Training models
- Generating forecasts
- Evaluating models using RMSE
- Storing model metadata
- Detecting outdated or incompatible models
- Retraining and refitting models when required

The migration must preserve the existing functional behavior while adapting the implementation to the new architecture storing and referencing the model metadata in the database schema.

## 7. Portfolio Optimization

The application supports portfolio analysis and optimization.

Relevant portfolio views include:
- Actual portfolio weights based on the given investment amount
- Optimized portfolio weights
- User-defined portfolio weights

The dashboard should allow these allocations to be compared.

The precise optimization method, constraints and calculation logic must be identified in the existing code.

## 8. Dashboard

The application uses Dash for interactive visualizations.

The dashboard should provide access to:
- Asset information
- Historical prices
- Technical indicators
- Fundamental stock data
- Return metrics
- Forecast results
- Portfolio allocations and performance
- Optimization results

Presentation logic should be separated from data access and calculation logic.

## 9. Current Migration Objective

The goal is to combine:

- The complete relevant functionality of `main`
- The improved architecture and data model of `011_Database`

The final application should preserve the established functionality while benefiting from the new technical structure.

## 10. Open Technical Questions

The following details must be verified during the initial analysis:

- Exact Python module responsibilities
- Exact database schema
- Existing data refresh strategy
- Model storage and refitting logic
- Portfolio optimization methodology
- Dashboard callback and layout architecture
- Existing automated test coverage
- Dependency and package versions