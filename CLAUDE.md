# CLAUDE.md – QuantX Project Instructions

## 1. Project Context

QuantX is a Python-based personal finance and investment analytics application with focus on ETF and share portfolio analysis.

The application retrieves financial market data from Yahoo Finance and Financial Modeling Prep, stores and processes the data in SQLite, performs financial measure calculations and machine-learning-based forecasts, and provides interactive visualizations through Dash as frontend.

The project is currently undergoing an architectural migration.

Two Git branches are relevant for the architectual migration:

- `main`: Previous, fully functional implementation. This is the functional reference for all required data fields, measure calculation, machine learning forecast approach as well as the target structure for the frontend dashboard for visualizing finance and investment analytics.
- `011_Database`: Latest development branch with starting to create an improved architecture and data model displaying the technical target architecture. Here, the raw and processed data is stored and build up in a SQLite database consisting of various tables. The folder `pipeline` consists of different python scripts to load data from YahooFinance and ingest them into the tables. The complete frontend is build in `app.py` using dash. Here, `dashboard_adapter.py` is the functional core for loading data directly from the database tables and apply transformations and data joins to build structured data for creating the figures. The callbacks and layout for the frontend dashboard are defined in `callbacks.py` and `layout.py`.

The current integration branch is:

- `013_FeatureIntegration`: This is the leading branch to extend the initial developments from `011_Database` and finalizing the target architecture.

## 2. Main Objective

Integrate all relevant functionality from `main` into the improved architecture of `011_Database`.

The new architecture must remain the foundation of the application.

Do not blindly copy old implementations. Understand the original business logic and adapt it to the new architecture.

Preserve existing improvements in:
- Code structure
- Data modelling
- Database design
- Separation of responsibilities
- Performance
- Maintainability

## 3. Application Functionality

The application includes the following functional areas:

1. Asset and ticker management
2. Yahoo Finance data retrieval
3. Historical price data storage
4. Data preprocessing
5. Technical indicators and moving averages
6. Return calculations and financial metrics
7. LSTM-based forecasting
8. Model evaluation using RMSE
9. Model metadata and model refitting
10. Investment Portfolio calculation and optimization
11. Actual, optimized and custom portfolio weights
12. Interactive Dash dashboard
13. Dashboard caching and data refresh

Do not assume that every feature is implemented in the same way in both branches.

Always inspect the actual source code before making statements about implementation details.

## 4. Target Data Architecture

The development branch is the authoritative technical target.

The intended data separation includes:

- `assets`: Asset master data and ticker information
- `raw_prices`: Retrieved historical market data
- `processed_price_features`: Processed prices and technical indicators
- `return_features`: Returns and derived financial metrics
- Fundamental stock data: Retrieved annual fundamental stock data
- Model metadata: Model versions, training information and evaluation results
- Dashboard cache: Cached data used for dashboard performance

Inspect the actual schema and relationships before modifying database-related code.

Do not assume that the names or exact structures above are identical to the current implementation.

Avoid:
- Duplicate storage of identical data
- Redundant calculations
- Unnecessary database queries
- Unclear ownership of data transformations
- Business logic inside dashboard presentation code

## 5. Architecture and Coding Principles

Use the following principles:

- Keep modules focused on clearly defined responsibilities.
- Prefer existing project patterns over introducing new abstractions.
- Reuse existing functions and interfaces where appropriate.
- Keep data access separate from business logic.
- Keep business logic separate from dashboard presentation.
- Avoid duplicated implementations.
- Use descriptive names and readable Python code.
- Handle missing, invalid and incomplete financial data explicitly.
- Consider performance when processing historical price data.
- Keep changes minimal and directly related to the requested task.
- Only refactor code when it is strongly recommended.

Do not perform unrelated refactoring or introduce unnecessary dependencies.

## 6. Git and Branch Management

The following rules are mandatory:

- `main` is read-only and serves as a functional reference.
- `011_Database` is the original development branch and must remain unchanged.
- All implementation work takes place on `013_FeatureIntegration`.
- Never switch branches without explicit approval.
- Never merge or rebase without explicit approval.
- Never perform destructive Git operations.
- Never use `git reset --hard`, force push or branch deletion.
- Never commit or push without explicit approval.

Before substantial modifications:
1. Check the current branch.
2. Check `git status`.
3. Inspect the relevant Git diff.

## 7. Security and Credentials

Security is a strict requirement.

- Never read `.env` files.
- Never display, copy, modify or transmit credentials.
- Never inspect API keys, passwords or tokens.
- Never create files containing secrets.
- Never use production credentials.
- Never access production databases or services without explicit approval.


## 8. Testing Requirements

Every meaningful implementation must be tested.

Prefer:
- Unit tests for individual functions
- Integration tests for module interactions
- Regression tests against the original functional behavior

Do not delete or weaken existing tests simply to make the test suite pass.

For machine-learning functionality:
- Use reproducible test conditions where possible.
- Document random seeds and relevant parameters.
- Use suitable tolerances when exact numerical equality is not appropriate.
- Verify model metadata and refitting behavior.

## 9. Migration Workflow

Follow this sequence:

1. Analyze both branches.
2. Create the functional comparison matrix.
3. Create the migration plan.
4. Wait for explicit approval.
5. Implement one approved work package at a time.
6. Test each work package.
7. Update `MIGRATION_STATUS.md`.
8. Perform regression testing.
9. Create the final migration report.

Do not start implementation before approval of the migration plan.

## 10. Documentation and Context Management

Maintain the following files:

- `PROJECT_OVERVIEW.md`
- `PROJECT_ANALYSIS.md`
- `FUNCTION_MATRIX.md`
- `MIGRATION_PLAN.md`
- `MIGRATION_STATUS.md`
- `MIGRATION_REPORT.md`

Update `MIGRATION_STATUS.md` after every completed work package.

When starting a new conversation, review:
1. `CLAUDE.md`
2. `PROJECT_OVERVIEW.md`
3. `MIGRATION_STATUS.md`
4. The relevant sections of the other migration documents

Do not rely on conversation history alone.

## 11. Communication

Before implementation:
- Explain the proposed solution.
- Identify affected files.
- Explain relevant dependencies and risks.
- Wait for approval.

After implementation:
- List changed files.
- Explain the implemented functionality.
- Report test results.
- Identify remaining issues.
- Update the migration status.

Always distinguish between verified facts, assumptions and unresolved questions.