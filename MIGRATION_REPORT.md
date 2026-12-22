# MIGRATION_REPORT – QuantX

> **Status: Gerüst (angelegt in AP 16, 2026-12-21, X5).** Inhalte stammen aus MIGRATION_STATUS, MIGRATION_PLAN und FUNCTION_MATRIX. Abgeschlossen wird der Bericht in Phase 9 (CLAUDE.md §9, Schritt 9) nach der Regressionsprüfung (Schritt 8). Mit **[offen]** markierte Stellen werden dann ergänzt.

## 1. Ziel

Die Funktionen aus `main` (funktionale Referenz) wurden in die Architektur von `011_Database` überführt (technisches Ziel). Gearbeitet wurde auf `013_FeatureIntegration`. Die neue Architektur bleibt die Grundlage: SQLite-Schema mit Roh-, Feature-, Historien- und Cache-Daten, Pipeline-Schritte unter `pipeline/`, Fachlogik in `core/`, Datenzugriff über `db/repositories/` und SQL-Views, Darstellung in `dashboard/`.

## 2. Umfang und Vorgehen

- Phasen nach CLAUDE.md §9: Analyse (PROJECT_ANALYSIS), Funktionsmatrix (FUNCTION_MATRIX, 105 Zeilen in den Bereichen 01–14 und X), Migrationsplan (MIGRATION_PLAN, freigegeben 2026-12-11), Umsetzung in 17 Arbeitspaketen (AP 11 geteilt in 11a/11b), danach Regressionsprüfung und dieser Bericht.
- Je AP: Vorbereitung mit Empfehlungen, Freigabe durch den Nutzer, Umsetzung, automatisierte Tests (Test-DB, Fakes für Yahoo/FMP, Referenzdaten aus `data/` und `features/` mit Prüfsummen), Abnahme durch den Nutzer mit Pipeline-Läufen, Prüfabfragen auf `db/data.db` und M-Tests im Dashboard (Q20l), Commit durch den Nutzer.
- Tests verwenden die Ticker `4GLD.DE`, `GAGG.MI` und `LYP6.DE` (Q20m).

## 3. Arbeitspakete

| AP | Titel | Funktions-IDs | Abnahme |
|---|---|---|---|
| 01 | Fundament: Konfiguration, Einstiegspunkte, Schema-Initialisierung, Tests | F-X.01, F-X.05–F-X.08 | 2026-12-12 (`5b46489`) |
| 02 | Upsert, Laufprotokoll, Orchestrierung | F-X.02–F-X.04, F-13.03 | 2026-12-12 (`9fbbf9d`) |
| 03 | Assets, Stammdaten, Stock-Infos | F-01.01–F-01.05, F-14.04, F-14.05 | 2026-12-12 (`4cdba6b`) |
| 04 | Rohpreise in Originalwährung | F-02.01, F-03.01 | 2026-12-13 (`629dd5c`) |
| 05 | Fundamentaldaten roh | F-14.01, F-14.02 | 2026-12-19 (`7dbec67`) |
| 06 | FX-Kurse und Fundamentaldaten in EUR | F-02.02, F-03.02, F-14.03 | 2026-12-19 (`ae8a17f`) |
| 07 | Vorverarbeitung, Indikatoren, Renditen | F-04.01–F-04.03, F-05.01–F-05.03, F-06.01, F-06.02 | 2026-12-19 |
| 08 | Kennzahlenmodul | F-06.03–F-06.07, F-08.03 | 2026-12-19 (`8962965`) |
| 09 | MA-Strategie | F-05.04–F-05.06 | 2026-12-19 (`d877b94`) |
| 10 | ML-Kern und Modellkonfigurationen | F-07.01–F-07.06, F-07.08, F-09.01 | 2026-12-19 (`d34b77d`) |
| 11a | Bewertung, Versionen, Auswahl, Forecast-Pipeline | F-07.09, F-07.10, F-08.01, F-08.02, F-08.05, F-09.02–F-09.07, F-09.09, F-09.10 | 2026-12-19 (`4b89cfd`) |
| 11b | Tuning, Aufbewahrung, Wartung | F-01.06, F-07.07, F-08.04, F-09.08 | 2026-12-20 |
| 12 | Dashboard-Grundgerüst | F-01.07, F-12.01–F-12.03, F-12.15, F-12.16, F-13.01, F-13.02 | 2026-12-20 (`cee7f39`) |
| 13 | Market-Sektion | F-12.04–F-12.06 | 2026-12-20 (`023ba48`) |
| 14 | Portfolio | F-10.01–F-10.08, F-11.01–F-11.05, F-12.07, F-12.08 | 2026-12-20 (`74c51f7`, `5d40b0c`) |
| 15 | Technical und Backtesting | F-12.09–F-12.14 (+ Darstellung F-08.04) | 2026-12-21 (`4857641`) |
| 16 | Altcode-Bereinigung | F-02.03, F-04.04, F-07.11, F-08.06, F-09.11, F-10.09, F-11.06, F-X.09 | 2026-12-22 (`8774c78`) |

Einzelheiten je AP (Entscheidungen, geänderte Dateien, Tests, Abnahme): MIGRATION_STATUS Abschnitt 5.

## 4. Zielarchitektur (Ergebnis)

- **Einstiegspunkte:** `run_pipeline.py` (Datenpipeline), `run_forecast_pipeline.py` (Bewertung, Auswahl, Full-Fit, Prognose; `--tune`, `--force-refit`), `run_maintenance.py` (Wartung, Aufbewahrung, `reset-schema`), `app.py` (Dashboard). Alle laden `.env`, Logging und Konfiguration in `main()` (F-X.07).
- **Schema:** SQL-Dateien unter `sql/schema/` und Views unter `sql/dashboard/`. Die Umfänge Roh-, abgeleitete und Historientabellen sind getrennt rücksetzbar (E-10, Q20n). Tabellen und Views: MIGRATION_PLAN Kap. 2. [offen: Endstand der Views prüfen]
- **Konfiguration:** `config/parameter.example.json` als Vorlage, zentrales Laden und Prüfen in `config/settings.py` (F-X.05, F-X.06).
- **Altcode:** in AP 16 vollständig entfernt. Eingefrorene Referenzfunktionen bleiben unter `tests/regression/legacy/`.

## 5. Bewusste Abweichungen von `main`

Register A-01 bis A-25 in FUNCTION_MATRIX Kap. 3, jede mit Entscheidung (Q-Nummer) und Testnachweis. Übersicht:

| Gruppe | Abweichungen |
|---|---|
| Kennzahlen und Kalender | A-01 (Volatilität, Sharpe), A-06 (Handelskalender je Asset), A-09 (gemeinsames MA-Bewertungsfenster) |
| Daten und Umfang | A-02 (Stock-Infos), A-03 (Fundamentaldaten in EUR), A-04 (Vorlauf der Indikatoren), A-05 (Asset-Umfang), A-07 (kurze Historie), A-08 (Kurs für Long-Positionen), A-10 (fehlender FX-Kurs) |
| Forecasting | A-11 (Zielspalte), A-12 (Modellversionen), A-13 (Full-Fit), A-14 (Out-of-Sample-Backtest), A-15 (Holdout-Ausrichtung), A-16 (Scaler), A-17 (Netzaufbau), A-18 (Prognose ↔ Ist-Kurs) |
| Portfolio und Dashboard | A-19 (Max-Sharpe-Zielfunktion), A-20 (leeres Portfolio), A-21 (Backtesting-Sektion), A-22 (Gleichgewichtung), A-23 (Renditebasis), A-24 (zukünftige Portfoliorendite), A-25 (Gültigkeit der Gewichte) |

**Nachweis je Abweichung (Regressionsprüfung Y3, 2026-12-22).** Pfade relativ zu `tests/`; R = Vergleich gegen `main` mit Referenzdaten, U/I = synthetische Daten.

| ID | Thema | Testnachweis |
|---|---|---|
| A-01 | Volatilität, Sharpe | R `regression/test_metrics_reference.py`, `test_market_reference.py::test_performance_table_against_main_formulas`, `test_portfolio_reference.py::test_portfolio_performance_matches_main`; U `unit/test_metrics.py::test_annualized_vola_is_std_times_sqrt_252`; I `integration/test_dashboard.py::test_market_vola_uses_corrected_formula` |
| A-02 | Stock-Infos | I `integration/test_ingest_assets.py`, `integration/test_dashboard_technical.py::test_stock_infos_for_selection_without_benchmark` |
| A-03 | Fundamentaldaten in EUR | U `unit/test_fx.py` |
| A-04 | Vorlauf der Indikatoren | R `regression/test_process_prices_reference.py`, `test_model_data_reference.py` (Vergleich nach der Vorlaufphase) |
| A-05 | Asset-Umfang | I `integration/test_data_pipeline.py::test_assets_removed_from_list_are_still_processed` (neu), Benchmark ohne Fundamentaldaten und MA-Strategie in `test_fundamentals_raw_filled_and_updated`, `test_ma_strategy_written_for_assets_without_benchmark` |
| A-06 | Handelskalender | R `regression/test_process_prices_reference.py::test_daily_returns_match_main_on_days_without_gap`, `test_market_reference.py::test_trading_days_keep_moves_over_holidays`, `test_portfolio_reference.py::test_benchmark_row_on_own_trading_days` |
| A-07 | Kurze Historie | U `unit/test_strategy.py`; I `integration/test_data_pipeline.py::test_short_history_is_skipped`, `integration/test_dashboard_technical.py` |
| A-08 | Kurs für Long-Positionen | R `regression/test_portfolio_reference.py::test_long_positions_match_reference`; U `unit/test_portfolio.py` |
| A-09 | MA-Bewertungsfenster | R `regression/test_strategy_reference.py::test_optimum_matches_common_window_rebuild`; U `unit/test_strategy.py` |
| A-10 | Fehlender FX-Kurs | U `unit/test_fx.py`, `unit/test_process_prices.py` |
| A-11 | Zielspalte der Prognose | U `unit/test_models.py::test_prediction_value_comes_from_named_target_column` |
| A-12 | Modellversionen und Auswahl | I `integration/test_forecast_pipeline.py::test_force_refit_creates_new_versions_without_new_data` (Reproduzierbarkeit, neu), `test_new_data_creates_new_versions_with_parent`, `test_selection_takes_minimal_rmse_of_several_configs`; U `unit/test_forecast_refit.py::test_candidates_sql_against_synthetic_metadata` |
| A-13 | Full-Fit | I `integration/test_forecast_pipeline.py::test_first_run_trains_evaluates_activates_and_forecasts` |
| A-14 | Out-of-Sample-Backtest | I `integration/test_dashboard_backtesting.py` |
| A-15 | Holdout-Ausrichtung | U `unit/test_forecast_refit.py` |
| A-16 | Datenbasis des Scalers | U `unit/test_models.py` |
| A-17 | Netzaufbau | U `unit/test_models.py`, `unit/test_model_configs.py` |
| A-18 | Prognose ↔ Ist-Kurs | U `unit/test_forecast_refit.py::test_backtest_view_maps_step_to_trading_day_with_holiday`; I `integration/test_dashboard_backtesting.py::test_forecast_backtest_h_th_trading_day_and_target_column` |
| A-19 | Max-Sharpe-Zielfunktion | R `regression/test_portfolio_reference.py::test_optimized_weights_match_main`; U `unit/test_portfolio.py::test_max_sharpe_objective_equals_metrics` |
| A-20 | Portfolio ohne Bestandteile | I `integration/test_dashboard_portfolio.py::test_portfolio_layout_and_callbacks` |
| A-21 | Backtesting-Sektion | I `integration/test_dashboard_backtesting.py` |
| A-22 | Gleichgewichtung | I `integration/test_dashboard_portfolio.py::test_portfolio_layout_and_callbacks`; R nur für die verbleibenden Typen (`test_portfolio_reference.py`) |
| A-23 | Renditebasis des Portfolios | R `regression/test_portfolio_reference.py::test_window_equals_main_cleaning` (gleiche Historie); U `unit/test_portfolio.py::test_window_starts_at_latest_first_valid_return` |
| A-24 | Zukünftige Portfoliorendite | U `unit/test_portfolio.py::test_future_returns_*` (keine Referenz, A-11) |
| A-25 | Gültigkeit der Gewichte | R `regression/test_portfolio_reference.py` (Toleranz 0,001 wegen Rundung in `main`); U `unit/test_portfolio.py` |

## 6. Testergebnisse

| Zeitpunkt | Ergebnis |
|---|---|
| AP 15 (2026-12-21, inkl. Nachtrag) | 596 grün, inkl. `slow` und `regression` |
| AP 16 (2026-12-21) | 614 grün, inkl. `slow` und `regression` |
| Regressionsprüfung Phase 8 (2026-12-22) | 621 grün (383 unit, 164 integration, 74 regression; 31 `slow`), keine übersprungenen Tests; nach der Korrektur des Thread-Befunds im Dashboard 623 grün; erweiterter R-Lauf über alle 36 Ticker: 305 grün |

## 7. Offene Punkte und Hinweise

- `model_versions.evaluation_log_path` bleibt als ungenutzte Spalte (AP 16, X1). Sie kann bei einem späteren Migrationsschritt der Historientabellen entfallen.
- Postgres-Wechsel: Die ID-Spalten sind für die Anpassung markiert (Q20j); das ist ein eigenes Vorhaben mit Neuaufbau (Q12).
- Die Notebooks unter `notebooks/` sind nicht versioniert und nicht Teil der Anwendung. `arima_analysis.ipynb` nutzt `pmdarima`, `statsmodels` und `matplotlib`, die nicht mehr in `requirements.txt` stehen.
- Referenzdaten: Die Portfolio-Artefakte in `data/processed/` sind keine Referenz (H-03). Die features-Datei weicht beim Kurs um float32-Genauigkeit von `main` ab (H-04); die R-Tests rechnen deshalb mit dem Kurs aus `main`.
- Regressionstests prüfen standardmäßig 3 Ticker (Q20m); der Lauf über alle 36 ist mit `QUANTX_REGRESSION_ALL=1` jederzeit wiederholbar.
- [offen: Restpunkte aus Phase 9]
