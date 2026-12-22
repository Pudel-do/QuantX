# MIGRATION_REPORT – QuantX

**Status: abgeschlossen und vom Nutzer abgenommen (Phase 9, 2026-12-22).** Branch `013_FeatureIntegration`, Stand nach Commit `388b63c`. Grundlage sind MIGRATION_STATUS (Protokoll je Arbeitspaket), MIGRATION_PLAN, FUNCTION_MATRIX und PROJECT_ANALYSIS; Einzelheiten stehen dort, dieser Bericht fasst zusammen.

## 1. Ergebnis in Kürze

- Die Funktionen aus `main` sind in die Architektur von `011_Database` überführt. Alle 105 Zeilen der Funktionsmatrix sind umgesetzt oder bewusst entfallen, alle 17 Arbeitspakete und die Regressionsprüfung sind vom Nutzer abgenommen.
- Der Altcode aus `main` ist entfernt (AP 16). Eingefrorene Kopien einzelner Altfunktionen liegen nur noch als Testreferenz unter `tests/regression/legacy/`.
- 626 automatisierte Tests sind grün, keiner übersprungen (386 unit, 166 integration, 74 regression; 31 davon `slow`). Der erweiterte Regressionslauf über alle 36 Ticker der Referenzdaten ergibt 305 grüne R-Tests.
- Wo die neue Anwendung bewusst von `main` abweicht, ist das in 25 Einträgen (A-01 bis A-25) mit Entscheidung und Testnachweis festgehalten (Abschnitt 6). Sonst stimmen die Ergebnisse auf den Referenzdaten innerhalb der festgelegten Toleranzen mit `main` überein (meist 1e-9 bis 1e-12; Gewichte 0,001 wegen der Rundung in `main`, A-25).

## 2. Ziel

Die Funktionen aus `main` (funktionale Referenz) wurden in die Architektur von `011_Database` überführt (technisches Ziel). Gearbeitet wurde auf `013_FeatureIntegration`. Die neue Architektur bleibt die Grundlage: SQLite-Schema mit Roh-, abgeleiteten und Historientabellen, Pipeline-Schritte unter `pipeline/`, Fachlogik in `core/`, Datenzugriff über `db/repositories/` und SQL-Views, Darstellung in `dashboard/`.

## 3. Vorgehen

| Phase (CLAUDE.md §9) | Ergebnis | Abschluss |
|---|---|---|
| 1 Analyse beider Branches | PROJECT_ANALYSIS (Q1–Q20, Befunde 9.x) | Entwurf ab 2026-11-28, Ergänzungen bis Phase 4 |
| 2 Funktionsmatrix | FUNCTION_MATRIX: 105 Zeilen in den Bereichen 01–14 und X, Abweichungsregister, Altcode-Ablösung | 2026-12-11 |
| 3 Migrationsplan | MIGRATION_PLAN: Modulschnitt, Zielschema, Konfiguration, 16 APs mit Steckbriefen | 2026-12-11 |
| 4 Freigabe | Plan freigegeben, offene Punkte P-01 bis P-05 entschieden | 2026-12-11 |
| 5–7 Umsetzung je AP | 17 APs (AP 11 geteilt in 11a/11b), je AP Tests, Abnahme und Status | 2026-12-12 bis 2026-12-22 |
| 8 Regressionsprüfung | R-Abdeckung vervollständigt, Lauf über alle 36 Ticker, Nachweistabelle der Abweichungen | 2026-12-22 |
| 9 Abschlussbericht | dieses Dokument | 2026-12-22 |

Arbeitsweise je AP: Vorbereitung mit Empfehlungen, Freigabe durch den Nutzer, Umsetzung, automatisierte Tests (temporäre Test-DB mit Schutz gegen `db/data.db`, Fakes statt Yahoo/FMP, Referenzdaten aus `data/` und `features/` mit Prüfsummen-Manifest, Test-Ticker `4GLD.DE`, `GAGG.MI`, `LYP6.DE` nach Q20m), Abnahme durch den Nutzer mit Pipeline-Läufen, schreibgeschützten Prüfabfragen und manuellen Tests im Dashboard (Q20l), Commit durch den Nutzer.

## 4. Arbeitspakete

| AP | Titel | Funktions-IDs | Abnahme (Commit) |
|---|---|---|---|
| 01 | Fundament: Konfiguration, Einstiegspunkte, Schema-Initialisierung, Tests | F-X.01, F-X.05–F-X.08 | 2026-12-12 (`5b46489`) |
| 02 | Upsert, Laufprotokoll, Orchestrierung | F-X.02–F-X.04, F-13.03 | 2026-12-12 (`9fbbf9d`) |
| 03 | Assets, Stammdaten, Stock-Infos | F-01.01–F-01.05, F-14.04, F-14.05 | 2026-12-12 (`4cdba6b`) |
| 04 | Rohpreise in Originalwährung | F-02.01, F-03.01 | 2026-12-13 (`629dd5c`) |
| 05 | Fundamentaldaten roh | F-14.01, F-14.02 | 2026-12-19 (`7dbec67`) |
| 06 | FX-Kurse und Fundamentaldaten in EUR | F-02.02, F-03.02, F-14.03 | 2026-12-19 (`ae8a17f`) |
| 07 | Vorverarbeitung, Indikatoren, Renditen | F-04.01–F-04.03, F-05.01–F-05.03, F-06.01, F-06.02 | 2026-12-19 (`ba74428`) |
| 08 | Kennzahlenmodul | F-06.03–F-06.07, F-08.03 | 2026-12-19 (`8962965`) |
| 09 | MA-Strategie | F-05.04–F-05.06 | 2026-12-19 (`d877b94`) |
| 10 | ML-Kern und Modellkonfigurationen | F-07.01–F-07.06, F-07.08, F-09.01 | 2026-12-19 (`d34b77d`) |
| 11a | Bewertung, Versionen, Auswahl, Forecast-Pipeline | F-07.09, F-07.10, F-08.01, F-08.02, F-08.05, F-09.02–F-09.07, F-09.09, F-09.10 | 2026-12-19 (`4b89cfd`) |
| 11b | Tuning, Aufbewahrung, Wartung | F-01.06, F-07.07, F-08.04, F-09.08 | 2026-12-20 (`6c42d50`) |
| 12 | Dashboard-Grundgerüst | F-01.07, F-12.01–F-12.03, F-12.15, F-12.16, F-13.01, F-13.02 | 2026-12-20 (`cee7f39`) |
| 13 | Market-Sektion | F-12.04–F-12.06 | 2026-12-20 (`023ba48`) |
| 14 | Portfolio (mit Nachträgen N1–N7) | F-10.01–F-10.08, F-11.01–F-11.05, F-12.07, F-12.08 | 2026-12-20 (`74c51f7`, `5d40b0c`) |
| 15 | Technical und Backtesting (mit Nachtrag W1–W4) | F-12.09–F-12.14 (+ Darstellung F-08.04) | 2026-12-21 (`4857641`) |
| 16 | Altcode-Bereinigung | F-02.03, F-04.04, F-07.11, F-08.06, F-09.11, F-10.09, F-11.06, F-X.09 | 2026-12-22 (`8774c78`, `c3749b9`) |
| Phase 8 | Regressionsprüfung Y1–Y6, Korrektur Z1 (Thread-Sicherheit im Dashboard) | F-10.06 (R-Test), Abweichungsregister | 2026-12-22 (`aa6a76d`) |
| Nachtrag | B1 Tooltip der Holdout-Tabelle, B2 Markierung des Portfolio-Laufs | F-12.09 | 2026-12-22 (`388b63c`) |

Die Commit-Kennungen von AP 07 und AP 11b stammen aus der Git-Historie (Commit-Nachricht „Implementing WP 07“ bzw. „WP 11b“), die übrigen aus den Abnahmevermerken in MIGRATION_STATUS.

## 5. Zielarchitektur (Ergebnis)

**Einstiegspunkte** (alle laden `.env`, Logging und Konfiguration erst in `main()`, F-X.07):
- `run_pipeline.py`: Datenpipeline. Schema → Assets und Stammdaten → Rohpreise → Fundamentaldaten roh → FX-Kurse → `process_prices` (EUR, Indikatoren, Renditen) → MA-Strategie → Fundamentaldaten in EUR. Lauf in `pipeline_runs`, Fehler je Asset ohne Abbruch.
- `run_forecast_pipeline.py`: Erst-Training bzw. Refit je aktiver Konfiguration, Holdout-Bewertung, Auswahl nach minimalem RMSE, Full-Fit, `future`-Prognose, Aufbewahrung; Optionen `--ticker`, `--force-refit`, `--tune`, `--tune-all`.
- `run_maintenance.py`: `reset-schema --derived | --raw | --all`, `remove-asset`, `deactivate-tuned`.
- `app.py`: Dash-Dashboard mit den Sektionen Market, Portfolio, Technical, Backtesting.

**Schichten:**
- `core/`: Fachlogik ohne DB- und Dash-Zugriff (`metrics`, `indicators`, `fx`, `strategy`, `portfolio`, `models`/`base_model`, `model_configs`), dazu `finance_adapter` (Yahoo/FMP) und `dashboard_adapter` (liest Views, cacht je `run_id`, liefert DataFrames).
- `pipeline/`: Schritte der Datenpipeline und `pipeline/forecast/` (`refit`, `tuning`, `retention`).
- `db/`: Engine und Repositories je Tabelle; Schema-Initialisierung mit `CREATE … IF NOT EXISTS`.
- `dashboard/`: Layout, Sektionen mit Callbacks, Figuren, Tabellenfabrik, Kennzahlenkacheln.
- `config/`: `parameter.example.json` als versionierte Vorlage, lokale `parameter.json`, zentrales Laden und Prüfen in `settings.py` (F-X.05, F-X.06).

**Datenbank (`sql/schema/`, 13 Tabellen und 1 Index):**

| Kategorie | Tabellen | Verhalten |
|---|---|---|
| Stammdaten | `assets` | Upsert, bleibt bei `--raw` erhalten (Q20n) |
| Rohdaten | `raw_prices` (Originalwährung), `fundamentals_raw`, `fx_rates` | Upsert, übernimmt rückwirkende Anpassungen |
| Abgeleitet | `price_features` (EUR, Indikatoren, `sma_opt_*`), `return_features`, `fundamentals` (EUR), `ma_strategy` | je Asset und Lauf neu berechnet |
| Historie | `stock_infos`, `pipeline_runs`, `model_configs`, `model_versions`, `forecasts` (+ Index `idx_forecasts_asset_kind_target`) | wird nie automatisch gelöscht |

**Views (`sql/dashboard/`, 8):** `v_returns`, `v_latest_price`, `v_active_model`, `v_latest_future_forecast`, `v_forecast_backtest`, `v_model_evaluations`, `v_holdout_evaluation`, `v_latest_stock_info`. Der im Plan zunächst vorgesehene View `v_asset_names` ist in AP 12 entfallen (O5: Anzeigename an genau einer Stelle im Adapter). Views entstehen mit `CREATE VIEW IF NOT EXISTS` beim Datenlauf; geänderte Views werden nur bei `reset-schema` neu angelegt.

**Modelle:** Dateien unter `models/<TICKER>/<model_id>/` (`.keras` und Scaler per `joblib`), Metadaten in `model_versions`; die Aufbewahrung behält die Dateien der letzten `model_files_keep` Versionen je Asset plus das aktive Modell.

## 6. Bewusste Abweichungen von `main`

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

## 7. Testergebnisse

| Zeitpunkt | Ergebnis |
|---|---|
| AP 01 (2026-12-12) bis AP 14 (2026-12-20) | von 101 auf 560 Tests gewachsen, je AP grün (Einzelwerte in MIGRATION_STATUS Abschnitt 4) |
| AP 15 (2026-12-21, inkl. Nachtrag) | 596 grün, inkl. `slow` und `regression` |
| AP 16 (2026-12-21) | 614 grün |
| Regressionsprüfung Phase 8 (2026-12-22) | 621 grün, keine übersprungenen Tests; nach Korrektur Z1 623 grün; erweiterter R-Lauf über alle 36 Ticker: 305 grün |
| Nachtrag B1/B2, Endstand (2026-12-22) | **626 grün** (386 unit, 166 integration, 74 regression; 31 `slow`), keine übersprungenen Tests, keine FutureWarning, etwa 5–11 Minuten |

Befehle: `.venv/Scripts/python.exe -m pytest` (vollständig), `-m "not slow"` (schnell), `QUANTX_REGRESSION_ALL=1` für den R-Lauf über alle 36 Ticker.

## 8. Befunde aus Regressionsprüfung und Abnahmen

| Befund | Ursache | Behandlung |
|---|---|---|
| R-Test für F-10.06 fehlte | Portfolio-Kennzahlen nur mit U/I-Tests belegt | R-Test gegen `get_portfolio_performance` aus `main` ergänzt (Y1) |
| Kursabweichung bei 10 von 36 Tickern (H-04) | `features/daily_trading_data.pkl` stammt aus einem späteren Yahoo-Abruf, Kurse weichen in float32-Genauigkeit ab | R-Tests rechnen mit dem Kurs aus `main`; Abweichung der Eingabe durch einen eigenen Test begrenzt; der Code stimmt für alle 36 Ticker auf ≤ 5,4e-16 |
| Portfolio-Artefakte in `data/processed/` nicht nachrechenbar (H-03) | älterer Stand mit anderem Asset-Universum | keine Referenz; dokumentiert |
| `ModuleNotFoundError: bs4` nach der Abnahme von AP 16 | `beautifulsoup4` ist eine Abhängigkeit von `yfinance`, nicht des Projektcodes | wieder installiert; bleibt als indirekte Abhängigkeit außerhalb von `requirements.txt` |
| `ValueError: Invalid value` beim ersten Laden des Dashboards | plotly express legt Teile der geteilten Vorlage beim ersten Zugriff ohne Sperre an; zwei Callbacks liefen gleichzeitig | Sperre um alle Aufrufe von plotly express (Z1), Thread-Test mit Gegenprobe |
| Tooltip der Holdout-Tabelle verschwand nach 2 s; Portfolio-Lauf nicht erkennbar | Standard `tooltip_duration` der DataTable; fehlende Markierung | `tooltip_duration=None` für die Spalte „Model“ (B1), Markierung „◆ Portfolio“ (B2) |

## 9. Offene Punkte und Empfehlungen

Keiner der Punkte verhindert den Betrieb; alle sind dokumentiert.

1. **`model_versions.evaluation_log_path`** bleibt als ungenutzte Spalte (AP 16, X1). Sie kann bei einem späteren Migrationsschritt der Historientabellen entfallen (Q20n).
2. **Postgres-Wechsel:** Die vier ID-Spalten (`assets`, `pipeline_runs`, `model_configs`, `model_versions`) sind für die Anpassung markiert (Q20j). Das ist ein eigenes Vorhaben mit Neuaufbau (Q12).
3. **Prognoseläufe ohne Obergrenze:** Metadaten und Prognosen bleiben dauerhaft (Q7a, F-09.08); die Auswahl „Out-of-Sample Forecasts“ wächst um etwa einen Eintrag je Lauf mit neuen Daten. Bei Bedarf könnte die Anzeige auf die letzten N Läufe begrenzt werden.
4. **plotly 5.23.0:** Die Sperre aus Z1 umgeht ein Thread-Problem der Bibliothek. Bei einem späteren Update von plotly kann geprüft werden, ob es behoben ist; der Test `tests/unit/test_dashboard_figures_threads.py` bleibt als Absicherung.
5. **Referenzdaten:** Die Dateien in `data/` und `features/` sind lokal (gitignored) und nur über das Prüfsummen-Manifest abgesichert. Eine Sicherungskopie ist Voraussetzung für die R-Tests (Q20h). Regressionstests prüfen standardmäßig 3 Ticker (Q20m); der Lauf über alle 36 bleibt wiederholbar.
6. **Notebooks:** `notebooks/` ist nicht versioniert und nicht Teil der Anwendung. `arima_analysis.ipynb` nutzt `pmdarima`, `statsmodels` und `matplotlib`, die nicht in `requirements.txt` stehen.
7. **PROJECT_OVERVIEW.md:** ✅ erledigt (2026-12-22, auf Wunsch des Nutzers nach der Abnahme). Das Dokument beschreibt jetzt die Zielarchitektur, den Ablauf der vier Einstiegspunkte, das Datenmodell, die Fachlogik und das Migrationsergebnis.
8. **Branches:** `013_FeatureIntegration` enthält den Endstand. Ob und wie er nach `main` übernommen wird, ist eine Entscheidung des Nutzers (CLAUDE.md §6: kein Merge ohne ausdrückliche Freigabe).
