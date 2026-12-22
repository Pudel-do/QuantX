# QuantX – Migrationsstatus (MIGRATION_STATUS)

Stand: 2026-12-22 (Migration abgeschlossen) · Branch: `013_FeatureIntegration`

---

## 1. Einstieg in eine neue Sitzung

Diese Dateien in dieser Reihenfolge lesen:

| # | Datei | Umfang | Zweck |
|---|---|---|---|
| 1 | `CLAUDE.md` | vollständig | Projektregeln |
| 2 | `PROJECT_OVERVIEW.md` | vollständig | fachlicher Überblick |
| 3 | `MIGRATION_STATUS.md` | vollständig | aktuelle Phase, nächster Schritt |
| 4 | `FUNCTION_MATRIX.md` | vollständig (Kap. 0 = Regeln und Vorgehen) | Matrix und bisheriger Stand |
| 5 | `PROJECT_ANALYSIS.md` | **nur gezielt**: §10 (Entscheidungen der Q-Nummern des aktuellen Blocks), §4/§5 (Ist-Stand der betroffenen Bereiche), §9 (Befunde) | Entscheidungen und Belege |

**Ab Phase 5 (Umsetzung) gilt stattdessen diese Liste.** Ein AP wird gezielt gelesen, nicht das gesamte Dokument:

| # | Datei | Umfang | Zweck |
|---|---|---|---|
| 1 | `CLAUDE.md` | vollständig | Projektregeln |
| 2 | `PROJECT_OVERVIEW.md` | vollständig | fachlicher Überblick |
| 3 | `MIGRATION_STATUS.md` | vollständig | aktuelles AP, Stand, offene Punkte, nächster Schritt |
| 4 | `MIGRATION_PLAN.md` | Kap. 0 (Regeln), Kap. 1 (Modulschnitt), Kap. 5 (**Steckbrief des aktuellen AP**), Kap. 6 (Ablauf, Tests, Abnahme); Kap. 2/3 nur die Tabellen bzw. Konfigurationsteile, die das AP anlegt oder ändert | Umfang, Dateien, Tests, Abnahme |
| 5 | `FUNCTION_MATRIX.md` | Kap. 0 (Legende), die Zeilen des AP (Suche nach `\| AP xx \|`), die dort genannten A-Einträge aus Kap. 3, die Altteile des AP aus Kap. 4 | Zielbild je Funktion, Abweichungen und ihre Tests |
| 6 | `PROJECT_ANALYSIS.md` | **nur** die Q-Nummern aus der Spalte „Basis“ der AP-Zeilen (§10), bei Bedarf §4/§5/§9 zu den betroffenen Bereichen | Entscheidungen und Belege |
| 7 | Quellcode | die im Steckbrief genannten Dateien in `013`; Altlogik aus `main` nur per `git show main:<Pfad>` | Ist-Stand vor der Änderung |

PROJECT_ANALYSIS.md ist zu groß für einen einzigen Lesevorgang. Sie wird abschnittsweise gelesen (z. B. per Suche nach `Q5`, `### 4.4`).
Quellcode aus `main` wird nur per `git show main:<Pfad>` gelesen; kein Branchwechsel.

**Testregeln ab Phase 5 (Kurzfassung, Details MIGRATION_PLAN 6.1/6.4):**
- Tests prüfen nur die **Test-Ticker** `4GLD.DE`, `GAGG.MI`, `LYP6.DE` (`TEST_TICKERS` in `tests/regression/reference.py`, Q20m), nicht alle 36 Ticker der Referenzdaten.
- Referenzdaten nur über `load_reference()` (Prüfsumme gegen `tests/regression/reference_manifest.json`) und `select_tickers()`.
- Tests laufen auf der Fixture `test_db` (temporäre SQLite-DB). Die Schutzprüfung in `tests/conftest.py` blockiert `db/data.db`. Yahoo/FMP werden nie aufgerufen (gefälschter `FinanceAdapter`).
- Aufruf: `.venv/Scripts/python.exe -m pytest` (schnell: `-m "not slow"`).

---

## 2. Phasen (CLAUDE.md §9)

| # | Phase | Status | Ergebnis |
|---|---|---|---|
| 1 | Analyse beider Branches | ✅ abgeschlossen | `PROJECT_ANALYSIS.md` (Q1–Q17 beantwortet; Q18/Q19 aus der Funktionsmatrix ergänzt) |
| 2 | Funktionsmatrix | ✅ abgeschlossen (2026-12-11) | `FUNCTION_MATRIX.md` (Blöcke A–C freigegeben, K-01 bis K-23 entschieden) |
| 3 | Migrationsplan | ✅ abgeschlossen (2026-12-11) | `MIGRATION_PLAN.md` (Kap. 0–7, 16 APs, E-01 bis E-10, P-01 bis P-04 entschieden) |
| 4 | Freigabe des Plans | ✅ freigegeben (2026-12-11) | Spalte „AP“ der Matrix gefüllt; AP-Tabelle in Abschnitt 4 |
| 5–8 | Umsetzung je Arbeitspaket, Tests, Regression | ✅ abgeschlossen (AP 01–16 und Regressionsprüfung abgenommen, 2026-12-22; Abschnitt 6) | siehe Abschnitt 4 und 5 |
| 9 | Abschlussbericht | ✅ abgenommen 2026-12-22 (Abschnitt 7) | `MIGRATION_REPORT.md` |

---

## 3. Phase 2 – Funktionsmatrix

Regeln, Spalten, Blockeinteilung und Vorgehen: `FUNCTION_MATRIX.md` Kap. 0.

| Block | Bereiche | Status | Bemerkung |
|---|---|---|---|
| A – Daten | 01–06, 14, Kap. 2 | ✅ freigegeben (2026-12-08) | erstellt 2026-12-07; offene Punkte K-01 bis K-07 und Nachtrag FX (Q18h) am 2026-12-08 entschieden; Hinweis H-01 |
| B – ML | 07–09 | ✅ freigegeben (2026-12-08) | erstellt 2026-12-08; offene Punkte K-08 bis K-15 am 2026-12-08 entschieden; Nachtrag K-16 (Q19i) am 2026-12-09; Hinweis H-02 |
| C – Portfolio, Dashboard, Querschnitt | 10–13, X; Gesamtprüfung | ✅ freigegeben (2026-12-11) | 43 Zeilen (F-10.01–F-10.09, F-11.01–F-11.06, F-12.01–F-12.16, F-13.01–F-13.03, F-X.01–F-X.09); Platzhalter `X:…` ersetzt; Kap. 2 (D-16, D-17 neu), Kap. 3 (A-19 bis A-22), Kap. 4 fortgeschrieben; Gesamtprüfung Kap. 6; offene Punkte K-17 bis K-23 |
| Offene Punkte Block C (Kap. 5) | – | 🔄 in Arbeit (ab 2026-12-11) | Entscheidungen → PROJECT_ANALYSIS §10, Q20. **K-17 ✅ (Q20b, 2026-12-11):** gemeinsames Fenster für die gesamte Portfolio-Sektion (Variante A), belegt an den Referenzdaten; F-10.01 → Korrigieren, F-12.08 und A-19 angepasst, neue Abweichung A-23. **K-18 ✅ (Q20c, 2026-12-11):** zukünftige Portfoliorendite mit Schritt 1 ab dem Ist-Kurs, Zuordnung über `target_date`, ältere Prognosen gekennzeichnet, Zukunftslinie nur bei Reglerende am Datenrand, Assets ohne Prognose nach C1 (Q5g-Detail damit entschieden); F-10.07 → Korrigieren, F-12.08 und F-13.01 ergänzt, neue Abweichung A-24. **K-19 ✅ (Q20d, 2026-12-11):** Custom nur bei gültiger Summe, fehlgeschlagene Optimierung protokolliert und ausgeblendet, kein Sonderfall für einen Bestandteil, Rundung nur in der Anzeige; F-10.03, F-10.04 (→ Korrigieren), F-11.05 (→ Korrigieren), F-12.08 angepasst, neue Abweichung A-25. **K-20 ✅ (Q20e, 2026-12-11):** Struktur aus `013`, Stilarten aus `main`, Konfiguration je Tabelle, gemeinsame Tabellenfabrik, ein Styling-Callback je Tabelle; F-12.15 → Anpassen, keine fachliche Abweichung; ergänzt um Verbesserungen der Stilarten S1–S7 (S2 relative Skala, S7 Vorzeichen statt neuer Palette). **K-21 ✅ (Q20f, 2026-12-11):** drei Regler über eine gemeinsame Funktion, Zeitstempel mit UTC-Umrechnung, Wertebereich über alle Assets aus dem Cache, Textanzeige des Zeitraums; F-12.03 → Anpassen. **K-22 ✅ (Q20g, 2026-12-11):** versionierte Vorlage `parameter.example.json` ohne automatisches Kopieren, zentrales Laden und Prüfen ohne neue Abhängigkeit (Abbruch vor dem ersten Schreibzugriff), `get_data` entfällt; F-X.06 → Neu, F-X.05, F-13.03 und Kap. 4 angepasst. **K-23 ✅ (Q20h, 2026-12-11):** `.env`, Logging und Konfiguration in der Startfunktion aller drei Einstiegspunkte, `requirements.txt` (UTF-8, direkte Abhängigkeiten) plus `requirements-dev.txt`, Test-DB-Fixture mit Schutzprüfung gegen `db/data.db`, Referenzdaten mit Prüfsummen-Manifest (D1), Marker `regression`/`slow`; F-X.07 → Anpassen, F-X.08 → Neu, Kap. 4 ergänzt (`db/engine.py`, `app.py`). **Alle Punkte K-17 bis K-23 entschieden; Q20 beantwortet.** |
| Review Block C: Startparameter | – | ✅ geklärt (2026-12-09) | `base_start` bleibt Start des Datenabrufs; `model_start` wird zu `data_start` (Modell-Standardwerte, je Konfiguration überschreibbar, Q19h); F-X.05 präzisiert; Prüfung `data_start` ≥ `base_start` in die Empfehlung zu K-22 aufgenommen |
| Review Block C: Gleichgewichtung | – | ✅ entschieden (2026-12-09) | Portfoliotyp Gleichgewichtung entfällt → PROJECT_ANALYSIS Q20a; F-10.05 „Entfällt“, F-11.01 angepasst, A-22; Startwert der Optimierer bleibt |
| Nachtrag K-16 (Kap. 5) | – | ✅ entschieden (2026-12-09) | Rückfrage zu K-15: Änderung von `prediction_days` → Q19i (Variante A: Horizont in `model_versions`, Refit-Auslöser, Auswahl nur bei gleichem Horizont, Mindesthistorie); angepasst F-07.03, F-08.02, F-09.01, F-09.02, F-09.04, F-09.06, D-11 |
| Offene Punkte Block B (Kap. 5) | – | ✅ entschieden (2026-12-08) | K-08 bis K-15 → PROJECT_ANALYSIS §10, Q19a–Q19h; neue Abweichungen A-15 bis A-18; K-12 abweichend von der Empfehlung mit eigener Forecast-Pipeline (Q19e), ergänzt um Erst-Training und Pipeline-Optionen |
| Offene Punkte Block A (Kap. 5) | – | ✅ entschieden (2026-12-08) | K-01 bis K-07 → PROJECT_ANALYSIS §10, Q18a–Q18g; Nachtrag aus dem Review: FX-Kurse (Q18h, F-02.02), Klarstellung D-04/D-05; daraus neue Abweichungen A-06 bis A-10. K-07 ist neu aus K-04 entstanden |

**Phase 3 – Vorgehen (freigegeben 2026-12-11):** sechs Schritte und zwei Review-Runden nach MIGRATION_PLAN Kap. 0.3; etwa 15 APs; nach jedem AP laufen Datenpipeline und Tests, das Dashboard darf zwischen AP 02 und AP 12 eingeschränkt sein. Ergänzt: Regel 8 (technisches Refactoring übernommener Logik mit Nachweis der Gleichheit) und Steckbrief-Feld „Optimierungen“; CLAUDE.md bleibt unverändert.

**Runde 1 – Entwurf (2026-12-11):** MIGRATION_PLAN Kap. 1 (Modulschnitt, E-01 bis E-04, E-08), Kap. 2 (Zielschema mit 13 Tabellen und 6 Views, E-05, E-09), Kap. 3 (Konfigurationsaufbau, E-06, E-07), Kap. 4 (16 APs; alle 105 Zeilen genau einmal zugeordnet, keine Vorwärtsabhängigkeit, per Skript geprüft). Offene Punkte P-01 (ID-Vergabe und Portabilität) und P-02 (Primärschlüssel `forecasts` bei wiederholten Läufen). Korrektur in der Matrix: Schrittfolge in F-X.03 nach Q18h (FX nach den rohen Fundamentaldaten). **P-03 ✅ (Q20i, 2026-12-11):** MA-Strategie im Dashboard wie `main` (Fenster statisch, Berechnung über die gesamte Historie, nur Zuschnitt; Outperformance mit Optimierungszeitraum beschriftet); F-12.11 präzisiert. Tabelle `fundamentals_eur` in `fundamentals` umbenannt (Nutzer), Tabellennamen D-07 bis D-09 in der Matrix eingetragen; Tuning-Ergebnisse: nur beste Kombination wie Q19e (bestätigt). **P-01 ✅ (Q20j, 2026-12-11):** `INTEGER PRIMARY KEY` mit Markierung für einen Postgres-Wechsel. **P-02 ✅ (Q20k, 2026-12-11):** PK von `forecasts` wie Q7, Wiederholung ohne neue Daten erzeugt keine Kopie (`ON CONFLICT DO NOTHING`); F-07.09 präzisiert. Alle offenen Punkte P-01 bis P-03 entschieden.

**Runde 1 ✅ freigegeben (2026-12-11):** Kap. 0–4 mit E-01 bis E-09, P-01 bis P-03.

**Runde 2 – Entwurf (2026-12-11):** MIGRATION_PLAN Kap. 5 (16 Steckbriefe mit F-IDs, ersetzten Altteilen aus Matrix Kap. 4, Dateien, Optimierungen nach Regel 8, Tests aus Kap. 3, Abnahme, Risiken, Größe), Kap. 6 (Ablauf je AP, gestufter Neuaufbau E-10, Altcode und eingefrorene Referenzfunktionen, externe Dienste in Tests, Dokumentation, Gesamtrisiken). Offener Punkt P-04 (Abnahmeläufe gegen `db/data.db`). **P-04 ✅ (Q20l, 2026-12-11):** Variante A. Claude setzt um, führt alle automatisierten Tests aus (Test-DB, Fakes, Referenzdateien) und liefert je AP eine Abnahme-Checkliste. Der Nutzer führt die Pipeline-Läufe, die schreibgeschützten Prüfabfragen auf `db/data.db`, die M-Tests im Dashboard und die einmaligen Testabrufe gegen Yahoo/FMP aus. Claude wertet die gemeldeten Ergebnisse aus.

**Runde 2 ✅ und Gesamtplan ✅ freigegeben (2026-12-11).** Spalte „AP“ der Matrix per Skript gefüllt (105 Zeilen, jede genau einem AP zugeordnet, keine Vorwärtsabhängigkeit). AP-Tabelle in Abschnitt 4 angelegt. Korrektur im Plan: Regel 4 verweist auf AP 16 (Altcode-Bereinigung) statt AP 15.

**Nächster Schritt (überholt 2026-12-12, aktueller Stand in Abschnitt 5):** Neue Sitzung, Einstieg nach Abschnitt 1 (Liste ab Phase 5). Vorbereitung von AP 01: Branch und `git status` prüfen, Steckbrief AP 01 mit Dateien, Optimierungen und offenen Fragen vorstellen, **Freigabe zum Start abwarten**. Vor AP 01 durch den Nutzer: Sicherungskopie von `data/` und `features/` außerhalb des Projekts (Q20h (d)). Vor AP 12 zu entscheiden: Anzeige des Datenstands (F-12.16, Q9a). Hinweis an den Nutzer: Sicherungskopie von `data/` und `features/` außerhalb des Projekts empfohlen (Q20h (d)). Vorgemerkt für den Plan: Konfigurationsumbau `parameter.json` (F-X.05), `pipeline_runs.pipeline` und zwei Pipeline-Einstiegspunkte (Q19e), Anzeige Kursdatum der Long-Positionen (Q18e), optionale Anzeige von Modellherkunft und Datenstand (Q19e, Q9a), Dashboard nur mit neuester `future`-Prognose je Asset (Q19i). Commits erstellt der Nutzer selbst.

---

## 4. Arbeitspakete

Schnitt und Reihenfolge nach MIGRATION_PLAN Kap. 4, Einzelheiten im Steckbrief (Kap. 5). Jedes Arbeitspaket vermerkt, welche Funktions-IDs es umsetzt und **welche Altteile es ersetzt** (Q14; Checkliste für die Altcode-Bereinigung in AP 16, vgl. FUNCTION_MATRIX Kap. 4). Altteile werden funktional abgelöst und erst in AP 16 gelöscht.

Status: ⏳ offen · 🔄 in Arbeit · 🧪 umgesetzt, Abnahme durch den Nutzer offen (Q20l) · ✅ abgenommen

| AP | Titel | Funktions-IDs | Ersetzte Altteile (Kurzform, vollständig im Steckbrief) | Status | Tests / Abnahme |
|---|---|---|---|---|---|
| 01 | Fundament: Konfiguration, Einstiegspunkte, Schema-Initialisierung, Tests | F-X.01, F-X.05, F-X.06, F-X.07, F-X.08 | Parameter `env`, `sma_short`/`sma_long`, `refit_epochs`, globale Modellparameter; `db/init_tables.py`, `misc/schema_utils.drop_all_tables`/`init_schema`, Import-Nebeneffekte | ✅ | `pytest` 101 grün (2026-12-12); vom Nutzer abgenommen 2026-12-12 (Commit `5b46489`) |
| 02 | Upsert, Laufprotokoll, Orchestrierung | F-X.02, F-X.03, F-X.04, F-13.03 | `RunPipeline.py`, Parameter `get_data` | ✅ | `pytest` 120 grün (2026-12-12); vom Nutzer abgenommen 2026-12-12 (Commit `9fbbf9d`) |
| 03 | Assets, Stammdaten, Stock-Infos | F-01.01–F-01.05, F-14.04, F-14.05 | `GetAndProcessData.get_stock_infos`, `FinanceAdapter.get_stock_infos`/`get_company_name` | ✅ | `pytest` 140 grün (2026-12-12, inkl. P-05 → Q20n); vom Nutzer abgenommen 2026-12-12 (Commit `4cdba6b`) |
| 04 | Rohpreise in Originalwährung | F-02.01, F-03.01 | `GetAndProcessData.get_merged_quotes`/`get_daily_stock_data`, `misc/utils.rename_yfcolumns` | ✅ | `pytest` 149 grün (2026-12-13, auch durch den Nutzer); vom Nutzer abgenommen 2026-12-13 (Commit `629dd5c`) |
| 05 | Fundamentaldaten roh | F-14.01, F-14.02 | `GetAndProcessData.get_fundamentals`, `drop_duplicate_fundamental_cols` | ✅ | `pytest` 180 grün (2026-12-13, inkl. Q20o; erneut 2026-12-19); vom Nutzer abgenommen 2026-12-19 (Commit `7dbec67`) |
| 06 | FX-Kurse und Fundamentaldaten in EUR | F-02.02, F-03.02, F-14.03 | `FinanceAdapter._fundamental_converter` | ✅ | `pytest` 210 grün (2026-12-19, auch mit `slow`); vom Nutzer abgenommen 2026-12-19 (Commit `ae8a17f`) |
| 07 | Vorverarbeitung, Indikatoren, Renditen | F-04.01–F-04.03, F-05.01–F-05.03, F-06.01, F-06.02 | `FinanceAdapter._quote_converter`, `ForecastModeling.feature_engineering`, `misc/utils.calculate_returns`, `process_prices.clean_data` | ✅ | `pytest` 235 grün (2026-12-19, inkl. R gegen `main`); vom Nutzer abgenommen 2026-12-19 (Checkliste Punkt 4/6 korrigiert, s. Protokoll) |
| 08 | Kennzahlenmodul | F-06.03–F-06.07, F-08.03 | `misc/utils.calc_total_return`, `calc_annualized_mean_return`, `calc_annualized_vola`, `cumulate_returns` | ✅ | `pytest` 269 grün (2026-12-19, inkl. R gegen `main`); vom Nutzer abgenommen 2026-12-19 (Commit `8962965`) |
| 09 | MA-Strategie | F-05.04–F-05.06 | `DataAnalysis.py` (Backtesting, Optimierung), `misc/utils.ts_train_test_split` | ✅ | `pytest` 294 grün (2026-12-19, inkl. R gegen `main`); vom Nutzer abgenommen 2026-12-19 (Commit `d877b94`) |
| 10 | ML-Kern und Modellkonfigurationen | F-07.01–F-07.06, F-07.08, F-09.01 | `ForecastModeling.merge_features`/`data_cleaning`/`filter_model_featuers`/`get_feature_scaler` | ✅ | `pytest` 342 grün (2026-12-19, inkl. `slow` und R gegen `main`); vom Nutzer abgenommen 2026-12-19 (Commit `d34b77d`) |
| 11a | Bewertung, Versionen, Auswahl, Forecast-Pipeline | F-07.09, F-07.10 (ohne `--tune`), F-08.01, F-08.02, F-08.05, F-09.02–F-09.07, F-09.09, F-09.10 | `ForecastModeling.model_building`/`model_backtesting`, Refit/Bewertung in `OneStepLSTM`, `get_best_modelid`, `FileAdapter.save_model`/`load_model`, Ordner `models/` (manuell, M6) | ✅ | `pytest` 372 grün (2026-12-19, inkl. `slow` und R); vom Nutzer abgenommen 2026-12-19 (Commit `4b89cfd`) |
| 11b | Tuning, Aufbewahrung, Wartung | F-01.06, F-07.07, F-08.04, F-09.08 | `OneStepLSTM.hyperparameter_tuning`/`_build_model_hp`, `create_in_pred_fig`/`plot_to_image` (ersetzt durch Views, Q5c-Nachtrag), Parameter `use_hp_tuning` | ✅ | `pytest` 424 grün (2026-12-20, inkl. `slow`; Korrektur Tuning-Warnungen); vom Nutzer abgenommen 2026-12-20 (Commit durch den Nutzer) |
| 12 | Dashboard-Grundgerüst | F-01.07, F-12.01–F-12.03, F-12.15, F-12.16, F-13.01, F-13.02 | `misc/utils.rename_dataframe`/`rename_dictionary`, `Visualization.py`, `layout_data.load_active_assets` | ✅ | `pytest` 475 grün (2026-12-20, inkl. `slow`); vom Nutzer abgenommen 2026-12-20 (Commit `cee7f39`) |
| 13 | Market-Sektion | F-12.04–F-12.06 | Inline-Kumulierung und Altkennzahlen im Dashboard-Adapter, `dashboard/callbacks.py` | ✅ | `pytest` 486 grün (2026-12-20, inkl. `slow` und R); vom Nutzer abgenommen 2026-12-20 (Commit `023ba48`) |
| 14 | Portfolio | F-10.01–F-10.08, F-11.01–F-11.05, F-12.07, F-12.08 | `core/portfolio_generator.py`, `get_equal_weights`, Schlüssel `equal` | ✅ | `pytest` 547 grün (2026-12-20, inkl. `slow` und R); vom Nutzer abgenommen 2026-12-20 (Commit `74c51f7`); Nachtrag N1–N5: `pytest` 555 grün, abgenommen 2026-12-20; Nachtrag N6/N7: `pytest` 560 grün, abgenommen 2026-12-20 (Commit `5d40b0c`) |
| 15 | Technical und Backtesting | F-12.09–F-12.14 (+ Darstellung F-08.04) | Technical-/Backtesting-Teil von `main:core/dashboard_adapter.py`, `dashboard/sections/placeholders.py` | ✅ | `pytest` 591 grün (2026-12-21, inkl. `slow` und R); Nachtrag W1–W4 und FutureWarning: `pytest` 596 grün; vom Nutzer abgenommen 2026-12-21 (Commit `4857641`) |
| 16 | Altcode-Bereinigung | F-02.03, F-04.04, F-07.11, F-08.06, F-09.11, F-10.09, F-11.06, F-X.09 | alle Altteile mit Verbleib „ersetzt“/„entfällt“ (FUNCTION_MATRIX Kap. 4) | ✅ | `pytest` 614 grün (2026-12-21, inkl. `slow` und R; erneut durch den Nutzer 2026-12-22); vom Nutzer abgenommen 2026-12-22 (Commit `8774c78`) |

---

## 5. Protokoll je Arbeitspaket

### AP 01 – Fundament · ✅ abgenommen 2026-12-12 (Commit `5b46489`)

**Entscheidungen bei der Vorbereitung (Nutzer, 2026-12-12):**
1. Prüftiefe `forecast`: AP 01 prüft Struktur und Typen der `defaults`, Überschreibungen in `configs` nur mit Schlüsseln aus `defaults`, dazu die Regeln aus Q20g. Modellregeln (z. B. Länge von `neurons` = `n_layers`) kommen in AP 10, der Aufbau von `tuning_search_space` in AP 11. Die Vorlage enthält den Suchraum aus `main:core/models.py:318-425` bereits als Objekt.
2. Test-Ticker statt aller Ticker → Q20m (gilt für alle APs). Das Manifest wurde aus dem gesicherten Referenzstand erzeugt (23 Dateien).
3. `constant.json["port_keys"]["equal"]` bleibt bis AP 14.
4. `app.server` auf Modulebene entfällt (kein WSGI-Betrieb).
5. Claude überträgt die lokale `parameter.json` in die neue Struktur.

**Geänderte und neue Dateien:**
- neu: `config/settings.py` (`load_settings`, `build_settings`, `validate_parameters`, `validate_constants`, `SettingsError`), `config/parameter.example.json`, `run_maintenance.py` (`reset-schema --derived|--raw|--all` mit Bestätigung durch Eingabe des Umfangs), `requirements-dev.txt`, `pytest.ini`, `tests/` (`conftest.py`, `db_guard.py`, `regression/reference.py`, `regression/reference_manifest.json`, Tests in `unit/`, `integration/`, `regression/`)
- angepasst: `db/engine.py` (klare Meldung ohne `DB_TYPE`, Standardpfad relativ zum Projekt, `reset_engine()`), `db/init_tables.py` (nur `CREATE … IF NOT EXISTS`, Tabellen je Umfang `DERIVED_TABLES`/`RAW_TABLES`/`HISTORY_TABLES`, `reset_schema(scope)`), `misc/schema_utils.py` (`list_tables`/`list_views` über `sqlalchemy.inspect`, `drop_tables`, `drop_views`, `init_schema` ohne Reset, fehlende Verzeichnisse werden übersprungen, SQL als UTF-8; `drop_all_tables` entfernt), `core/logging_config.py` (Import-Nebeneffekt bleibt bis AP 16), `app.py` und `run_pipeline.py` (`.env`, Logging, Konfiguration in `main()`), `pipeline/ingest_assets.py`, `pipeline/ingest_raw_prices.py`, `pipeline/process_prices.py` (Werte aus `settings` statt `read_json`; Logik unverändert; Tickerliste wird nicht mehr verändert), `config/constant.json` (`datamodel`, `columns` entfernt), `requirements.txt` (UTF-8, direkte Abhängigkeiten), `.gitignore` (`config/parameter.legacy.json`, `.pytest_cache/`)
- lokal, nicht versioniert: `config/parameter.json` auf die neue Struktur umgestellt (`forecast_ticker` = alle Ticker wie in `main`, Features in Kleinschreibung, `quote_id` = `adj_close`). Die alte Fassung liegt in `config/parameter.legacy.json`.
- Doku: PROJECT_ANALYSIS Q20m, MIGRATION_PLAN 6.4 (Test-Ticker), dieser Status.

**Ersetzte Altteile:** Parameter `env`, `base_end`, `get_data`, `sma_short`/`sma_long`, `refit_epochs`, `use_*`, `order_*` und die globalen Modellparameter (in der neuen Struktur ersetzt); `misc/schema_utils.drop_all_tables`; Reset in `db/init_tables.py`; Import-Nebeneffekte in `app.py`; `constant.json` `datamodel`/`columns`. Die Altskripte aus `main` sind damit nicht mehr lauffähig (gewollt, Kap. 6.3).

**Tests (2026-12-12):** `pytest` → 101 bestanden (davon 24 `regression`); `-m "not regression"` → 77 bestanden. Inhalt:
- U: je Prüfregel aus Q20g; mehrere Fehler zugleich; Vorlage besteht die Prüfung; Laden der Dateien (fehlende `parameter.json` ohne Kopieren, ungültiges JSON); Engine-Meldungen; Schutzprüfung (`db/data.db` absolut, relativ, Standardpfad, Postgres)
- I: `init_schema` zweimal ohne Datenverlust; `reset-schema` je Umfang und mit Abbruch; Einstiegspunkte ohne Seiteneffekte beim Import; Abbruch vor dem ersten Schreibzugriff bei fehlender Konfiguration; `ingest_assets` und `process_prices` mit `settings` (gefälschter `FinanceAdapter`, Test-Ticker)
- R-Hilfsfunktionen: `skip` bei fehlender Datei, Fehler bei abweichender Prüfsumme; alle 23 Referenzdateien stimmen mit dem Manifest überein

**Hinweise:**
- `joblib` steht nicht in `requirements.txt`: Q20h (b) nennt das Paket, im Code wird es aber nicht direkt importiert (es kommt über scikit-learn). Die Altpakete `alpha_vantage`, `beautifulsoup4`, `pmdarima` und `mttkinter` bleiben, bis ihr Code entfernt wird.
- Das MA-Raster hat `stop` inklusive (`GridSettings.values()` = `range(start, stop + 1, step)`, entspricht `main`), wichtig für AP 09.
- Zusätzliche technische Prüfungen über Q20g hinaus: `quote_id` ∈ {`adj_close`, `close`} (E-07); Raster mit `start` > 0 und `step` > 0.

**Abnahme-Checkliste (Nutzer, Q20l):**
1. `.venv/Scripts/python.exe -m pytest` → 101 bestanden.
2. `.venv/Scripts/python.exe run_pipeline.py` → Ausgabe: START/SUCCESS für INITIALIZE TABLES, INGEST ASSETS, INGEST RAW PRICES, PROCESS PRICES; **kein** „Dropping table“ (kein automatischer Reset mehr).
3. Prüfabfrage (schreibgeschützt) auf `db/data.db`: `SELECT a.ticker, COUNT(*), MIN(r.date), MAX(r.date) FROM raw_prices r JOIN assets a USING(asset_id) GROUP BY a.ticker;` → NFLX, MSFT, IWDA.L ab 2020-01-02 bis zum letzten Handelstag; dazu `SELECT ticker, benchmark_flag, active_flag FROM assets;` → nur IWDA.L mit `benchmark_flag` = 1.
4. Konfigurationsprüfung: `.venv/Scripts/python.exe -c "from config.settings import load_settings; print(load_settings().universe)"` → keine Fehler, Ausgabe der Ticker.
5. `.venv/Scripts/python.exe app.py` → Dashboard startet wie bisher (Market-Sektion).
6. Optional: `.venv/Scripts/python.exe run_maintenance.py reset-schema --derived` und die Abfrage mit einer falschen Eingabe beantworten → „Abgebrochen, nichts geändert.“

**Abnahme (2026-12-12):** Checkliste vom Nutzer erfolgreich ausgeführt; Commit `5b46489` durch den Nutzer. Hinweis: `pytest` (Punkt 1) durch den Nutzer nicht separat ausgeführt; abgedeckt durch den Lauf mit 149 bestandenen Tests vom 2026-12-13.

**Nächster Schritt:** AP 02 (siehe unten).

### AP 02 – Upsert, Laufprotokoll, Orchestrierung · ✅ abgenommen 2026-12-12 (Commit `9fbbf9d`)

**Entscheidungen bei der Vorbereitung (Nutzer, 2026-12-12):**
1. Fehlerbehandlung je Asset (Q17e): Nur der Abruf aus externen Quellen wird je Asset abgefangen; dann wird protokolliert und das Asset übersprungen. Leere Rohdaten in `process_prices` ergeben eine Warnung und das Asset wird übersprungen. Fehler in Berechnung oder Schreiben lassen den Schritt fehlschlagen und setzen den Lauf auf `failed`.
2. Fehlerbehandlung in `ingest_assets` (`.info`-Abruf) erst in AP 03.
3. Zeitstempel in `pipeline_runs` in UTC als Text `YYYY-MM-DD HH:MM:SS`.
4. Das Schema wird vor dem Laufbeginn angelegt (außerhalb des Protokolls). Ein Fehler dort ergibt nur einen Logeintrag.
5. `ON CONFLICT DO NOTHING` für `forecasts` (Q20k) kommt erst in AP 11. Bis dahin nutzt `upsert` `DO NOTHING` nur, wenn es keine Nicht-Schlüsselspalten gibt.

**Geänderte und neue Dateien:**
- neu: `sql/schema/05_pipeline_runs.sql` (Kap. 2, CHECK für `pipeline` und `status`, ID mit Markierung nach Q20j), `db/repositories/__init__.py`, `db/repositories/pipeline_runs.py` (`PipelineRunRepository.start`/`finish`/`latest_success`), `tests/unit/test_write_helpers.py`, `tests/unit/test_pipeline_runs.py`, `tests/integration/test_data_pipeline.py`
- angepasst:
  - `misc/schema_utils.py`: `upsert(table, key_cols, df)` mit `INSERT … ON CONFLICT … DO UPDATE` und `replace_for_asset(table, asset_id, df)` (Löschen und Einfügen in einer Transaktion). Beide prüfen die Spaltennamen gegen die Tabelle, quotieren sie und schreiben NaN als NULL. `write_sql` entfällt.
  - `db/init_tables.py`: `pipeline_runs` in `HISTORY_TABLES`.
  - `run_pipeline.py`: `data_steps()` als Schrittliste und `run_data_pipeline(settings, steps=None)` mit Laufprotokoll. Jeder Fehler, auch ein Abbruch mit Strg+C, ergibt `failed`.
  - `pipeline/ingest_raw_prices.py`: Upsert auf (`asset_id`, `date`), Abruf je Asset abgesichert.
  - `pipeline/process_prices.py`: Ersetzen je Asset statt Sammeln am Ende; Berechnung unverändert.

**Ersetzte Altteile:** `RunPipeline.py` (funktional durch `run_pipeline.py` abgelöst; Löschung in AP 16), Parameter `get_data` (bereits in AP 01 entfallen), `misc/schema_utils.write_sql` (entfernt), `INSERT OR IGNORE` in den Pipeline-Schritten.

**Tests (2026-12-12):** `pytest` → 120 bestanden (19 neu).
- U: Upsert aktualisiert ein geändertes `adj_close` und fügt neue Zeilen ein; nicht übergebene Spalten bleiben erhalten; NaN wird zu NULL; Spalte `return` funktioniert; unbekannte Spalten und fehlende Schlüssel werden abgelehnt. `replace_for_asset` lässt andere Assets unberührt, rollt bei einem Fehler zurück und lehnt Zeilen fremder Assets ab. Repository: Start, Ende, nur laufende Läufe abschließbar, CHECK-Bedingungen, `latest_success` je Pipeline.
- I (gefälschter `FinanceAdapter`, Test-Ticker): zwei Läufe ergeben identische Tabellen und zwei `success`-Zeilen; rückwirkend geändertes `adj_close` wird in `raw_prices` und `price_features` übernommen; ein Schrittfehler ergibt `failed` mit `finished_at`; Abruffehler und leere Daten je Asset werden protokolliert, der Lauf endet mit `success`.

**Abnahme-Checkliste (Nutzer, Q20l):**
1. `.venv/Scripts/python.exe -m pytest` → 120 bestanden.
2. `.venv/Scripts/python.exe run_pipeline.py` (1. Lauf). Erwartet: SUCCESS für alle Schritte, „Pipeline run 1 (data) finished successfully“, je Ticker „Upserted … raw prices“ und „Replaced … feature rows“.
3. Prüfabfrage A auf `db/data.db` (schreibgeschützt), Ergebnis notieren:
   ```sql
   SELECT 'raw_prices' AS t, COUNT(*) AS n, ROUND(SUM(adj_close), 4) AS s FROM raw_prices WHERE date < (SELECT MAX(date) FROM raw_prices)
   UNION ALL SELECT 'price_features', COUNT(*), ROUND(SUM(sma_long), 4) FROM price_features WHERE date < (SELECT MAX(date) FROM price_features)
   UNION ALL SELECT 'return_features', COUNT(*), ROUND(SUM(return_vola), 6) FROM return_features WHERE date < (SELECT MAX(date) FROM return_features);
   ```
4. `.venv/Scripts/python.exe run_pipeline.py` (2. Lauf), danach Abfrage A erneut → dieselben Werte. Der letzte Handelstag ist ausgenommen, weil Yahoo ihn während eines Börsentags noch ändern kann.
5. `SELECT * FROM pipeline_runs ORDER BY run_id;` → zwei Zeilen mit `pipeline = 'data'` und `status = 'success'`, `finished_at` gesetzt (UTC).
6. `SELECT asset_id, COUNT(*) FROM price_features GROUP BY asset_id;` entspricht `SELECT asset_id, COUNT(*) FROM raw_prices GROUP BY asset_id;` (je Asset gleiche Zeilenzahl, keine veralteten Zeilen).
7. `.venv/Scripts/python.exe app.py` → Dashboard startet wie bisher.

**Abnahme (2026-12-12):** Checkliste vom Nutzer erfolgreich ausgeführt; Commit `9fbbf9d` durch den Nutzer. Hinweis: `pytest` (Punkt 1) durch den Nutzer nicht separat ausgeführt; abgedeckt durch den Lauf mit 149 bestandenen Tests vom 2026-12-13.

**Nächster Schritt:** AP 03 (siehe unten).

### AP 03 – Assets, Stammdaten, Stock-Infos · ✅ abgenommen 2026-12-12 (Commit `4cdba6b`)

**Entscheidungen bei der Vorbereitung (Nutzer, 2026-12-12):**
1. Ein neuer Ticker ohne verwertbares `.info` (Fehler oder fast leere Antwort ohne Namen und `quoteType`) wird nicht angelegt, nur protokolliert, und im nächsten Lauf erneut versucht. Bei einem bestehenden Asset bleiben Stammdaten und Stock-Infos unverändert, der Lauf geht weiter (Q17e).
2. Ein fehlendes Einzelfeld überschreibt den gespeicherten Stammdatenwert nicht (`COALESCE`).
3. `as_of_date` der Stock-Infos = aktuelles UTC-Datum zum Zeitpunkt des Schritts (≈ Laufbeginn).
4. Ein nicht-numerischer, fehlender oder NaN-Wert ergibt keine Zeile und einen Logeintrag (A-02).
5. `core/asset_adapter.py` wird in AP 03 gelöscht (Code aus `013`, ersetzt durch `db/repositories/assets.py`).
6. Übergang im Dashboard: `core/dashboard_adapter.py` liest `COALESCE(short_name, long_name, ticker) AS name` und filtert nur `benchmark_flag = false`. Die endgültige Lösung kommt in AP 12.
7. Ticker werden mit `.upper().strip()` vereinheitlicht (Liste, Benchmark, Prognose-Liste).

**Geänderte und neue Dateien:**
- `sql/schema/01_assets.sql`: − `name`, − `active_flag`, + `quote_type`, + `forecast_flag`; ID mit Markierung nach Q20j.
- neu `sql/schema/06_stock_infos.sql`: PK (`asset_id`, `as_of_date`, `measure`), `value REAL NOT NULL` (sichert Entscheidung 4 im Schema ab).
- `db/init_tables.py`: `stock_infos` in `HISTORY_TABLES`. Bei `--all` werden Historientabellen vor den Rohtabellen gelöscht, wegen der Fremdschlüssel auf `assets`.
- neu `db/repositories/assets.py` (`get_ids`, `get_tickers`, `get_ticker_ids`, `upsert_master_data`, `set_benchmark` per `=`, `set_forecast_flags` ohne Benchmark) und `db/repositories/stock_infos.py`.
- `pipeline/ingest_assets.py` neu geschrieben: alle Assets ∪ neue Ticker; ein `.info` je Asset; Stammdaten-Upsert; Flags; Stock-Infos.
- `pipeline/ingest_raw_prices.py`, `pipeline/process_prices.py`: neues Repository.
- `core/dashboard_adapter.py`: Übergangsabfrage (Entscheidung 6).
- gelöscht: `core/asset_adapter.py`.
- Tests: neu `tests/integration/test_ingest_assets.py`; der gefälschte `FinanceAdapter` in `test_data_pipeline.py` und `test_pipeline_settings.py` wird jetzt in `pipeline.ingest_assets` eingesetzt.

**Ersetzte Altteile:** `GetAndProcessData.get_stock_infos` (funktional ersetzt, Löschung in AP 16). `FinanceAdapter.get_company_name` (funktional ersetzt durch `short_name` in `assets`; Löschung in AP 16, weil `Visualization.py` es noch nutzt). `FinanceAdapter.get_stock_infos` bleibt unverändert als Lieferant des einen `.info`. `AssetRepository` ist nach `db/repositories/assets.py` umgezogen, `active_flag` entfällt.

**Hinweis:** `FinanceAdapter.get_trade_data` ruft für die Währung noch ein zweites `.info` je Asset auf. Dieser Aufruf entfällt mit AP 04 (Rohpreise in Originalwährung).

**Tests (2026-12-12):** `pytest` → 138 bestanden (18 neu).
- U/I (gezählter Fake, Test-Ticker): Stammdaten und Flags; `.info` genau einmal je Asset und Lauf; die Liste fügt nur hinzu und ein entfernter Ticker wird weiter aktualisiert; geänderter `shortName` wird übernommen; fehlendes Feld behält den gespeicherten Wert; Ticker werden vereinheitlicht.
- Ein neuer Ticker ohne `.info` (Fehler oder fast leer) wird nicht angelegt; ein bestehendes Asset behält bei einem Abruffehler seine Daten.
- `benchmark_flag` per `=` (Ticker `AB_C` gegen `ABXC`); Wechsel der Benchmark; `forecast_flag` nur aus der Liste, nie für die Benchmark, leere Liste möglich.
- Stock-Infos im Langformat; fehlende, nicht-numerische und NaN-Werte ergeben keine Zeile; Historie über zwei Tage; zweiter Lauf am selben Tag erzeugt keine Kopie; Standard-Stichtag ist das UTC-Datum.

**P-05 ✅ entschieden → Q20n (Variante A, 2026-12-12):** `--raw` lässt `assets` stehen (stabile `asset_id` für die Historie), `assets` wird nur mit `--all` gelöscht. Strukturänderungen an `assets` und Historientabellen nur per Migrationsschritt (MIGRATION_PLAN 6.2). Umgesetzt: `MASTER_TABLES` in `db/init_tables.py`, Löschreihenfolge bei `--all` Historie → Roh → `assets`, Hilfetext in `run_maintenance.py`, Tests in `tests/integration/test_schema.py`. `pytest` → 140 bestanden.

**Testabruf Yahoo (Nutzer, 2026-12-12):** `quoteType` vorhanden: MSFT `EQUITY`, IWDA.L `ETF` → Risiko aus dem Steckbrief ausgeräumt. IWDA.L hat die Währung `USD` (relevant für AP 04/06) und kein `forwardPE` (→ keine Zeile in `stock_infos`, A-02).

**Abnahme-Checkliste (Nutzer, Q20l):**
1. `.venv/Scripts/python.exe -m pytest` → 140 bestanden.
2. `.venv/Scripts/python.exe run_maintenance.py reset-schema --all`, Bestätigung `all`. Einmalig wegen der Strukturänderung an `assets` (Q20n); es gehen nur die Testläufe in `pipeline_runs` verloren, `stock_infos` existiert noch nicht.
3. `.venv/Scripts/python.exe run_pipeline.py` → Lauf `success`; Log „Assets updated: 3 of 3; stock info values: …“.
4. `SELECT ticker, long_name, short_name, currency, quote_type, benchmark_flag, forecast_flag FROM assets;` → NFLX, MSFT, IWDA.L mit Namen; `quote_type` EQUITY/ETF; nur IWDA.L mit `benchmark_flag = 1`; `forecast_flag = 1` für NFLX und MSFT.
5. `SELECT a.ticker, s.as_of_date, s.measure, s.value FROM stock_infos s JOIN assets a USING (asset_id);` → `trailingPE`/`forwardPE` für NFLX und MSFT, für IWDA.L nur `trailingPE`; Stichtag = heutiges UTC-Datum.
6. `.venv/Scripts/python.exe app.py` → Market-Sektion zeigt die Kurznamen (Übergang, Entscheidung 6).

**Abnahme (2026-12-12):** Checkliste vom Nutzer erfolgreich ausgeführt; Commit `4cdba6b` durch den Nutzer. Hinweis: `pytest` (Punkt 1) durch den Nutzer nicht separat ausgeführt; abgedeckt durch den Lauf mit 149 bestandenen Tests vom 2026-12-13.

**Hinweis aus der Abnahme – Slider-Fehler durch doppelte Dashboard-Instanz (2026-12-12, geklärt):**
- Beim Verschieben des Zeitraum-Sliders kam sofort `sqlite3.OperationalError: no such column: a.name`, mit der **alten** Abfrage (`a.name`, `a.active_flag`).
- Ursache: Auf Port 8050 liefen zwei Instanzen von `app.py`. Eine war vor der AP-03-Änderung gestartet und hatte noch den alten Code im Speicher. Windows ließ beide Prozesse am selben Port lauschen und verteilte die Anfragen. Der Seitenaufbau traf die neue Instanz (Namen korrekt), der Slider-Callback die alte. Diese fand nach `reset-schema --all` die Spalte `assets.name` nicht mehr.
- Kein Fehler im Code: Quellcode, Commit und `.pyc` enthalten nur die neue Abfrage. Adapter und echter Dash-Callback laufen mit synthetischen Daten auch mit verschobenem Slider fehlerfrei. Nach dem Beenden der alten Instanz funktionierte der Slider.
- **Regel für die Abnahmen:** Vor jedem Start von `app.py` die vorherige Instanz beenden (Terminal schließen; Strg+C reicht wegen des Server-Threads eventuell nicht), besonders nach einem Neuaufbau des Schemas. Prüfen mit `netstat -ano | findstr :8050`; nur ein Prozess darf lauschen.
- **Vorgemerkt für AP 12** (Dashboard-Grundgerüst, `app.py`): beim Start prüfen, ob Port 8050 schon belegt ist, und dann mit Hinweis abbrechen. Das ist eine technische Ergänzung und wird bei der Vorbereitung von AP 12 bestätigt.

**Nächster Schritt:** AP 04 (siehe unten).

### AP 04 – Rohpreise in Originalwährung · ✅ abgenommen 2026-12-13 (Commit `629dd5c`)

**Entscheidungen bei der Vorbereitung (Nutzer, 2026-12-13):**
1. Optimierungskandidat „alle Ticker in einem `yf.download`“ wird **nicht** umgesetzt. Begründung [V] (`yfinance/multi.py`, 0.2.61): Auch der Sammelabruf schickt eine Anfrage je Ticker (`_download_one` in Threads), spart also keine Anfragen. Fehler je Ticker fängt yfinance selbst ab und legt sie nur in der internen Struktur `shared._ERRORS` ab. Die gemeinsame Datumsachse erzeugt leere Zeilen, die von gelieferten leeren Zeilen nicht mehr zu unterscheiden sind (Q18b). Das widerspricht der Fehlererkennung je Asset (Q17e), die dauerhaft gilt. Vorgemerkt, nur falls die Laufzeit mit dem Universum spürbar wächst: Einzelabrufe parallel in der Pipeline, mit Fehlerbehandlung je Asset (eigener Kandidat nach Regel 8).
2. Einmaliger Neuaufbau mit `reset-schema --raw` vor dem ersten Lauf, damit keine EUR-Zeilen in `raw_prices` übrig bleiben. `assets`, `stock_infos` und `pipeline_runs` bleiben erhalten (Q20n).
3. `db/repositories/prices.py` bekommt vorerst nur das Schreiben. Das Lesen der Rohpreise (`process_prices.read_prices`) zieht mit AP 07 dorthin um.

**Geänderte und neue Dateien:**
- `core/finance_adapter.py`: `get_trade_data(start)` liefert die Yahoo-Daten in Originalwährung, ohne `.info` und ohne `_quote_converter`. Das Enddatum ist unverändert: bis einschließlich des letzten Werktags vor heute. `_download_data` ruft einen einzelnen Ticker mit `multi_level_index=False` ab (statt `droplevel`); eine leere Antwort ergibt ein leeres DataFrame. `_quote_converter`, `get_last_quote`, `_fundamental_converter` und `exchange_rates.json` bleiben für den Altcode unverändert (Ablösung in AP 06, 07 und 16).
- neu `db/repositories/prices.py`: `PriceRepository.upsert_raw(df)` mit Schlüssel (`asset_id`, `date`).
- `pipeline/ingest_raw_prices.py`: schreibt über `PriceRepository`. Einzelabruf und Fehlerbehandlung je Asset sind unverändert.
- Tests: neu `tests/unit/test_raw_prices.py`, ergänzt `tests/integration/test_data_pipeline.py`.

**Ersetzte Altteile:** `GetAndProcessData.get_merged_quotes`/`get_daily_stock_data` (funktional durch `ingest_raw_prices` und `raw_prices` abgelöst; Löschung in AP 16). `misc/utils.rename_yfcolumns` ist durch `YF_COLUMNS` in `pipeline/ingest_raw_prices.py` ersetzt und bleibt nur für den Altcode bis AP 16. Das zweite `.info` je Asset (Währung in `get_trade_data`) entfällt; damit gibt es nur noch das eine `.info` aus AP 03 (Q11, Befund 9.4). `misc/utils.get_business_day`/`get_last_business_day` bleiben unverändert, weil `core/models.py` und der Altcode sie noch nutzen.

**Übergang bis AP 07:** `process_prices` rechnet unverändert auf `adj_close`, jetzt aber in Originalwährung. NFLX, MSFT und IWDA.L notieren in USD, deshalb zeigt das Dashboard Renditen ohne Wechselkurseffekt (Regel 6).

**Tests (2026-12-13):** `pytest` → 149 bestanden (9 neu), auch mit `slow`.
- U (gefälschtes `yf.download`; `yf.Ticker` lässt den Test fehlschlagen, Test-Ticker):
  - Eine USD-Antwort bleibt unverändert.
  - Genau ein Abruf mit `auto_adjust=False`, `multi_level_index=False` und dem bisherigen Enddatum.
  - Eine leere Antwort und `None` ergeben ein leeres DataFrame.
  - Fehlende Daten und Abruffehler werden je Ticker protokolliert, einschließlich Fehlertext.
  - Die Spalten werden ohne Wertänderung zugeordnet (`volume = 0` bleibt).
  - `upsert_raw` übernimmt ein geändertes `adj_close` und lässt andere Assets unberührt.
- I: Ein Asset mit `currency = USD` landet nach einem Datenlauf mit allen sechs Wertspalten genau wie geliefert in `raw_prices`. Weiter gültig aus AP 02: Rückwirkende Anpassungen werden übernommen; ein Asset ohne Daten bricht den Lauf nicht ab.

**Abnahme-Checkliste (Nutzer, Q20l):**
1. `.venv/Scripts/python.exe -m pytest` → 149 bestanden.
2. Laufende Instanz von `app.py` beenden (`netstat -ano | findstr :8050` → kein Prozess).
3. `.venv/Scripts/python.exe run_maintenance.py reset-schema --raw`, Bestätigung `raw` (Entscheidung 2).
4. `.venv/Scripts/python.exe run_pipeline.py` → Lauf `success`, je Ticker „Upserted … raw prices“.
5. Prüfabfrage (schreibgeschützt), letzter Kurs je Asset:
   ```sql
   SELECT a.ticker, a.currency, r.date, r.close, r.adj_close
   FROM raw_prices r JOIN assets a USING (asset_id)
   WHERE r.date = (SELECT MAX(date) FROM raw_prices WHERE asset_id = r.asset_id);
   ```
   → `close` entspricht dem Schlusskurs auf Yahoo in **USD** (MSFT, NFLX, IWDA.L), nicht dem niedrigeren EUR-Wert.
6. Nach dem Neuaufbau ist die Historie erhalten: `SELECT COUNT(*) FROM stock_infos;` > 0 und `SELECT COUNT(*) FROM pipeline_runs;` enthält die früheren Läufe. Dazu `SELECT ticker, asset_id FROM assets;` → dieselben IDs wie vor dem Neuaufbau.
7. `SELECT a.ticker, COUNT(*), MIN(r.date), MAX(r.date) FROM raw_prices r JOIN assets a USING (asset_id) GROUP BY a.ticker;` → je Ticker ab `base_start` (erster Handelstag) bis zum letzten Werktag vor heute.
8. `.venv/Scripts/python.exe app.py` → Dashboard startet. Die Market-Sektion zeigt Renditen in Originalwährung (Übergang bis AP 07).

**Abnahme (2026-12-13):** Checkliste vom Nutzer vollständig ausgeführt (`pytest` 149 bestanden, Punkte 2–8 erfolgreich); Commit `629dd5c` durch den Nutzer.

**Nächster Schritt:** AP 05 (siehe unten).

### AP 05 – Fundamentaldaten roh · ✅ abgenommen 2026-12-19 (Commit `7dbec67`)

**Testabruf FMP (Nutzer, 2026-12-13, 6 Anfragen):**
- MSFT liefert für alle drei Endpunkte Status 200 mit 5 Zeilen (Geschäftsjahre 2022-06-30 bis 2026-06-30), `period` = `FY`, `reportedCurrency` = `USD`. Alle Werte der konfigurierten Kennzahlen sind numerisch, und alle 9 Kennzahlen werden gefunden.
- `accountsPayables` steht in der **Cashflow-Rechnung** (Veränderung der Verbindlichkeiten); die Bilanz führt `accountPayables`. Die Vermutung B4, der Name sei falsch, ist damit widerlegt: keine Abweichung, `constant.json` unverändert.
- `netIncome` kommt in GuV und Cashflow vor.
- IWDA.L liefert für alle Endpunkte Status 402 ohne JSON (nicht im Tarif) und wird als „keine Daten“ protokolliert.

**Entscheidungen bei der Vorbereitung (Nutzer, 2026-12-13, jeweils Empfehlung):**
1. F1: Ein fehlender oder nicht numerischer Wert ergibt keine Zeile und einen Logeintrag (wie A-02). Daher `value REAL NOT NULL` (MIGRATION_PLAN Kap. 2 ergänzt).
2. F2: `period` stammt aus der FMP-Antwort. Ein Datensatz mit unbekannter Periode oder ungültigem Datum wird verworfen und protokolliert.
3. F3: Fehlt der API-Key, gibt es einen einzigen Fehlereintrag, der Schritt überspringt alle Assets und der Lauf endet weiter mit `success`.
4. F4: Bei einer doppelten Kennzahl gewinnt die erste Quelle in der Reihenfolge GuV → Bilanz → Cashflow (wie `main`). Die Duplikate werden vor dem Upsert entfernt.
5. **Nachtrag nach der Umsetzung → Q20o:** keine Fundamentaldaten für die Benchmark (`benchmark_flag = true`), weil sie nur für die Portfolioanalyse relevant ist. Präzisiert Q10d/Q17a; FUNCTION_MATRIX F-14.01 und A-05 angepasst. Umgesetzt über `AssetRepository.get_ticker_ids(exclude_benchmark=True)`.

**Geänderte und neue Dateien:**
- `core/finance_adapter.py`:
  - `get_fundamental(fd_kpi)` liefert die unveränderte FMP-Antwort (Liste von Datensätzen), ohne `_fundamental_converter`.
  - `_establish_fmb_connection` übergibt den Key über `params` und nutzt einen Timeout von 30 s.
  - Ein Status ≠ 200, eine Antwort ohne JSON und eine Antwort, die keine Liste ist, ergeben jeweils eine leere Liste und einen Logeintrag.
  - Ein Verbindungsfehler wird als `FmpRequestError` weitergegeben, ohne URL und ohne Originalmeldung.
  - Neu sind `has_fmp_api_key()` und `mask_secret()`, die den Key in Texten durch `***` ersetzt (CLAUDE.md §7).
  - `_fundamental_converter` bleibt ungenutzt bis zur Ablösung in AP 06.
- neu `sql/schema/07_fundamentals_raw.sql`: Kap. 2 mit CHECK auf `period`, `value` NOT NULL, FK auf `assets`.
- neu `db/repositories/fundamentals.py`: `FundamentalsRepository.upsert_raw`.
- neu `pipeline/ingest_fundamentals.py`:
  - Abruf für alle Assets ohne Benchmark (Q20o); nur die konfigurierten Kennzahlen im Langformat.
  - Ein fehlgeschlagener Endpunkt wird protokolliert, ohne Traceback und mit maskiertem Key; die anderen Endpunkte werden weiter genutzt.
  - Ein Asset ohne Daten wird protokolliert und übersprungen. Am Ende steht eine Zusammenfassung „Fundamentals loaded for x of y assets“.
- `db/init_tables.py`: `fundamentals_raw` in `RAW_TABLES` (wird von `--raw` erfasst).
- `run_pipeline.py`: Schritt `INGEST FUNDAMENTALS` nach `INGEST RAW PRICES` (Q18h).
- `config/settings.py`: `constant.json["fundamentals"]` wird geprüft. Drei Endpunkte als Text, `measures` als nicht leere Liste von Texten ohne Doppelte, unbekannte Schlüssel werden abgelehnt.
- Tests:
  - `tests/conftest.py` entfernt für jeden Test `API_KEY_FMP` aus der Umgebung und lässt jeden Aufruf von `requests.get` fehlschlagen. So erreichen Tests FMP nie (6.4).
  - neu `tests/unit/test_fundamentals.py`; ergänzt `tests/integration/test_data_pipeline.py` (gefälschter FMP-Abruf, `fundamentals_raw` im Idempotenz-Vergleich).

**Ersetzte Altteile:** `GetAndProcessData.get_fundamentals` (funktional durch `ingest_fundamentals` ersetzt; Löschung in AP 16; wegen des geänderten Rückgabetyps von `get_fundamental` nicht mehr lauffähig, gewollt nach Kap. 6.3). `drop_duplicate_fundamental_cols` ist durch den PK und F4 ersetzt (Löschung in AP 16).

**Tests (2026-12-13):** `pytest` → 180 bestanden (31 neu), auch mit `slow`.
- U Umformung:
  - Nur konfigurierte Kennzahlen werden übernommen, in Berichtswährung.
  - `period` kommt aus der Antwort.
  - Datensätze mit unbekannter Periode oder ungültigem Datum werden verworfen.
  - Fehlende, nicht numerische, NaN-, Inf- und boolesche Werte ergeben keine Zeile.
  - `netIncome` bekommt den GuV-Wert.
- U Adapter:
  - Die Antwort kommt unverändert zurück; der Key steht in `params`, nicht in der URL; der Timeout ist gesetzt.
  - Status 402, Antwort ohne JSON und Fehlermeldung als Objekt ergeben eine leere Liste, und der Key steht nicht im Log.
  - Ein Verbindungsfehler wird ohne URL und Key weitergegeben.
  - `mask_secret` ersetzt den Key.
- U Schritt: Ein fehlgeschlagener Endpunkt wird protokolliert, die anderen bleiben erhalten. Ohne API-Key gibt es keinen Abruf und einen Fehlereintrag.
- U Konfiguration: sechs Fehlerfälle; die Vorlage ist gültig.
- I `AssetRepository.get_ticker_ids(exclude_benchmark=True)` liefert alle Assets außer der Benchmark.
- I Datenlauf mit gefälschtem FMP:
  - Die Benchmark wird bei FMP nie angefragt (Q20o); ein Asset ohne Daten bricht nicht ab.
  - Ein zweiter Lauf ist idempotent, ein geänderter Wert wird per Upsert übernommen, die Zeilenzahl bleibt gleich.
  - Die Schrittfolge entspricht Q18h.

**Abnahme-Checkliste (Nutzer, Q20l):**
1. `.venv/Scripts/python.exe -m pytest` → 180 bestanden.
2. `.venv/Scripts/python.exe run_pipeline.py` → Lauf `success`. Ein Neuaufbau ist nicht nötig, die Tabelle entsteht über `CREATE … IF NOT EXISTS`. Im Log erwartet:
   - START/SUCCESS INGEST FUNDAMENTALS
   - „Upserted 45 fundamental values for MSFT“ und für NFLX (5 Jahre × 9 Kennzahlen, soweit FMP liefert)
   - **keine** FMP-Zeile für IWDA.L (Benchmark wird nicht angefragt, Q20o)
   - „Fundamentals loaded for 2 of 2 assets“
3. Prüfabfrage (schreibgeschützt):
   ```sql
   SELECT a.ticker, f.period, f.reported_currency, COUNT(*) AS n,
          COUNT(DISTINCT f.measure) AS kennzahlen, MIN(f.report_date), MAX(f.report_date)
   FROM fundamentals_raw f JOIN assets a USING (asset_id) GROUP BY a.ticker, f.period, f.reported_currency;
   ```
   → MSFT und NFLX: `FY`, `USD`, 9 Kennzahlen, etwa 5 Berichtsjahre; keine Zeile für IWDA.L.
4. Stichprobe `netIncome`: `SELECT report_date, value FROM fundamentals_raw f JOIN assets a USING (asset_id) WHERE a.ticker = 'MSFT' AND measure IN ('netIncome', 'revenue') ORDER BY report_date, measure;` → Die Werte entsprechen dem Jahresabschluss in USD (nicht umgerechnet).
5. Die Konsolenausgabe des Laufs enthält den API-Key nicht (das Logging schreibt nur in die Konsole). Zum Prüfen in der Ausgabe nach den ersten Zeichen des Keys suchen, ohne den Key selbst weiterzugeben. Die FMP-Zeilen zeigen nur Endpunkt, Ticker und Status.
6. Zweiter Lauf `run_pipeline.py` → die Abfrage aus Punkt 3 liefert dieselbe Zeilenzahl (Upsert, keine Kopien).
7. `.venv/Scripts/python.exe app.py` startet wie nach AP 04 (vorherige Instanz beenden). Fundamentaldaten zeigt das Dashboard erst ab AP 15.

**Hinweis Tarif:** Je Lauf fallen 3 FMP-Anfragen je Asset ohne Benchmark an, also heute 6. Im kostenlosen Tarif sind wenige hundert Anfragen pro Tag möglich [A]. Bei einem deutlich wachsenden Universum ist das zu beachten.

**Abnahme (2026-12-19):** Vom Nutzer abgenommen; Commit `7dbec67` durch den Nutzer (2026-12-13). `pytest` vor der Abnahme erneut ausgeführt: 180 bestanden (2026-12-19).

**Nächster Schritt:** AP 06 (siehe unten).

### AP 06 – FX-Kurse und Fundamentaldaten in EUR · ✅ abgenommen 2026-12-19 (Commit `ae8a17f`)

**Testabruf Yahoo (Nutzer, 2026-12-19, 6 Anfragen ab 2019-12-20):**

| Ticker | Zeilen | letzter Kurs |
|---|---|---|
| `EUR=X` | 1822 | 0,9373 |
| `USDEUR=X` | 1822 | 0,9373 |
| `GBPEUR=X` | 1822 | 1,1968 |
| `CHFEUR=X` | 1821 | 1,075 |
| `JPYEUR=X` | 1821 | 0,0058 |
| `XXXEUR=X` | 0 | – (HTTP 404, von yfinance abgefangen) |

- Die Regel-Ticker sind verfügbar. Damit ist das Risiko aus dem Steckbrief (Q18h [A]) ausgeräumt.
- Alle Kurse geben EUR je Einheit Fremdwährung an (passend zu `rate_to_base`). `EUR=X` und `USDEUR=X` sind identisch, die Ausnahme `USD → EUR=X` bleibt.
- Eine unbekannte Währung liefert eine leere Antwort ohne Ausnahme und wird als „kein Kurs“ behandelt.

**Entscheidungen bei der Vorbereitung (Nutzer, 2026-12-19, jeweils Empfehlung):**
1. G1: `exchange_rates.json` wird zentral in `config/settings.py` geladen und geprüft (`settings.fx`: `base_currency`, `currency_ticker`). Eine fehlerhafte oder fehlende Datei bricht vor dem ersten Schreibzugriff ab (Q20g). Inhalt und Aufbau der Datei bleiben unverändert.
2. G2: In drei Fällen gilt: protokollieren, EUR-Wert NaN (NULL), nie Faktor 1 (wie A-10).
   - Ein Rohdatensatz hat keine `reported_currency`. Es gibt keinen Rückgriff auf `assets.currency`.
   - Vor dem Berichtsdatum gibt es keinen Kurs.
   - Ein Asset hat keine `currency`. Dann wird kein Kurs abgefragt.
3. G3: Neues Modul `core/fx.py` (Ticker-Regel, Kurs zum Stichtag) ohne DB, wiederverwendet in AP 07. MIGRATION_PLAN Kap. 1.2 ist ergänzt.

**Geänderte und neue Dateien:**
- neu `sql/schema/08_fx_rates.sql`: PK (`currency`, `date`), `rate_to_base REAL NOT NULL`. Rohtabelle in `RAW_TABLES`, wird von `--raw` erfasst.
- neu `sql/schema/09_fundamentals.sql`: PK wie `fundamentals_raw`, CHECK auf `period`, `value REAL` darf NULL sein (G2), FK auf `assets`. Abgeleitete Tabelle in `DERIVED_TABLES`, wird von `--derived` erfasst.
- neu `core/fx.py`: `fx_ticker(currency, base, exceptions)` und `rates_as_of(dates, rates)` (letzter Kurs am oder vor dem Stichtag, sonst NaN).
- neu `db/repositories/fx_rates.py`: `FxRateRepository` mit diesen Methoden:
  - `required_currencies` liefert das früheste Datum je Währung aus `raw_prices` ⋈ `assets` und `fundamentals_raw`.
  - `assets_without_currency`
  - `upsert`
  - `read_rates`
- `db/repositories/fundamentals.py`: zusätzlich `read_raw` (eine Abfrage für alle Assets) und `replace_eur` (Ersetzen je Asset).
- neu `pipeline/ingest_fx_rates.py`: ermittelt die Währungen ohne Basiswährung. Start je Währung = frühestes Datum − 7 Tage, Ende = heute. Voller Abruf mit Upsert. Abruffehler und leere Antworten werden je Währung protokolliert, der Lauf geht weiter. Nicht positive oder fehlende Kurse werden nicht gespeichert. Am Ende steht „FX rates loaded for x of y currencies“.
- neu `pipeline/process_fundamentals.py`: `to_base_currency` rechnet alle Kennzahlen mit dem Kurs zum Berichtsdatum um (ffill). EUR-Werte bleiben unverändert, sonst greift G2. Das Ergebnis wird je Asset ersetzt.
- `core/finance_adapter.py`: neu `get_fx_history(start)` (Schlusskurs bis heute, `end=None`, leer bei fehlenden Daten). `_fundamental_converter` wird nicht mehr genutzt (Löschung in AP 16). `fx_config` im Adapter bleibt für `_quote_converter`/`get_last_quote` (Altcode, Ablösung in AP 07/16).
- `config/settings.py`: `FX_FILE`, `FxSettings`, `validate_fx_config` (Pflichtschlüssel, keine unbekannten Schlüssel, nicht leere Basiswährung und Ticker, keine Ausnahme für die Basiswährung). `build_settings(params, constants, fx_config=None)` nimmt ohne Angabe die versionierte Datei, `load_settings` liest alle drei Dateien.
- `run_pipeline.py`: Schritte `INGEST FX RATES` nach `INGEST FUNDAMENTALS` und `PROCESS FUNDAMENTALS` nach `PROCESS PRICES`. Der MA-Schritt kommt in AP 09 dazwischen (Q18h).
- Tests:
  - neu `tests/unit/test_fx.py` und `tests/integration/test_fx_rates.py`
  - ergänzt `tests/integration/test_data_pipeline.py`: gefälschter FX-Abruf; `fx_rates` und `fundamentals` im Idempotenz-Vergleich, der jetzt über alle Spalten sortiert; Schrittfolge nach Q18h
  - ergänzt `tests/unit/test_settings.py`: Fixture kopiert `exchange_rates.json`, zwei Ladetests
  - angepasst `tests/integration/test_schema.py`: `--derived` löscht jetzt auch `fundamentals`
- Doku: MIGRATION_PLAN Kap. 1.2 (G1, G3), dieser Status.

**Ersetzte Altteile:** `FinanceAdapter._fundamental_converter` ist funktional durch `process_fundamentals` und `fx_rates` ersetzt (Löschung in AP 16). `config/exchange_rates.json` enthält bereits nur die Ausnahmen zur Regel und bleibt inhaltlich unverändert; sie wird jetzt über `settings.fx` gelesen.

**Hinweis für AP 07:** `rates_as_of` nimmt den letzten FX-Kurs am oder vor dem Stichtag. `main:_quote_converter` verbindet die FX-Kurse dagegen mit dem Kursindex und schreibt dann fort (`join` + `ffill`). Ein FX-Kurs an einem Tag ohne Aktienkurs wird dort ignoriert, und es gilt der Wert vom letzten Handelstag davor. Ob beide Varianten bei der Kursumrechnung gleiche Ergebnisse liefern, wird in AP 07 per Test geprüft. Ein Unterschied ist nur möglich, wenn der Kurs der Währung an einem Tag ohne Aktienkurs wechselt.

**Tests (2026-12-19):** `pytest` → 210 bestanden (30 neu), auch mit `slow`.
- U Ticker und Zeitraum: Regel `CHFEUR=X`/`JPYEUR=X`, Ausnahmen `USD`/`GBp`; Start = frühestes Datum − 7 Tage; Plan ohne Basiswährung; fehlende und nicht positive Kurse werden nicht gespeichert.
- U Kurs zum Stichtag: am Tag selbst, Samstag und Montag nehmen den Freitagskurs; vor dem ersten Kurs und ohne Kurse NaN.
- U Umrechnung (A-03, A-10):
  - Alle Kennzahlen werden umgerechnet, auch Gleitkommawerte und negative Werte.
  - Ein Berichtsdatum am Sonntag nimmt den Freitagskurs.
  - EUR bleibt unverändert.
  - Eine Währung ohne Kurse, ein Datum vor dem ersten Kurs und eine fehlende Berichtswährung ergeben NaN, nie den Rohwert.
- U Adapter: Schlusskurs, `end=None`, leere Antwort und `None` ergeben eine leere Reihe.
- U Konfiguration: Die versionierte Datei ist gültig; 8 Fehlerfälle; fehlende Datei; Laden aus `config_dir`.
- I (Test-DB): Währungen und frühestes Datum aus Kursen und Fundamentaldaten. Die Basiswährung wird nie angefragt. Eine Währung ohne Kurs wird protokolliert, ebenso ein Asset ohne Währung. Ein zweiter Lauf erzeugt keine Kopien und übernimmt einen geänderten Kurs. Ein Abruffehler bricht nicht ab. `fundamentals` in EUR: CHF, USD mit Kurs vom Freitag, EUR unverändert, JPY NULL; veraltete Zeilen werden beim Ersetzen entfernt; das Ergebnis ist idempotent.
- I Datenlauf: Nur USD wird geladen, ab 2024-06-24. EUR-Werte = Rohwert × Kurs. Zwei Läufe ergeben identische Tabellen. Die Schrittfolge entspricht Q18h.

**Abnahme-Checkliste (Nutzer, Q20l):**
1. `.venv/Scripts/python.exe -m pytest` → 210 bestanden.
2. Laufende Instanz von `app.py` beenden (`netstat -ano | findstr :8050` → kein Prozess).
3. `.venv/Scripts/python.exe run_pipeline.py` → Lauf `success`. Ein Neuaufbau ist nicht nötig, beide Tabellen entstehen über `CREATE … IF NOT EXISTS`. Im Log erwartet:
   - START/SUCCESS für INGEST FX RATES und PROCESS FUNDAMENTALS
   - „Upserted … FX rates for USD (EUR=X) from …“ und „FX rates loaded for 1 of 1 currencies“ (heute nur USD, alle drei Assets notieren und berichten in USD)
   - „Replaced … fundamental values in EUR for asset_id … (0 without FX rate)“ für MSFT und NFLX (je so viele Werte wie in `fundamentals_raw`, bei MSFT 45)
4. Prüfabfrage (schreibgeschützt):
   ```sql
   SELECT currency, MIN(date), MAX(date), COUNT(*), ROUND(MIN(rate_to_base), 4), ROUND(MAX(rate_to_base), 4)
   FROM fx_rates GROUP BY currency;
   ```
   → nur `USD`, Beginn 7 Tage vor dem frühesten Datum aus Kursen und Fundamentaldaten (der erste Handelstag danach), Ende = letzter Handelstag, Kurse etwa 0,8–1,0.
5. Stichprobe Umrechnung:
   ```sql
   SELECT a.ticker, r.report_date, r.measure, r.value AS usd, f.value AS eur, ROUND(f.value / r.value, 4) AS kurs
   FROM fundamentals_raw r JOIN fundamentals f USING (asset_id, report_date, period, measure)
   JOIN assets a USING (asset_id) WHERE r.measure = 'revenue' ORDER BY a.ticker, r.report_date;
   ```
   → `kurs` entspricht dem USD-Kurs am Berichtsdatum (bzw. vom letzten Handelstag davor), z. B. per `SELECT * FROM fx_rates WHERE currency = 'USD' AND date <= '<report_date>' ORDER BY date DESC LIMIT 1;`.
6. `SELECT COUNT(*) FROM fundamentals_raw;` = `SELECT COUNT(*) FROM fundamentals;` und `SELECT COUNT(*) FROM fundamentals WHERE value IS NULL;` → 0.
7. Zweiter Lauf `run_pipeline.py` → Zeilenzahlen von `fx_rates` (bis auf einen eventuell neuen Handelstag) und `fundamentals` unverändert.
8. `.venv/Scripts/python.exe app.py` startet wie nach AP 05 (Fundamentaldaten zeigt das Dashboard erst ab AP 15).

**Abnahme (2026-12-19):** Checkliste vom Nutzer erfolgreich ausgeführt; Commit `ae8a17f` durch den Nutzer.

**Nächster Schritt:** AP 07 (siehe unten).

### AP 07 – Vorverarbeitung, Indikatoren, Renditen · ✅ abgenommen 2026-12-19

**Entscheidungen bei der Vorbereitung (Nutzer, 2026-12-19, jeweils Empfehlung):**
1. H1: `core/metrics.py` wird schon in AP 07 angelegt, nur mit `log_returns`; AP 08 baut es aus. Die rollierende Vola nutzt diese Funktion. MIGRATION_PLAN Kap. 1.2 ist angepasst.
2. H2: Ein Asset ohne Wechselkurs (keine `currency`, Währung ohne Kurse oder kein Kurs vor dem Tag) ergibt NaN-Kurse. Diese Zeilen werden verworfen (Q18b). Bleibt keine Zeile übrig, wird das Asset mit Warnung übersprungen. Es entstehen keine Features in Originalwährung (A-10). Die zuletzt berechneten Features des Assets bleiben dann stehen.
3. H3: Der Optimierungskandidat aus dem Steckbrief wird nicht umgesetzt. Die Wechselkurse werden einmal je Lauf gelesen, die Rohpreise weiter je Asset.

**Geänderte und neue Dateien:**
- `sql/schema/03_price_features.sql`: − `price`; + `open`, `high`, `low`, `close`, `adj_close` (EUR), `volume`, `sma_opt_short`, `sma_opt_long` (bleiben bis AP 09 leer).
- `sql/schema/04_return_features.sql`: `return` → `daily_returns` (Q12).
- neu `core/indicators.py`: `sma`, `ema` (mit `span`, Q18c), `rsi`, `macd`, `atr`, `obv`, `rolling_vola`, `price_indicators`, `return_indicators`. Die Formeln sind aus `process_prices` (013) bzw. `main:ForecastModeling.feature_engineering` übernommen und kommen ohne DB aus.
- neu `core/metrics.py`: `log_returns` (H1). Die Formel ist wie in `main:calculate_returns`, die erste Zeile bleibt aber als NaN erhalten (wie bisher in 013).
- `db/repositories/prices.py`: zusätzlich `read_raw(asset_id)` (Entscheidung 3 aus AP 04).
- `db/repositories/assets.py`: zusätzlich `get_currencies()`.
- `pipeline/process_prices.py` neu aufgebaut. Ablauf je Asset:
  - `fx_factor`: Kurs zum Tag über `core/fx.rates_as_of`, in Basiswährung 1, ohne Kurs NaN
  - `to_base_currency`: Kursspalten × Faktor, `volume` unverändert
  - `drop_missing_quotes` nach `quote_id`, Anzahl im Log
  - Indikatoren und Renditen
  - Ersetzen je Asset

  `clean_data` und die Spalte `price` entfallen.
- `core/dashboard_adapter.py`: Übergang bis AP 13, liest `daily_returns` statt `return`. Mit synthetischen Daten auf einer temporären DB geprüft.
- Tests:
  - neu `tests/unit/test_process_prices.py` und `tests/regression/test_process_prices_reference.py`
  - ergänzt `tests/integration/test_data_pipeline.py` (USD-Asset in EUR, Asset ohne FX) und `tests/integration/test_schema.py` (Zielspalten)
  - angepasst `tests/unit/test_write_helpers.py`: Der Test für ein SQL-Schlüsselwort als Spaltenname läuft jetzt auf einer eigenen Testtabelle mit Spalte `return`, die Prüfung bleibt erhalten. Dazu `price` → `adj_close`.
  - angepasst `test_schema.py`/`test_data_pipeline.py` (`price` → `adj_close`) und `test_pipeline_settings.py`: Das Test-Asset hat jetzt `currency = 'EUR'`, nötig wegen H2.
- Doku: MIGRATION_PLAN Kap. 1.2 (H1), dieser Status.

**Ersetzte Altteile:** `FinanceAdapter._quote_converter` (funktional ersetzt durch `process_prices` und `fx_rates`; `get_last_quote` nutzt es noch, Löschung in AP 16). Ersetzt sind außerdem `ForecastModeling.feature_engineering` (Indikatoren und Vola), `misc/utils.calculate_returns` (in `process_prices` nicht mehr genutzt; der Altcode bleibt bis AP 16) und `pipeline/process_prices.clean_data` (entfernt).

**Befund Regression:** Die Indikatoren aus `main` (`model_data.pkl`) entstanden auf denselben echten Handelstagen ab `model_start` = `base_start` = 2020-01-01. Die Reihenfolge war merge → dropna → feature_engineering. RSI, MACD, ATR, OBV, Vola, Kurs und die tägliche Rendite stimmen deshalb auf allen Referenztagen bis auf Rundungsfehler überein (≤ 1e-12). Statt der im Steckbrief vorgesehenen Vergleiche (OBV über Tagesdifferenzen, MACD mit Toleranz) prüft der Test darum direkt mit `atol = 1e-9`. Das ist strenger, nicht schwächer.

**Hinweis zum Kurs zum Stichtag (aus AP 06):** `process_prices` nimmt den letzten FX-Kurs am oder vor dem Handelstag (Q3c). `main:_quote_converter` übernimmt dagegen nur FX-Kurse von Tagen mit Aktienkurs und schreibt diese fort. Ein Unterschied ist nur möglich, wenn ein FX-Kurs an einem Börsenfeiertag des Assets vorliegt und am folgenden Handelstag fehlt. Eine Referenz für Fremdwährungen gibt es nicht (H-01), daher nur dokumentiert.

**Tests (2026-12-19):** `pytest` → 235 bestanden (25 neu), auch mit `slow` und `regression`.
- U EUR-Umrechnung:
  - Alle fünf Kursspalten werden mit dem Kurs des Tages umgerechnet, ein fehlender Montag nimmt den Freitagskurs. `volume` bleibt unverändert.
  - Assets in EUR bleiben unverändert.
  - Ohne Kurs oder ohne Währung entfallen alle Zeilen, nie Faktor 1 (H2). Tage vor dem ersten Kurs entfallen.
- U Fehlende Kurse:
  - Zeilen ohne Kurs nach `quote_id` werden verworfen und gezählt, ohne Auffüllen.
  - Die Rendite über eine Lücke geht bis zum letzten vorhandenen Kurs.
  - NaN in `high`/`low`/`volume` lassen die Zeile bestehen.
- U Kursspalte nach `quote_id` (`adj_close`/`close`) für Indikatoren und Renditen; die Spalten entsprechen dem Zielschema.
- U EMA mit `span` gegen eine Referenz mit α = 2/(n+1) (mit `com` wäre das Ergebnis falsch); `log_returns` behält die erste Zeile als NaN; Vola; OBV-Vorzeichen.
- R (Test-Ticker, Eingabe `features/daily_trading_data.pkl`): Indikatoren gegen `model_data.pkl` nach der Vorlaufphase; tägliche Renditen gegen `data/raw/stock_returns.csv` an Tagen ohne Lücke (A-06). Auf echten Handelstagen gibt es nach der ersten Zeile keine NaN-Rendite.
- I Datenlauf:
  - USD-Assets erscheinen in `price_features` mit Rohwert × Kurs, `volume` unverändert, `sma_opt_*` leer. Die Log-Renditen bei konstantem Kurs entsprechen denen in USD.
  - Ein Asset mit Währung ohne Kurse wird übersprungen, der Lauf endet mit `success`.
  - Zielspalten beider Tabellen; zwei Läufe ergeben identische Tabellen.

**Abnahme-Checkliste (Nutzer, Q20l):**
1. `.venv/Scripts/python.exe -m pytest` → 235 bestanden.
2. Laufende Instanz von `app.py` beenden (`netstat -ano | findstr :8050` → kein Prozess).
3. `.venv/Scripts/python.exe run_maintenance.py reset-schema --derived`, Bestätigung `derived`. Das ist einmalig nötig wegen der geänderten Spalten (Kap. 6.2). Gelöscht werden `price_features`, `return_features` und `fundamentals`. Roh-, FX-, Stamm- und Historientabellen bleiben.
4. `.venv/Scripts/python.exe run_pipeline.py` → Lauf `success`. Im Log erwartet:
   - je Asset „Replaced … feature rows for asset_id …“
   - keine Warnung „No FX rates for …“ oder „No prices in EUR …“
   - zulässig: „asset_id …: n rows without adj_close in EUR dropped“ mit kleinem n (Yahoo-Lücken, Q18b; *korrigiert bei der Abnahme*)
   - „Replaced … fundamental values in EUR …“, d. h. `fundamentals` ist im selben Lauf wieder aufgebaut
5. Prüfabfrage (schreibgeschützt), Umrechnung am letzten Tag je Asset:
   ```sql
   SELECT a.ticker, a.currency, p.date, r.adj_close AS original, p.adj_close AS eur,
          ROUND(p.adj_close / r.adj_close, 6) AS faktor,
          (SELECT ROUND(f.rate_to_base, 6) FROM fx_rates f WHERE f.currency = a.currency AND f.date <= p.date
           ORDER BY f.date DESC LIMIT 1) AS fx, r.volume = p.volume AS volume_gleich
   FROM price_features p JOIN raw_prices r USING (asset_id, date) JOIN assets a USING (asset_id)
   WHERE p.date = (SELECT MAX(date) FROM price_features WHERE asset_id = p.asset_id);
   ```
   → `faktor` = `fx` (für USD etwa 0,85–0,95), `volume_gleich` = 1.
6. `SELECT asset_id, COUNT(*) FROM price_features GROUP BY asset_id;` = dieselbe Abfrage auf `return_features`; auf `raw_prices` je Asset um die Zahl der in Punkt 4 gemeldeten verworfenen Zeilen höher (*korrigiert bei der Abnahme*; die ursprüngliche Erwartung „keine verworfenen Zeilen“ beruhte auf dem alten DB-Stand mit 0 NULL-Kursen). Dazu `SELECT COUNT(*) FROM return_features WHERE daily_returns IS NULL;` → 3 (je Asset die erste Zeile).
7. `SELECT COUNT(*) FROM fundamentals;` = `SELECT COUNT(*) FROM fundamentals_raw;`.
8. `.venv/Scripts/python.exe app.py` → Die Market-Sektion zeigt die Renditen, jetzt in EUR, also mit Wechselkurseffekt. Der Slider funktioniert.

**Abnahme (Nutzer, 2026-12-19):** Punkte 1–8 geprüft. Befund zu Punkt 4/6: Warnung „asset_id 3: 1 rows without adj_close in EUR dropped“, `raw_prices` für asset_id 3 eine Zeile mehr als `price_features`/`return_features`. Mit einer Anti-Join-Prüfabfrage (`raw_prices` ohne Zeile in `price_features`) bestätigt: Yahoo hat eine Zeile mit `adj_close` = NULL geliefert (Fall A). Das entspricht Q18b: `raw_prices` speichert unverändert, `process_prices` verwirft die Zeile und protokolliert sie. Keine Codeänderung; Checkliste Punkt 4 und 6 korrigiert. AP 07 abgenommen.

**Nächster Schritt:** erledigt – Commit `ba74428` durch den Nutzer; AP 08 siehe unten.

### AP 08 – Kennzahlenmodul · ✅ abgenommen 2026-12-19

**Entscheidungen bei der Vorbereitung (Nutzer, 2026-12-19, jeweils Empfehlung):**
1. I1: Ohne gültige Beobachtung ist jede Kennzahl NaN. Bei Vola 0 oder NaN ist die Sharpe Ratio NaN. Abweichung im Randfall: `main` lieferte für eine leere Reihe die Gesamtrendite 0. Sonst werden NaN je Spalte übergangen, mit demselben Ergebnis wie das bisherige `dropna()`.
2. I2: Sharpe = (ann. Rendite − `risk_free_rate`) / ann. Vola. `risk_free_rate` ist ein Jahreszins und wird vom Aufrufer übergeben (`settings.portfolio.risk_free_rate`). Beim Standardwert 0,0 ist das Ergebnis gleich wie in `main`.
3. I3: `forecast_errors` liefert RMSE, MAE, MAPE und `n_obs` (für `eval_n_obs`, Q7c). MAPE ist ein Anteil, der Nenner wie in sklearn `max(|Ist|, eps)`. Paare mit NaN fallen weg. Bei einem DataFrame gibt es eine Zeile je Prognosespalte. sklearn dient nur im Test als Referenz. Rundungen gibt es nur in der Anzeige (`round(rmse, 3)` in `core/models.py` entfällt in AP 11).
4. I4: Die Aufrufer werden in AP 08 nicht umgestellt: `dashboard_adapter` folgt in AP 13, `portfolio_generator` in AP 14, `models.py` in AP 11. **Folge:** Das Dashboard zeigt die Vola bis AP 13 noch mit der falschen Formel aus `main`.

**Hinweis für AP 14 (noch nicht entschieden):** Q2 verlangt eine Vola-Funktion für Tabellen, Sharpe und Optimierer, F-10.03 nennt „Vola über Kovarianz“. Beides lässt sich vereinbaren: Der Optimierer ruft `annualized_vola(R · w)` auf. Ohne NaN ist das mathematisch gleich √(wᵀΣw · 252), und der Faktor T/n entfällt (A-19).

**Geänderte und neue Dateien:**
- `core/metrics.py`:
  - neue Konstante `TRADING_DAYS = 252`
  - neue Funktionen `total_return`, `annualized_return`, `annualized_vola`, `sharpe_ratio`, `cumulate_returns(start=1000.0)`, `correlation` (paarweise, kein ffill) und `forecast_errors`
  - `log_returns` bleibt unverändert
  - Alle Funktionen arbeiten auf einer Series oder spaltenweise auf einem DataFrame.
- Tests:
  - neu `tests/unit/test_metrics.py` und `tests/regression/test_metrics_reference.py`
  - neu `tests/regression/legacy/` mit `__init__.py` und `utils_metrics.py`: eingefrorene Kopien aus `main` @ `d9fe228`, `misc/utils.py:55-73, 168-201` (Kap. 6.3)
- Doku: dieser Status.

**Optimierungen (Regel 8):**
- Ein Aufruf für alle Assets statt einer Schleife je Asset.
- Die Kumulierung ist ein einziges `start · exp(cumsum)` statt einer Schleife je Spalte mit verschluckten Fehlern.
- Nachweis: Die DataFrame-Aufrufe ergeben dieselben Werte wie die Einzelberechnung je Spalte mit `dropna()` (U) und wie die Altfunktionen (R), jeweils mit `atol = 1e-12`.

**Ersetzte Altteile:** `misc/utils.calc_total_return`, `calc_annualized_mean_return`, `calc_annualized_vola` und `cumulate_returns` sind funktional ersetzt. Bis AP 13/14 nutzen `core/dashboard_adapter.py` und `core/portfolio_generator.py` sie noch (I4). Gelöscht werden sie in AP 16.

**Tests (2026-12-19):** `pytest` → 269 bestanden (34 neu), inkl. `regression`.
- U Handbeispiele:
  - Gesamt- und ann. Rendite
  - Vola = std · √252 mit Gegenbeispiel zur Altformel (A-01)
  - Sharpe mit rf 0 und rf 0,02; NaN bei Vola 0 oder bei nur einer Beobachtung
  - Kumulierung mit Start 1000 und 1; eine Lücke bleibt NaN, die Summe läuft weiter
- U I1: Eine leere Reihe oder eine Reihe nur aus NaN ergibt NaN, auch als Spalte eines DataFrames.
- U Nachweis Regel 8: DataFrame-Aufruf gleich der Einzelberechnung je Spalte.
- U Korrelation:
  - paarweise gleich `corrcoef` nach `dropna` des Paares, Diagonale 1
  - kein ffill
- U Fehlermaße:
  - Handbeispiel, gleich sklearn (1e-12)
  - NaN-Paare fallen weg
  - spaltenweise mit Prognosespalten als Index
  - ohne gültiges Paar NaN und `n_obs` = 0
  - Formfehler ergibt `ValueError`
- R (Test-Ticker, `data/raw/stock_returns.csv`):
  - Gesamt- und ann. Rendite je Asset sowie im DataFrame-Aufruf gleich der Altformel
  - Kumulierung gleich `cumulate_returns` aus `main`
  - Korrelation gleich `returns.corr()` aus `main`
  - Vola gleich der korrigierten Formel und messbar verschieden von der Altformel

**Abnahme-Checkliste (Nutzer, Q20l):**
1. `.venv/Scripts/python.exe -m pytest` → 269 bestanden.
2. Keine Kennzahlenformel im neuen Code außerhalb von `core/metrics.py`:
   `git grep -nE "sqrt\(|\* ?252|\.corr\(|percentage_error|mean_squared" -- pipeline core/indicators.py core/fx.py db` → kein Treffer.
3. Kein Neuaufbau der DB und kein Pipeline-Lauf nötig: Schema und gespeicherte Daten ändern sich nicht. Optional läuft `.venv/Scripts/python.exe run_pipeline.py` wie nach AP 07 mit `success`.

**Abnahme (Nutzer, 2026-12-19):** abgenommen, Commit `8962965`.

### AP 09 – MA-Strategie · ✅ abgenommen 2026-12-19

**Entscheidungen bei der Vorbereitung (Nutzer, 2026-12-19, jeweils Empfehlung):**
1. J1: `market_return` und `strategy_return` werden als Rendite exp(Σr) − 1 gespeichert (über `metrics.total_return`), `main` speicherte Bruttofaktoren. Die Outperformance als Differenz ist zahlenmäßig gleich wie in `main`, das Ranking ebenso.
2. J2: Bei Gleichstand gewinnt die erste Kombination in Grid-Reihenfolge, also das kleinste SMA1, dann das kleinste SMA2. `main` wählte über eine instabile Sortierung.
3. J3: Ein Asset ohne Ergebnis im aktuellen Lauf (zu kurze Historie, Fehler, Benchmark, nicht mehr optimiert) verliert seine Zeile in `ma_strategy`, und seine `sma_opt_*` werden NULL (`clear_except` am Ende des Schritts).
4. J4: `ma_strategy` gehört zur Kategorie A (`DERIVED_TABLES`), nicht H. MIGRATION_PLAN Kap. 2 ist korrigiert.
5. J5: `sma_opt_*` sind gleitende Mittel des Kurses nach `quote_id` über die gesamte Historie (wie `sma_short`/`sma_long`, Q20i), unabhängig von der Stichprobe.
6. J6: Mit `use_ma_training` gelten Mindesthistorie, gemeinsames Fenster und Optimierung nur für die ersten `int(n · ratio)` Kurse. `train_ratio` wird nur bei `use_train` gespeichert, sonst NULL. Der Test-Backtest wird nicht gespeichert, das Dashboard berechnet ihn nach Q20i bei Bedarf.

**Geänderte und neue Dateien:**
- neu `core/strategy.py`:
  - `backtest` (F-05.04, wie `main`, ab der eigenen SMA2)
  - `optimize` (F-05.05): gemeinsames Fenster ab der längsten SMA2 (Q18g), Mindesthistorie `max(SMA2) + 2` (Q18d), Gleichstand nach J2; Ergebnis als `MaOptimum`
  - `optimization_sample` (Q4b), `min_history`
- neu `pipeline/optimize_ma_strategy.py` (F-05.06): je Asset ohne Benchmark lesen, optimieren und speichern; Fehler je Asset protokolliert (Q17e); am Ende `clear_except` (J3).
- neu `sql/schema/10_ma_strategy.sql`: DDL nach Plan Kap. 2, PK `asset_id`.
- neu `db/repositories/ma_strategy.py`:
  - `save`: Upsert in `ma_strategy` und UPDATE von `sma_opt_*` in **einer Transaktion**
  - `clear_except`, `read_all`
- `db/repositories/prices.py`: + `read_quotes(asset_id, quote_id)` aus `price_features` (nur `adj_close`/`close` erlaubt).
- `db/init_tables.py`: `ma_strategy` in `DERIVED_TABLES` (J4).
- `run_pipeline.py`: Schritt „OPTIMIZE MA STRATEGY“ nach PROCESS PRICES.
- Tests:
  - neu `tests/unit/test_strategy.py`, `tests/regression/test_strategy_reference.py`
  - neu `tests/regression/legacy/data_analysis.py`: eingefrorene Kopie aus `main` @ `d9fe228`, `DataAnalysis.py:75-161`
  - ergänzt `tests/integration/test_data_pipeline.py` (vier I-Tests, Schrittfolge) und `tests/integration/test_schema.py` (Zielschema `ma_strategy`)
  - angepasst `test_reset_derived_keeps_raw_and_assets`: Liste um `ma_strategy` erweitert (Folge von J4)
- Doku: MIGRATION_PLAN Kap. 2 (J4), dieser Status.

**Optimierung (Regel 8):** Die gleitenden Durchschnitte des Grids werden einmal berechnet, die Positionen aller Kombinationen als Matrix (Tage × SMA1 × SMA2). Die Strategierenditen laufen in einem Aufruf von `metrics.total_return` über alle 121 Spalten. Bisher gab es 121 Einzel-Backtests mit DataFrame-Aufbau. Nachweis: Optimum und Werte sind gleich der Einzelbewertung je Kombination, mit `atol = 1e-12` (U synthetisch, R auf Referenzkursen).

**Ersetzte Altteile:** `DataAnalysis.vectorized_backtesting`, `ma_optimization`, `get_moving_averages`, `concat_dict_to_df`, Skriptteil `__main__`; `misc/utils.ts_train_test_split`. Funktional ersetzt; gelöscht werden sie in AP 16.

**Befund Regression (Test-Ticker, gemeinsames Fenster gegenüber `main`, A-09):**
- 4GLD.DE: 56/240 mit −3,35 % (`main` 60/240 mit −2,93 %)
- GAGG.MI: 56/190 mit +18,93 % (`main` 56/190 mit +21,72 %, gleiches Fenster, kürzerer Zeitraum)
- LYP6.DE: 24/280 mit 0,0 (Gleichstand, J2; `main` 40/230 mit 0,0)

Position und kumulierte Renditen mit den Fenstern aus `main` stimmen mit `moving_averages.csv` überein (1e-9).

**Tests (2026-12-19):** `pytest` → 294 bestanden (25 neu), inkl. `regression`.
- U:
  - Backtest an einem Handbeispiel (Position, Strategierendite = Position(t−1) · Rendite)
  - Mindesthistorie: genau `max + 2` Kurse ergeben ein Ergebnis, einer weniger keines; NaN zählen nicht mit
  - gemeinsames Fenster (`sample_start` = Tag `max(SMA2)`)
  - Nachweis Regel 8
  - J1: Rendite exp(Σr) − 1, Outperformance wie `main`
  - Gleichstand nach J2
  - Stichprobe und Mindesthistorie mit `use_ma_training`
- R:
  - `backtest` = Altfunktion für alle 121 Kombinationen je Test-Ticker
  - Position und kumulierte Renditen = `moving_averages.csv`
  - Optimum = Nachbau mit gemeinsamem Fenster (Fenster nur bei eindeutigem Maximum)
- I:
  - kleines Grid: Zeilen nur für Assets ohne Benchmark, `sample_*` und `sma_opt_*` korrekt, Benchmark NULL
  - zweiter Lauf überschreibt
  - Grid bis 280 bei 180 Kursen: übersprungen und protokolliert, Lauf `success`
  - veraltete Zeilen werden entfernt (J3)
  - Schrittfolge
  - Zielschema

**Abnahme-Checkliste (Nutzer, Q20l):**
1. `.venv/Scripts/python.exe -m pytest` → 294 bestanden.
2. Laufende Instanz von `app.py` beenden. Kein `reset-schema` nötig: `ma_strategy` entsteht über `CREATE TABLE IF NOT EXISTS`, `price_features` ist unverändert.
3. `.venv/Scripts/python.exe run_pipeline.py` → Lauf `success`. Im Log je Asset ohne Benchmark: „<Ticker>: optimal SMA s/l, outperformance …“. Keine Meldung „MA optimization failed“. Die Meldung „… quotes in sample, at least 282 needed …“ nur bei Assets mit weniger als 282 Kursen.
4. Prüfabfrage (schreibgeschützt):
   ```sql
   SELECT a.ticker, m.sma_short_window, m.sma_long_window, ROUND(m.market_return, 4) AS markt,
          ROUND(m.strategy_return, 4) AS strategie, ROUND(m.outperformance, 4) AS outperf,
          ROUND(m.strategy_return - m.market_return - m.outperformance, 12) AS diff,
          m.use_train, m.train_ratio, m.sample_start, m.sample_end, m.optimized_at
   FROM ma_strategy m JOIN assets a USING (asset_id) ORDER BY a.ticker;
   ```
   → je eine Zeile für NFLX und MSFT, keine für IWDA.L.
   - Fenster: SMA1 aus 20–60, SMA2 aus 180–280.
   - `diff` = 0, `use_train` = 0, `train_ratio` NULL.
   - `sample_end` = letzter Handelstag; `optimized_at` = Laufzeit (UTC).
5. Prüfabfrage `sma_opt_*` je Asset:
   ```sql
   SELECT a.ticker, a.benchmark_flag, COUNT(*) AS zeilen, COUNT(p.sma_opt_short) AS opt_short,
          COUNT(p.sma_opt_long) AS opt_long, m.sma_short_window, m.sma_long_window
   FROM price_features p JOIN assets a USING (asset_id) LEFT JOIN ma_strategy m USING (asset_id)
   GROUP BY a.ticker ORDER BY a.ticker;
   ```
   → für NFLX/MSFT `opt_short` = `zeilen` − `sma_short_window` + 1 und `opt_long` = `zeilen` − `sma_long_window` + 1; für IWDA.L beide 0.
6. Stichprobe, letzter Tag gegen das gleitende Mittel (schreibgeschützt, Beispiel NFLX):
   ```sql
   WITH q AS (SELECT p.date, p.adj_close, p.sma_opt_long,
                     ROW_NUMBER() OVER (ORDER BY p.date DESC) AS rn
              FROM price_features p JOIN assets a USING (asset_id) WHERE a.ticker = 'NFLX')
   SELECT (SELECT sma_opt_long FROM q WHERE rn = 1) AS gespeichert,
          AVG(adj_close) AS berechnet
   FROM q WHERE rn <= (SELECT m.sma_long_window FROM ma_strategy m JOIN assets a USING (asset_id)
                       WHERE a.ticker = 'NFLX');
   ```
   → `gespeichert` = `berechnet` bis auf Rundung.
7. `.venv/Scripts/python.exe app.py` → Das Dashboard startet wie nach AP 08. Die MA-Grafiken folgen erst in AP 15.

**Abnahme (Nutzer, 2026-12-19):** abgenommen, Commit `d877b94`.

### AP 10 – ML-Kern und Modellkonfigurationen · ✅ abgenommen 2026-12-19

**Entscheidungen bei der Vorbereitung (Nutzer, 2026-12-19, jeweils Empfehlung):**
1. L1: Der Altcode aus `core/models.py` (`OneStepLSTM` alt, `MultiStepLSTM`, `ArimaModel`, `DummyModel`, Tuning) und aus `core/base_model.py` liegt unverändert in `core/legacy_models.py` und `core/legacy_base_model.py`. Einzige Änderung ist die Importzeile von `BaseModel`. Die Altskripte `ForecastModeling.py` und `core/file_adapter.py` importieren von dort. Gelöscht wird in AP 16, das alte Tuning dient AP 11 als Vorlage. `core/base_model.py` und `core/models.py` enthalten nur den neuen Code und importieren weder `kerastuner` noch `pmdarima` noch `misc.utils`.
2. L2: Der Fingerabdruck ist SHA-256 über das normalisierte JSON (sortierte Schlüssel, Zahlen nach Typ vereinheitlicht). Er enthält die Zielspalte, aber weder `name` noch `prediction_days`.
3. L3: **Seed-Standardwert 42** (`forecast.defaults.seed`), je Konfiguration überschreibbar. `enable_op_determinism` bleibt aus (Q19g). MIGRATION_PLAN Kap. 3 ist ergänzt.
4. L4: Mindesthistorie ab `data_start`: Holdout (`prediction_days + sequence_length`) plus Train und Val mit je ≥ 2 · `sequence_length` Zeilen. Mit den Standardwerten (20 / 0,75 / 90) sind das **267 Zeilen** (Holdout 110, Train 117, Val 40). Bei weniger Zeilen gibt es `InsufficientHistoryError`; das Überspringen und Protokollieren übernimmt die Forecast-Pipeline (AP 11).
5. L5: Erlaubte Features sind die Wertspalten von `price_features` und `return_features`. Die Zielspalte ist kein Feature. Spaltenfolge: Features in der Reihenfolge der Konfiguration, dann das Ziel. Die Zuordnung läuft über den Namen.
6. L6: Verworfen werden nur Zeilen mit NaN in den gewählten Features oder im Ziel, und sie werden gezählt.
7. L7: Kehrt ein früherer Fingerabdruck unter demselben Namen zurück, wird die bestehende Zeile reaktiviert. Je Asset und Name ist höchstens eine Standardkonfiguration aktiv.

**Geänderte und neue Dateien:**
- neu `core/model_configs.py`:
  - `ConfigDefinition`, `normalize`, `validate` (Listenlängen = `n_layers`, Wertebereiche, erlaubte Scaler, Optimierer, Aktivierungen und Modelltypen, Features), `fingerprint`, `make_definition`
  - `build_configs(settings, target_column, allowed_columns)`: ungültige Konfigurationen werden protokolliert und ausgelassen (Q19c)
  - `from_stored`
- neu `sql/schema/11_model_configs.sql`: DDL nach Plan Kap. 2 (UNIQUE `asset_id, name, fingerprint`, CHECK `origin`, Tuning-Spalten).
- `db/init_tables.py`: `model_configs` in `HISTORY_TABLES`.
- neu `db/repositories/model_configs.py`: `sync` (eine Transaktion, Ergebnis als `SyncResult`), `active`.
- `db/repositories/prices.py`: + `model_data_columns()`, `read_model_data(asset_id, columns, data_start)` (Join `price_features` ⋈ `return_features`, Spalten gegen das Schema geprüft).
- `core/base_model.py` neu:
  - `model_frame`, `split_sizes`, `has_min_history`, `min_history_rows`, `InsufficientHistoryError`
  - `BaseModel(config, prediction_days)` mit `split` (wie `main:_data_split`)
- `core/models.py` neu:
  - `create_sequences` über `sliding_window_view`
  - `OneStepLSTM(config, prediction_days)`: `fit_scalers`/`transform`/`inverse_target` (ein Scaler je Spalte), `build_model` (A-17), `initial_model` (Seed vor dem Bau), `fit(data, mode='evaluation'|'full', epochs, log_dir)` mit Ergebnis `FitResult` und `best_epoch`, `recursive_forecast`, `predict(context, horizon, target_dates=None)` mit `horizon_step`, `target_date` und `value`
- neu `core/legacy_models.py`, `core/legacy_base_model.py` (L1); `ForecastModeling.py` und `core/file_adapter.py`: je eine Importzeile.
- Tests:
  - neu `tests/unit/test_model_configs.py`, `tests/unit/test_model_configs_repository.py`, `tests/unit/test_models.py`, `tests/regression/test_model_data_reference.py`
  - neu `tests/regression/legacy/models.py`: eingefrorene Kopie von `_create_sequences`/`_predict` aus `main` @ `d9fe228`, `core/models.py:294-316, 427-443`. Attribute sind als Parameter übergeben, und es werden zusätzlich die vollständigen Schritte gesammelt.
  - ergänzt `tests/integration/test_schema.py` (Zielschema `model_configs`)
- Doku: MIGRATION_PLAN Kap. 1.2 (L1) und Kap. 3 (Seed), dieser Status.

**Optimierungen (Regel 8):**
- Sequenzen über `sliding_window_view`. Nachweis: Arrays identisch mit der Altfunktion (`assert_array_equal`).
- Rekursive Prognose über `model(x, training=False)`. Nachweis: alle Schritte gleich der Schleife mit `model.predict` innerhalb 1e-6.

**Ersetzte Altteile:** `ForecastModeling.merge_features`, `data_cleaning`, `filter_model_featuers`, `get_feature_scaler` (funktional ersetzt). Ebenso abgelöst sind `core/base_model.py` alt (`_data_split`, `_data_scaling`, `_create_model_id`), `OneStepLSTM.preprocess_data`/`build_model`/`train`/`_create_sequences`/`predict`/`_predict` und `misc/utils.get_log_path` (ersetzt durch `log_dir`; der Pfad folgt in AP 11). Der Altcode liegt bis AP 16 in `core/legacy_*.py`.

**Tests (2026-12-19):** `pytest` → 342 bestanden (48 neu), inkl. `slow` und `regression`.
- U Konfigurationen:
  - Zusammenführen und Überschreiben, Vorlage gültig mit Seed 42
  - Fingerabdruck stabil, gleich bei `0`/`0.0`, unabhängig vom Namen; geändert bei Seed, Feature-Reihenfolge und Zielspalte
  - zwölf ungültige Definitionen werden abgelehnt, ebenso unbekannte Features
  - eine ungültige Konfiguration wird protokolliert und ausgelassen
  - `prediction_days` je Konfiguration wird abgelehnt (Q19h)
- U Repository (Test-DB):
  - neu und unverändert
  - geändert ergibt alte inaktiv und neue aktiv
  - entfernt ergibt inaktiv ohne Löschen
  - Reaktivierung (L7)
  - getunte Konfiguration bleibt unberührt
  - `active`
  - `read_model_data`: Join, NaN, Spaltenprüfung
- U Modell:
  - `model_frame` (L6), Aufteilung wie `main`, Mindesthistorie (L4)
  - Sequenzen gleich der Altfunktion
  - Schichten gleich der Konfiguration (A-17)
  - gleicher Seed ergibt gleiche Startgewichte, anderer Seed andere
  - Zielwert aus der benannten Spalte, unabhängig von der Spaltenfolge (A-11)
  - Werktage und `horizon_step` (A-18)
  - Fehlerfälle
- U/I `slow`:
  - Scaler je Spalte, gefittet auf Train bzw. auf allen Daten (A-16)
  - zwei Trainings mit Seed 42 ergeben dieselbe `best_epoch` und einen Holdout-RMSE innerhalb 1e-3 relativ
  - Full-Fit läuft genau 3 Epochen ohne Validierung
  - rekursive Prognose gleich `main` innerhalb 1e-6
  - Testparameter: 1 LSTM-Schicht mit 8 Neuronen, `sequence_length` 5, `prediction_days` 10, 3–4 Epochen, Daten aus `default_rng(0)`
- R (Test-Ticker): Modelldaten aus `price_features`/`return_features` gleich `model_data.pkl` auf allen Referenztagen (1e-9); Referenztage sind eine Teilmenge, verworfen wird nur im Vorlauf.

**Abnahme-Checkliste (Nutzer, Q20l):**
1. `.venv/Scripts/python.exe -m pytest` → 342 bestanden (Laufzeit etwa 1 Minute, TensorFlow-Meldungen beim Start sind normal).
2. Kein `reset-schema` nötig. `.venv/Scripts/python.exe run_pipeline.py` → Lauf `success` (legt `model_configs` über `CREATE TABLE IF NOT EXISTS` an).
3. Prüfabfrage (schreibgeschützt): `SELECT COUNT(*) FROM model_configs;` → 0. Die Tabelle wird erst von der Forecast-Pipeline in AP 11 gefüllt.
4. Kurzer Rauchtest auf echten Daten, nur lesend aus `db/data.db`, ohne Schreiben; das Modell wird nicht gespeichert. Er dauert je nach Rechner 1–3 Minuten:
   ```
   .venv/Scripts/python.exe -c "from dotenv import load_dotenv; load_dotenv(); from config.settings import load_settings; from core.model_configs import build_configs; from core.base_model import model_frame; from core.models import OneStepLSTM; from db.repositories.prices import PriceRepository; from db.repositories.assets import AssetRepository; s=load_settings(); repo=PriceRepository(); cfg=build_configs(s, s.data.quote_id, repo.model_data_columns())[0]; aid=AssetRepository().get_ticker_ids()['MSFT']; df,drop=model_frame(repo.read_model_data(aid, cfg.columns, cfg['data_start']), cfg); m=OneStepLSTM(cfg, s.forecast.prediction_days); r=m.fit(df); print(len(df), drop, r.best_epoch, r.epochs_run); print(m.predict(df, 5))"
   ```
   → Ausgabe: Zeilenzahl (≥ 267), verworfene Zeilen (etwa 15–30, Vorlauf), `best_epoch` ≤ `epochs_run` ≤ 75, dann fünf Prognosezeilen mit `horizon_step` 1–5, Werktagen ab dem nächsten Werktag und Werten in der Größenordnung des aktuellen MSFT-Kurses in EUR.
5. `.venv/Scripts/python.exe app.py` → Das Dashboard startet wie nach AP 09.

**Abnahme (Nutzer, 2026-12-19):** abgenommen, Commit `d34b77d`.

### AP 11a – Bewertung, Versionen, Auswahl, Forecast-Pipeline · ✅ abgenommen 2026-12-19 (Commit `4b89cfd`)

**Entscheidungen bei der Vorbereitung (Nutzer, 2026-12-19, jeweils Empfehlung):**
1. M0: AP 11 ist geteilt in **11a** (F-07.09, F-07.10 ohne `--tune`, F-08.01, F-08.02, F-08.05, F-09.02–F-09.07, F-09.09, F-09.10) und **11b** (F-01.06, F-07.07, F-08.04, F-09.08, `deactivate-tuned`, `--tune`). MIGRATION_PLAN Kap. 4 und Kap. 5 sind angepasst.
2. M1: „Aktueller Datenstand“ ist der letzte Tag des Modellframes der jeweiligen Konfiguration (nach `data_start` und dem Verwerfen von NaN-Zeilen). Kandidaten müssen diesen Datenstand haben und dasselbe `eval_end`. Weicht `eval_start` ab (andere `sequence_length`), wird gewarnt und trotzdem verglichen.
3. M2: `parent_version_id` ist die vorherige Version derselben Konfiguration und derselben Art (Bewertung bzw. Full-Fit). Ein vorhandener Full-Fit der gewählten Bewertungsversion wird wiederverwendet. Fehlt dessen `future`-Prognose (z. B. nach Abbruch), werden die Artefakte geladen und nur die Prognose geschrieben.
4. M3: Artefakte unter `models/<TICKER>/<UTC-Stempel>_c<config_id>/` (`model.keras`, `scalers.joblib`, `logs/training`); Pfade in der DB relativ zum Projekt. `joblib==1.4.2` steht als direkte Abhängigkeit in `requirements.txt`. Versionszeile, Holdout-Prognose und Artefakte entstehen in einer Transaktion; bei einem Fehler wird der Ordner entfernt.
5. M4: Der neueste Lauf der Datenpipeline muss `success` sein. Sonst wird der Forecast-Lauf als `failed` protokolliert und das Programm endet mit Exit-Code 1.
6. M5: Bei RMSE-Gleichstand gewinnt die kleinste `version_id`. Je Asset ist höchstens eine Version aktiv, und das ist immer ein Full-Fit.
7. M6: Der Ordner `models/` (Altmodelle, etwa 362 MB) wird vom Nutzer vor dem ersten Forecast-Lauf manuell gelöscht (F-09.10, Q6e). Der Code löscht nichts.
8. M7: Die Deaktivierung bei entferntem `forecast_flag` (F-09.09) gilt bei jedem Lauf für alle Assets, auch mit `--ticker`.

**Ablauf je Asset** (`pipeline/forecast/refit.py`): Konfigurationen abgleichen → je aktiver Konfiguration Modellframe lesen, Mindesthistorie prüfen (sonst Warnung, Konfiguration übersprungen) → Bedarfsprüfung (`initial training`, `forced refit`, `new data`, `horizon changed`) → bei Bedarf Bewertungsversion mit Holdout-Prognose und -Kennzahlen → Auswahl per SQL (M1, M5) → Full-Fit mit `best_epoch` Epochen auf allen Daten (oder Wiederverwendung) → Aktivierung → `future`-Prognose ab `data_end`, falls noch nicht vorhanden. Fehler je Asset werden protokolliert, der Lauf läuft weiter (Q17e).

**Geänderte und neue Dateien:**
- neu `sql/schema/12_model_versions.sql`, `13_forecasts.sql` (PK `version_id, as_of_date, target_date`, CHECK `kind`), `14_forecasts_index.sql` (`idx_forecasts_asset_kind_target`).
- neu `sql/dashboard/01_v_active_model.sql`, `02_v_latest_future_forecast.sql` (neueste `future`-Prognose je Asset mit Ist-Kurs am `as_of_date`), `03_v_forecast_backtest.sql` (Schritt n ↔ n-ter Handelstag nach `as_of_date`, A-18).
- `db/init_tables.py`: `forecasts`, `model_versions` vor `model_configs` in `HISTORY_TABLES` (FK-Reihenfolge beim Neuaufbau).
- neu `db/repositories/model_versions.py`: `insert`, `get`, `latest`, `full_fit_of`, `candidates` (SQL: neueste Bewertungsversion je aktiver Konfiguration, gleicher Horizont, sortiert `eval_end` ↓, RMSE ↑, `version_id` ↑), `active`, `activate`, `deactivate_without_forecast_flag`.
- neu `db/repositories/forecasts.py`: `forecast_rows`, `ForecastRepository.insert` (`ON CONFLICT DO NOTHING`, Q20k), `exists`.
- `db/repositories/pipeline_runs.py`: + `latest_run(pipeline)`. `db/repositories/assets.py`: + `get_forecast_ticker_ids()`.
- `core/models.py`: + `evaluate_holdout` (Kontext = erste `sequence_length` Zeilen des Holdouts, Ziel = die letzten `prediction_days` Handelstage, A-15), `save`, `load`.
- neu `pipeline/forecast/__init__.py`, `pipeline/forecast/refit.py`.
- neu `run_forecast_pipeline.py`: Optionen `--ticker T1 T2 …`, `--force-refit`; Lauf in `pipeline_runs` mit `pipeline = 'forecast'`.
- `requirements.txt`: + `joblib==1.4.2`.
- Tests: neu `tests/unit/test_forecast_refit.py`, `tests/integration/test_forecast_pipeline.py`; ergänzt `tests/unit/test_models.py` (Speichern/Laden), `tests/integration/test_schema.py` (Zielschema, Views, Neuaufbau).
- Doku: MIGRATION_PLAN Kap. 4 und 5 (Teilung M0), FUNCTION_MATRIX Spalte „AP“ (17 Zeilen: 13 × AP 11a, 4 × AP 11b), dieser Status.

**Optimierungen:** Auswahl per SQL über die Metadaten statt Laden aller Modelle (Q7c); kein Training ohne Bedarf; Prognosen idempotent, ein zweiter Lauf schreibt nichts.

**Ersetzte Altteile (funktional, gelöscht in AP 16):** `ForecastModeling.model_building`, `model_backtesting`, Skriptteil `__main__`; `OneStepLSTM.evaluate`, `_new_data_check`, `_refit_model` (alt, in `core/legacy_models.py`); `misc/utils.get_best_modelid`; `FileAdapter.save_model`/`load_model`; Parameter `use_model_training`; Ordner `models/` (M6). Behoben: A-15 (Holdout-Kontext war in `main` um `sequence_length` Tage versetzt), A-13 (Full-Fit auf allen Daten bis zum letzten Datentag), A-18 (Backtest über Handelstage).

**Tests (2026-12-19):** `pytest` → 372 bestanden (30 neu), inkl. `slow` und `regression`.
- U (ohne Training): „perfekter“ Prognostiker auf einer Rampe → RMSE ≈ 0 (Toleranz 1e-3 wegen float32-Rekursion; ein Versatz wie in `main` ergäbe RMSE 10) und Gegenprobe mit dem alten Kontext; Bedarfsprüfung (alle vier Gründe und „kein Bedarf“); Auswahl mit veraltetem Datenstand; Kandidaten-SQL gegen synthetische Metadaten (ersetzte Version, inaktive Konfiguration, anderer Horizont, Full-Fit kein Kandidat); Gleichstand → kleinste `version_id`; Aktivierung hält genau eine aktive Version; Deaktivierung ohne `forecast_flag`; idempotentes Einfügen ohne Überschreiben; Backtest-View mit Feiertag 2024-07-04; Views `v_latest_future_forecast`, `v_active_model`.
- I `slow` (Forecast-Pipeline auf Test-DB, Artefakte unter `tmp_path`): erster Lauf (Versionen, Kennzahlen übernommen, `data_end` = letzter Datentag, Artefakte, Holdout- und `future`-Prognosen, eine aktive Version je Asset); zweiter Lauf schreibt nichts; neue Daten → neue Versionen mit Vorgänger, alte unverändert, Prognosehistorie bleibt; geänderter Horizont → Refit; `--force-refit`; fehlende `future`-Prognose aus Artefakten nachgeholt (gleiche Werte, kein Training); Auswahl unter drei Konfigurationen = minimaler RMSE, nur ein Full-Fit; `--ticker` (inkl. Warnung bei Ticker ohne Flag); `forecast_flag` entfernt → deaktiviert, auch mit `--ticker` (M7); zu kurze Historie → übersprungen; Datenlauf fehlt, `failed` oder `running` → Abbruch, Forecast-Lauf `failed`, `main` liefert 1; Fehler nach dem Training → keine Zeile, kein Artefaktordner (M3).
- U/I: Speichern/Laden liefert dieselbe Prognose, falsche Spaltenfolge abgelehnt; Zielschema `model_versions`/`forecasts`/Views; Neuaufbau `all` löscht `forecasts` vor `model_versions` vor `model_configs`.
- Testparameter: 1 LSTM-Schicht mit 4 Neuronen, `sequence_length` 5, `prediction_days` 10, 2 Epochen, Seed 42, 80 synthetische Handelstage.

**Abnahme-Checkliste (Nutzer, Q20l):**
1. `.venv/Scripts/python.exe -m pytest` → 372 bestanden (Laufzeit etwa 2 Minuten).
2. `.venv/Scripts/pip.exe install -r requirements.txt` (joblib ist normalerweise schon über scikit-learn installiert; der Befehl stellt die feste Version sicher).
3. **M6:** Ordner `models/` im Projekt manuell löschen (Altmodelle, etwa 362 MB, F-09.10, Q6e). Kein `reset-schema` nötig.
4. `.venv/Scripts/python.exe run_pipeline.py` → Lauf `success` (legt die neuen Tabellen und Views an).
5. `.venv/Scripts/python.exe run_forecast_pipeline.py` → Lauf `success`. Je Prognose-Ticker erscheinen im Log „training evaluation version (initial training)“, „full fit of version …“, „active version …“ und „N future forecast rows“. Mit den Standardparametern (4 Schichten, bis 75 Epochen) dauert das je Asset einige Minuten.
6. Prüfabfragen (schreibgeschützt):
   ```sql
   SELECT a.ticker, v.version_id, v.is_full_fit, v.evaluated_version_id, v.parent_version_id,
          v.data_end, v.prediction_days, v.best_epoch, ROUND(v.rmse, 3) AS rmse, v.eval_start,
          v.eval_end, v.eval_n_obs, v.is_active, v.artifact_dir
   FROM model_versions v JOIN model_configs c USING (config_id) JOIN assets a USING (asset_id)
   ORDER BY a.ticker, v.version_id;
   ```
   → je Prognose-Ticker eine Bewertungsversion und ein Full-Fit; gleiches `data_end` (letzter Kurstag), Kennzahlen gleich, `eval_n_obs` = `prediction_days`, nur der Full-Fit aktiv, `artifact_dir` unter `models/<TICKER>/` (Ordner existiert).
   ```sql
   SELECT a.ticker, f.kind, f.as_of_date, COUNT(*) AS n, MIN(f.target_date), MAX(f.target_date)
   FROM forecasts f JOIN assets a USING (asset_id) GROUP BY a.ticker, f.kind, f.as_of_date;
   ```
   → je Ticker `holdout` und `future` mit je `prediction_days` Zeilen; `future` mit `as_of_date` = `data_end`, Zieltage ab dem nächsten Werktag.
   ```sql
   SELECT * FROM v_active_model;
   SELECT asset_id, horizon_step, target_date, ROUND(predicted_value, 2), as_of_adj_close
   FROM v_latest_future_forecast WHERE horizon_step <= 5;
   SELECT COUNT(*) FROM v_forecast_backtest;
   ```
   → eine Zeile je Prognose-Ticker; Prognosewerte in der Größenordnung von `as_of_adj_close`; Backtest zunächst 0 Zeilen (noch keine Ist-Kurse nach `data_end`).
7. Zweiter Lauf `.venv/Scripts/python.exe run_forecast_pipeline.py` → kein Training, Log „… already exists, nothing written“; die Zeilenzahlen aus Punkt 6 bleiben gleich.
8. Optional: `.venv/Scripts/python.exe run_forecast_pipeline.py --ticker MSFT --force-refit` → je eine neue Bewertungsversion und ein neuer Full-Fit mit `parent_version_id`; die alten Zeilen bleiben, aktiv ist nur der neue Full-Fit.
9. `.venv/Scripts/python.exe app.py` → Das Dashboard startet wie nach AP 10 (Prognosen im Dashboard folgen in AP 14/15).

**Abnahme (Nutzer, 2026-12-19):** abgenommen, Commit `4b89cfd`.

**Nächster Schritt:** AP 11b (Tuning, Aufbewahrung, Wartung; Größe M) wird später in einer **neuen Sitzung** vorbereitet und umgesetzt. Einstieg nach Abschnitt 1 (Liste ab Phase 5), dann:
- MIGRATION_PLAN Kap. 5, Steckbrief AP 11b; FUNCTION_MATRIX Zeilen `| AP 11b |` (F-01.06, F-07.07, F-08.04, F-09.08); PROJECT_ANALYSIS Q5, Q6e, Q19e (Tuning nur beste Kombination, `origin = 'tuned'`), Q19h.
- Ausgangspunkt im Code: `pipeline/forecast/refit.py` (Ablauf, Artefaktpfade `models/<TICKER>/<UTC-Stempel>_c<config_id>/`), `db/repositories/model_configs.py` (Tuning-Spalten aus AP 10 noch ungenutzt), `db/repositories/model_versions.py` (`artifacts_removed`, `evaluation_log_path` noch ungenutzt), `run_forecast_pipeline.py` (Option `--tune` fehlt), `run_maintenance.py` (nur `reset-schema`).
- Altlogik: Tuning in `core/legacy_models.py` (`hyperparameter_tuning`, `_build_model_hp`) bzw. `git show main:core/models.py`; Evaluationsgrafik `git show main:misc/utils.py` (`create_in_pred_fig`, `plot_to_image`).
- Konfiguration vorhanden: `forecast.model_files_keep` (Aufbewahrung) und `forecast.tuning_search_space` in `config/settings.py`; `keras-tuner==1.4.7` steht bereits in `requirements.txt`.
- Danach folgen AP 12–16.

### AP 11b – Tuning, Aufbewahrung, Wartung · ✅ abgenommen 2026-12-20

**Entscheidungen bei der Vorbereitung (Nutzer, 2026-12-19, jeweils Empfehlung; N7 geändert):**
1. N1: Das Tuning nutzt `forecast.defaults` als Grundlage (Features, Scaler, `data_start`, `train_ratio`, `patience`, `epochs`, `seed`) und sucht `sequence_length`, `batch_size`, Schichten, Neuronen, `drop_rates`, `drop_rates_recurrent`, `dense_activation`, `optimizer` und `learning_rate`. Hyperband wie `main`: Ziel `val_loss`, `max_epochs` = `defaults.epochs`, `factor` 3, EarlyStopping mit `patience`. Je Versuch werden nur Train/Val verwendet, die Scaler nur auf Train gefittet, und das Netz wird über `OneStepLSTM.build_model` gebaut. Die Versuchsdateien liegen in einem temporären Ordner; gespeichert wird nur die beste Kombination.
2. N2: `--tune` ergänzt die Auswahl von `--ticker` um die getunten Assets. Ohne `--ticker` laufen wie bisher alle Assets.
3. N3: Die Aufbewahrung löscht nur `model.keras` und `scalers.joblib`; die TensorBoard-Logs bleiben (Q5c). N zählt je Asset über alle Konfigurationen und beide Versionsarten (nach `version_id`). Die Aufbewahrung läuft bei jedem Lauf für alle Assets.
4. N4: Bei N = 3 bleiben praktisch nur die Dateien des letzten Laufs (je Lauf mindestens Bewertung und Full-Fit). Die Metadaten bleiben vollständig.
5. N5: `remove-asset <T>` bricht ab, solange der Ticker in `universe.ticker`, `benchmark_tick` oder `forecast_ticker` steht. Vor der Rückfrage zeigt der Befehl die Zeilen je Tabelle, dann löscht er alle Asset-Tabellen in einer Transaktion und danach `models/<TICKER>/`. `fx_rates` und `pipeline_runs` bleiben. Ein Test stellt sicher, dass jede Tabelle mit `asset_id` erfasst ist.
6. N6: `deactivate-tuned <T>` schaltet nur die Konfiguration ab. Die aktive Version bleibt bis zum nächsten Forecast-Lauf.
8. N8 (Zusatz, Nutzer, nach der Umsetzung): `--tune-all` tuned alle Assets mit `forecast_flag`, ohne die Ticker aufzuzählen; schließt `--tune` aus. Mit `--ticker` werden alle getunten Assets der Auswahl hinzugefügt (wie N2). Festgehalten als Zusatz zu Q19e; FUNCTION_MATRIX F-07.07 und MIGRATION_PLAN AP 11b ergänzt.
7. N7 (geändert, Rückfrage des Nutzers): Die Evaluationsgrafik wird **nicht** als PNG in TensorBoard gespeichert, sondern aus der DB abgeleitet. Dafür gibt es die Views `v_model_evaluations` (alle Bewertungsversionen je Asset) und `v_holdout_evaluation` (Holdout-Prognose ⋈ Ist-Kurs der Zielspalte). Die interaktive Darstellung mit **Auswahl aller verfügbaren Modelle** folgt in AP 15 (Vorgabe des Nutzers). Festgehalten als Nachtrag zu Q5c in PROJECT_ANALYSIS; FUNCTION_MATRIX F-08.04 → „Anpassen“, MIGRATION_PLAN Kap. 2, AP 11b und AP 15 angepasst. `model_versions.evaluation_log_path` bleibt ungenutzt (Entscheidung über die Spalte in AP 16).

**Ablauf `run_forecast_pipeline.py`:** Suchraum prüfen (nur mit `--tune`/`--tune-all`, Abbruch vor dem ersten Schreibzugriff, Exit-Code 1) → Lauf beginnen, Datenlauf prüfen (M4) → **TUNING** (nur `--tune`/`--tune-all`) → **FORECAST/REFIT** (AP 11a; eine neue getunte Konfiguration wird als „initial training“ trainiert und ist Auswahlkandidat) → **RETENTION**.

**Geänderte und neue Dateien:**
- neu `pipeline/forecast/tuning.py`: `validate_search_space` (Aufbau und Werte; jeder Randwert wird über die Prüfregeln der Modellkonfigurationen geprüft), `definition_from_values`, Hypermodel (`build` über `OneStepLSTM.build_model`, `fit` mit Aufteilung und Skalierung je Versuch), `search` (Hyperband, Seed der Grundlage), `tune_asset` (Mindesthistorie für die größte Sequenzlänge, sonst Warnung), `run`. Name `tuned_<TICKER>_<UTC-Stempel>`. `keras_tuner` wird erst bei der Suche importiert.
- neu `pipeline/forecast/retention.py`: `versions_to_clean`, `remove_artifact_files`, `run`. Ein fehlender Ordner wird mit Warnung als bereinigt markiert.
- neu `sql/dashboard/04_v_model_evaluations.sql`, `05_v_holdout_evaluation.sql`.
- `db/repositories/model_configs.py`: + `insert_tuned` (deaktiviert die vorherige getunte Konfiguration in derselben Transaktion), `deactivate_tuned`, `active_tuned`.
- `db/repositories/model_versions.py`: + `asset_ids_with_versions`, `of_asset`, `mark_artifacts_removed`.
- `db/repositories/assets.py`: + `ASSET_TABLES`, `asset_data_counts`, `remove_asset`.
- `run_forecast_pipeline.py`: + `--tune` bzw. `--tune-all` (gegenseitig ausschließend, N8), `refit_tickers` (N2), Schritte TUNING und RETENTION.
- `run_maintenance.py`: + `remove-asset`, `deactivate-tuned` (jeweils Rückfrage mit dem Ticker), `configured_tickers`.
- Tests: neu `tests/unit/test_forecast_tuning.py`, `tests/integration/test_retention.py`, `test_maintenance.py`, `test_forecast_tuning.py` (slow), Hilfsmodul `tests/model_rows.py`. Angepasst: `test_forecast_pipeline.py::test_new_data_creates_new_versions_with_parent`. Die Aufbewahrung (Vorlage N = 3) setzt jetzt `artifacts_removed` der ältesten Version; die Spalte wird nicht mehr im Gleichheitsvergleich der alten Versionen geführt, sondern ausdrücklich geprüft. Der Test ist dadurch nicht abgeschwächt.
- Doku: PROJECT_ANALYSIS (Nachtrag Q5c), FUNCTION_MATRIX (F-08.04, D-15, Kap. 4), MIGRATION_PLAN (Kap. 2 Views, Kap. 4, AP 11b, AP 15), dieser Status.

**Optimierungen:** Tuning und Training nutzen denselben Netzaufbau (`build_model`) statt der eigenen Kopie aus `main`. Der Pipelinelauf erzeugt keine Bilddateien mehr (matplotlib und TensorBoard-Bilder entfallen).

**Ersetzte Altteile (funktional, gelöscht in AP 16):** `hyperparameter_tuning`, `_build_model_hp` (`core/legacy_models.py`, Import `kerastuner`); `misc/utils.create_in_pred_fig`, `plot_to_image` (nur `main`); Parameter `use_hp_tuning`. Keine Abweichung im Regressionssinn: Das Tuning ist in `main` ausgeschaltet, die Abweichung beim Dropout ist durch Q19c entschieden.

**Tests (2026-12-19):** `pytest` → 423 bestanden (51 neu), inkl. `slow` und `regression`.
- U: Vorlage des Suchraums gültig; Grundlage = `defaults` plus Zielspalte; 9 Strukturfehler und 5 Wertfehler werden abgelehnt (z. B. unbekannter Optimierer, 0 Neuronen, Dropout 1.0); Kombination → gültige Definition, Grundlage unverändert; Registrierung je Schicht; `refit_tickers`; Parser `--tune`, `--tune-all` (schließen sich aus).
- I: Aufbewahrung (letzte N plus aktive Version, Logs bleiben, Metadaten und Pfade bleiben, zweiter Lauf ohne Wirkung, N = 0 behält die aktive Version, fehlender Ordner); `remove-asset` (vollständig, anderes Asset und `fx_rates` unverändert, Ordner entfernt, Abbruch ohne Bestätigung, Abbruch bei Ticker in der Konfiguration ohne Rückfrage, unbekannter Ticker, Abdeckung aller Tabellen mit `asset_id`); `insert_tuned` (eine aktive getunte Konfiguration, Prüfung der Herkunft und Metadaten, `sync` lässt getunte Konfigurationen unberührt); `deactivate-tuned` (Abbruch, Deaktivierung, aktive Version bleibt); Views (nur Bewertungsversionen, `is_selected`, Ist nach Zielspalte `adj_close`/`close`, Handelstag mit Lücke, RMSE aus der View).
- I `slow`: Tuning mit Mini-Suchraum erzeugt `origin = 'tuned'` mit Metadaten und wird im selben Lauf trainiert und bewertet; ein zweites Tuning deaktiviert das erste, je Asset genau eine aktive Version; Asset ohne `forecast_flag` übersprungen; `--ticker NFLX --tune MSFT` trainiert beide; ungültiger Suchraum → kein Lauf, keine Zeile, `main` liefert 1; `--tune-all` tuned alle Prognose-Assets (je Asset bewertete Modelle beider Herkünfte, Benchmark ausgenommen), auch über `main` mit `--ticker`; Aufbewahrung im Lauf (N = 1); RMSE aus `v_holdout_evaluation` = gespeicherter RMSE (rel. 1e-9) für alle Versionen.
- Testparameter: Mini-Suchraum (Sequenzlänge 5, Batch 16, 1–2 Schichten, 4/8 Neuronen, `adam`/`rmsprop`, Lernrate 0.001–0.01 log), `max_epochs` 2, Seed 42, 80 synthetische Handelstage, `prediction_days` 10.

**Korrektur aus der Abnahme (2026-12-20, Checkliste Schritt 5, Freigabe des Nutzers):** Beim Tuning von MSFT und NFLX (`max_epochs` 75) erschienen bei jedem von Hyperband fortgesetzten Versuch zwei UserWarnings. Die Tests sahen sie nicht, weil mit `max_epochs` 2 kein Versuch fortgesetzt wird.
- `Skipping variable loading for optimizer '<opt>', because it has 2 variables whereas the saved optimizer has N variables`: **echte Wirkung.** Keras 3 legt die Optimizer-Variablen erst beim ersten Trainingsschritt an. Beim Laden des Checkpoints wurde daher der Optimizer-Zustand (Momente von Adam/Nadam, Mittel von RMSprop) verworfen; nur die Gewichte wurden geladen. Fortgesetzte Versuche liefen mit „kaltem“ Optimizer weiter (MSFT: etwa 30 von 90 Versuchen). **Behebung:** `LSTMHyperModel.build` baut den Optimizer sofort (`model.optimizer.build(model.trainable_variables)`); der Trainingspfad in `core/models.py` bleibt unverändert.
- `Model 'sequential' had a build config, but the model cannot be built automatically …`: **harmlos.** keras_tuner ruft `build_from_config` auf dem bereits gebauten Netz auf; die gespeicherte Form (Liste aus JSON) passt formal nicht zum Tupel des `Input`, Keras fängt den Fehler ab. Die Gewichte werden danach vollständig geladen. **Behebung:** Diese eine Meldung wird in `search()` während `tuner.search` über `warnings.catch_warnings` ausgeblendet; andere Warnungen bleiben sichtbar.
- `WARNING - … tf.reset_default_graph is deprecated …` (einmal je Prozess, aus `keras.backend.clear_session()` vor jedem Versuch): **harmlos, bekannter Hinweis**, wird bewusst nicht unterdrückt (dafür müsste der TensorFlow-Logger global stummgeschaltet werden).
- Die bisherigen getunten Konfigurationen sind gültig, aber nicht optimal gesucht. Der Nutzer wiederholt das Tuning (Schritt 5) später selbst; die vorherige getunte Konfiguration wird dabei automatisch inaktiv.
- Geändert: `pipeline/forecast/tuning.py` (`build`, `search`, Konstante `_BUILD_CONFIG_WARNING`); `tests/integration/test_forecast_tuning.py` + `test_resumed_trials_restore_optimizer_without_warnings` (slow; `max_epochs` 3 erzwingt fortgesetzte Versuche, geprüft über einen Spion auf `Hyperband._build_hypermodel`; keine der beiden UserWarnings; Seed 42, 120 synthetische Handelstage). Gegenprobe: ohne die Korrektur schlägt der Test mit „Skipping variable loading for optimizer 'adam' …“ fehl.
- Tests (2026-12-20): `pytest` → 424 bestanden, inkl. `slow` und `regression`.

**Abnahme-Checkliste (Nutzer, Q20l):**
1. `.venv/Scripts/python.exe -m pytest` → 424 bestanden (etwa 7 Minuten).
2. `.venv/Scripts/python.exe run_pipeline.py` → Lauf `success` (legt die Views `v_model_evaluations` und `v_holdout_evaluation` an).
3. `.venv/Scripts/python.exe run_forecast_pipeline.py` → Lauf `success`, im Log „SUCCESS RETENTION“ und „Retention: artifacts of N model versions removed …“.
4. Prüfabfragen (schreibgeschützt):
   ```sql
   SELECT ticker, version_id, config_name, origin, data_end, ROUND(rmse, 3) AS rmse, eval_n_obs, is_selected
   FROM v_model_evaluations ORDER BY ticker, version_id;
   ```
   → alle Bewertungsversionen je Prognose-Ticker; je Ticker genau eine mit `is_selected = 1`.
   ```sql
   SELECT version_id, COUNT(*) AS n, COUNT(actual_value) AS n_actual,
          ROUND(SQRT(AVG((predicted_value - actual_value) * (predicted_value - actual_value))), 3) AS rmse_view
   FROM v_holdout_evaluation GROUP BY version_id;
   ```
   → `n` = `n_actual` = `prediction_days`; `rmse_view` entspricht `rmse` aus der ersten Abfrage. Kleine Abweichungen sind möglich, wenn `adj_close` seit dem Training rückwirkend angepasst wurde.
   ```sql
   SELECT a.ticker, v.version_id, v.is_full_fit, v.is_active, v.artifacts_removed, v.artifact_dir
   FROM model_versions v JOIN model_configs c USING (config_id) JOIN assets a USING (asset_id)
   ORDER BY a.ticker, v.version_id;
   ```
   → Je Ticker haben höchstens die letzten 3 Versionen und die aktive Version `artifacts_removed = 0`. Im Ordner einer bereinigten Version fehlen `model.keras` und `scalers.joblib`, `logs/` ist noch da.
5. Tuning für ein Asset (dauert mit den Standardwerten lange, etwa 70 Versuche, eher Stunden als Minuten): `.venv/Scripts/python.exe run_forecast_pipeline.py --tune MSFT`. Für einen kürzeren Probelauf vorübergehend in `parameter.json` den Suchraum verkleinern (z. B. `num_layers` max 2, `units` max 64). → Log „config 'tuned_MSFT_…' created, best val_loss … after N trials“, **keine** UserWarnings „Skipping variable loading for optimizer …“ oder „had a build config …“ (die einmalige TensorFlow-Zeile `tf.reset_default_graph is deprecated` ist erwartet), danach „training evaluation version (initial training)“ für die getunte Konfiguration.
   ```sql
   SELECT config_id, name, origin, is_active, tuned_at, tuning_data_end, tuning_best_val_loss, tuning_trials, sequence_length
   FROM model_configs WHERE origin = 'tuned';
   ```
   → eine aktive Zeile mit Metadaten; in `v_model_evaluations` erscheint eine Bewertungsversion dieser Konfiguration.
   Variante für alle Prognose-Assets: `.venv/Scripts/python.exe run_forecast_pipeline.py --tune-all` → je Prognose-Ticker eine getunte Konfiguration; in `v_model_evaluations` je Ticker Bewertungsversionen mit `origin` `parameter` und `tuned`.
6. Optional: `.venv/Scripts/python.exe run_maintenance.py deactivate-tuned MSFT` → Rückfrage mit `MSFT` bestätigen → `is_active = 0` der getunten Konfiguration; der nächste Forecast-Lauf wählt unter den übrigen Konfigurationen.
7. Optional `remove-asset` (nur mit einem nicht mehr benötigten Asset und nach einer Sicherungskopie von `db/data.db`): Ticker zuerst aus `parameter.json` entfernen, dann `.venv/Scripts/python.exe run_maintenance.py remove-asset <T>` → Zeilen je Tabelle prüfen, mit dem Ticker bestätigen → `SELECT COUNT(*) FROM assets WHERE ticker = '<T>'` → 0. Zur Probe ohne Löschen: `remove-asset MSFT` muss abbrechen, solange MSFT in der Konfiguration steht.
8. `.venv/Scripts/python.exe app.py` → Das Dashboard startet wie nach AP 11a (Holdout-Grafik mit Modellauswahl folgt in AP 15).

**Abnahme (Nutzer, 2026-12-20):** abgenommen. Checkliste Schritte 1–8 geprüft; die Prüfabfrage zu `model_configs`/`model_versions` bestätigt je getuntem Ticker zwei Bewertungsversionen und einen aktiven Full-Fit der Version mit dem kleineren RMSE. Das erneute Tuning nach der Korrektur vom 2026-12-20 führt der Nutzer später selbst aus. Commit durch den Nutzer.

**Nächster Schritt:** AP 12 (siehe unten).

### AP 12 – Dashboard-Grundgerüst · ✅ abgenommen 2026-12-20 (Commit `cee7f39`)

Vorbereitet nach Abschnitt 1 (Liste ab Phase 5): MIGRATION_PLAN Kap. 0, 1, 5 (AP 12), 6; FUNCTION_MATRIX F-01.07, F-12.01–F-12.03, F-12.15, F-12.16, F-13.01, F-13.02 und Kap. 4; PROJECT_ANALYSIS Q9/9a, Q16, Q17f–Q17i, Q20e, Q20f, 9.7; Quellcode `app.py`, `dashboard/`, `core/dashboard_adapter.py`, `db/repositories/pipeline_runs.py`; Stilarten aus `main:core/dashboard_adapter.py:67-110, 1199-1441`.

**Entscheidungen bei der Vorbereitung (Nutzer, 2026-12-20, jeweils Empfehlung; O1 ergänzt):**
1. O1 Anzeige Datenstand (F-12.16, Q9a): Zeile im Kopf „Datenstand: TT.MM.JJJJ · Forecast: TT.MM.JJJJ“ aus `finished_at` des letzten erfolgreichen Laufs je Pipeline. **Ergänzung des Nutzers:** nur das Datum (Ortszeit), keine Uhrzeit; Bezeichnung „Datenstand“ statt „Daten“. Ohne erfolgreichen Lauf „–“.
2. O2 Market in AP 12: Die Market-Sektion zieht nach `dashboard/sections/market.py` und nutzt Auswahl, Cache, Regler und Tabellenfabrik. Kennzahlen (Altformeln aus `misc.utils`), Benchmark-Vergleich und Figuren-Umbau bleiben in AP 13.
3. O3 Gerüst der Sektionen Portfolio, Technical, Backtesting: Überschrift, Regler (Portfolio, Technical) mit Zeitraumanzeige, Hinweis „Inhalt folgt in AP 14/15“.
4. O4 Cache: `DataCache` im Dashboard-Adapter (`get(Schlüssel, Lader)`, Einträge je Asset bzw. je Datenart); vor jedem Zugriff `latest_success()` über beide Pipelines; neue `run_id` leert den Cache; `RLock` gegen parallele Callbacks.
5. O5 Views: `v_returns` und `v_latest_price`; `v_asset_names` entfällt (Anzeigename hängt von `display_name_field` ab, Auflösung mit Ersatzregel an genau einer Stelle im Adapter, Q16).
6. O6 Styling: Tabellenfabrik, Stilarten mit S1–S7, Konfigurationsmechanismus und Registrierfunktion; Konfigurationseintrag zunächst nur für die Market-Tabelle, die übrigen vier mit ihren Tabellen in AP 13–15.
7. O7 `app.py`: `create_app(settings)` mit Layout als Funktion; `app.run` statt des veralteten `app.run_server` (Dash 2.17.1).

**Aufbau:** `app.py` → `create_app(settings)` erzeugt einen `DashboardAdapter`, setzt `app.layout = lambda: create_layout(adapter)` (Layout bei jedem Laden der Seite, Q9/Q20f) und registriert die Callbacks je Sektion. Kopf (`header`) → Market → Portfolio → Technical → Backtesting.

**Geänderte und neue Dateien:**
- neu `sql/dashboard/06_v_returns.sql` (Renditen aller Assets mit `ticker`, `benchmark_flag`, ohne Asset-Filter), `07_v_latest_price.sql` (neueste Zeile mit `close` je Asset, `price_date`; Assets ohne Kurs fehlen; Verbraucher AP 14).
- `core/dashboard_adapter.py` neu aufgebaut: `display_name` (Ersatzregel, Leerzeichen), `unique_labels` (gleiche Namen erhalten den Ticker als Zusatz), `reconcile_selection`, `local_date`, `DataCache`, `DashboardAdapter` (`assets`, `selectable_assets`, `reconcile`, `labels`, `data_status`, `date_range`, `returns`, `cumulative_returns`, `performance_rows`, `correlation`). Daten über den Ticker geschlüsselt; keine Figuren mehr im Adapter (E-04); entfernt: Importe `rename_*`, `calculate_returns`, `cumulate_returns`, `get_future_returns`, `PortfolioGenerator`, `lru_cache`, Filter `active_flag`.
- `db/repositories/pipeline_runs.py`: + `latest_success_finished_at(pipeline)`.
- neu `dashboard/sections/header.py` (Titel, Datenstand, globale Auswahl `asset_selection`, Speicher `asset_selection_store` mit `storage_type="local"`, ein Callback für Auswahlfeld und Speicher über `selection_update`), `market.py` (ersetzt `dashboard/callbacks.py`), `placeholders.py` (Gerüst Portfolio, Technical, Backtesting; die Sektionen erhalten in AP 14/15 eigene Module nach E-03).
- neu `dashboard/components/sliders.py` (`date_to_ts`/`ts_to_date` in UTC, `slider_config`, `build_range_slider`, `is_at_data_edge` für Q20c, `register_period_display`; ersetzt `layout_data.load_slider_values`), `dashboard/components/tables.py` (Tabellenfabrik, Formate `percent_signed`/`percent`/`number`, Tooltip „Farbskala relativ zu den Werten der Tabelle“ bei relativen Skalen).
- `dashboard/styles/table_styles.py` neu aufgebaut (ersetzt `PerformanceTableStyler`): `diverging`, `volatility`, `abs_scale` (Korrelation), `heatbar`; `TABLE_CONFIG`, `resolve_columns` (Schlüssel aus `constant.json["dashboard"]`, `@port_keys`), `build_styles`, `register_table_styling` (Eingang `derived_viewport_data`, damit `row_index` der Heatbar zur sichtbaren Seite passt). Grenzen in Festkomma, äußerste Stufen nach außen offen, Korrelation ohne `||`-Bedingungen (je Stufe ein Eintrag für positive und negative Werte).
- neu `dashboard/figures.py` (Figuren der Market-Sektion unverändert aus dem Adapter herausgelöst, `empty_figure`).
- `dashboard/layout.py`: `create_layout(adapter)`, `register_callbacks(app, adapter)`.
- `app.py`: `create_app(settings)`, `app.run`, Übergabe der Konfiguration aus `main`.
- Tests: neu `tests/unit/test_dashboard_adapter.py`, `test_dashboard_sliders.py`, `test_table_styles.py`, `tests/integration/test_dashboard.py`.
- Doku: MIGRATION_PLAN (AP 12: Views, Sektionsgerüst), FUNCTION_MATRIX (F-12.16, F-13.01), dieser Status.

**Darstellung der Market-Tabelle (S6):** Werte werden ungerundet als Anteile geliefert und in der Tabelle formatiert: Renditen in Prozent mit Vorzeichen, Volatilität in Prozent. Die Volatilität stammt bis AP 13 aus der Altformel (`sqrt(std · 252)`, Q2); die Korrektur folgt mit `core/metrics.py` in AP 13.

**Ersetzte Altteile (funktional, gelöscht in AP 16):** `misc/utils.rename_dataframe`/`rename_dictionary`, `Visualization.py`, `dashboard/layout_data.load_active_assets`, `dashboard/layout_data.load_slider_values` (→ `components/sliders.py`), `dashboard/callbacks.py` (→ `sections/market.py`). Angepasst im AP: `core/dashboard_adapter.py`, `PerformanceTableStyler` (→ `table_styles.py`), `app.py`. `dashboard/callbacks.py` und `dashboard/layout_data.py` liegen unverändert und ungenutzt bis AP 16.

**Optimierungen:** keine über Q9/Q17i hinaus (wie Steckbrief).

**Tests (2026-12-20):** `pytest` → 475 bestanden (51 neu), inkl. `slow` und `regression`.
- U: Anzeigename (Feld, Ersatzregel, Leerzeichen), eindeutige Beschriftung; Auswahlabgleich (ohne Speicher alle, unbekannte entfallen, leere Auswahl bleibt, neue Assets nicht ergänzt, Benchmark nicht auswählbar); Abgleich Auswahlfeld ↔ Speicher; Cache (Treffer, einmaliges Neuladen bei neuer Version, ohne erfolgreichen Lauf); Datum des Datenstands in UTC-5 (Unterprozess, `TZ=EST5EDT`) und Text „Datenstand: … · Forecast: –“; Regler (Hin- und Rückweg auch an Sommerzeit-Tagen, Mitternacht UTC, UTC-5 im Unterprozess mit Nachweis der alten Verschiebung, Jahresmarken im Bereich, ohne Daten gesperrt, Reglerende am Datenrand); Styling (Konfiguration mit `port_keys`, unbekannte Schlüssel ignoriert; 0 und Werte nahe 0 neutral; jeder Wert in genau einer Stufe, Randwerte in der unteren Stufe; relative Skala; normale Schriftstärke; Volatilität Minimum/Maximum; Korrelation eine Farbe nach Betrag; Heatbar proportional und begrenzt; Grundstyles bleiben; Formate `+.2%`, `.2%`, `.2f`; Tooltip bei relativer Skala).
- I: Views (`v_returns` ohne Filter mit Benchmark; `v_latest_price` neueste Zeile mit Kurs, Asset ohne Kurs fehlt); Beschriftung nach `display_name_field`; Auswahloptionen ohne Benchmark; Renditen je Ticker und Zeitraum; Wertebereich über alle Assets, ohne Renditen `None`; Cache schaltet nur nach erfolgreichem Lauf um (laufend/fehlgeschlagen ohne Wirkung, Forecast-Lauf schaltet um); Datenstand je Pipeline; Performance ungerundet; App-Layout mit Auswahl, Speicher (`local`), Datenstand und drei Reglern mit gleichem Bereich; neuer Lauf ohne Neustart im Layout sichtbar; Dash-Requests über den Flask-Testclient (Layout, 5 Callbacks ohne Zyklusfehler, Market-Callback mit Beschriftungen, Abgleich der gespeicherten Auswahl).

**Abnahme-Checkliste (Nutzer, Q20l):**
1. `.venv/Scripts/python.exe -m pytest` → 475 bestanden (etwa 8 Minuten).
2. `.venv/Scripts/python.exe run_pipeline.py` → Lauf `success` (legt die Views `v_returns` und `v_latest_price` an).
3. Prüfabfragen (schreibgeschützt):
   ```sql
   SELECT (SELECT COUNT(*) FROM v_returns) AS n_view, (SELECT COUNT(*) FROM return_features) AS n_table,
          (SELECT COUNT(DISTINCT ticker) FROM v_returns) AS n_assets, (SELECT COUNT(*) FROM assets) AS n_assets_table;
   ```
   → `n_view` = `n_table`; `n_assets` = Zahl der Assets mit Renditen (einschließlich Benchmark).
   ```sql
   SELECT ticker, price_date, ROUND(close, 2) AS close FROM v_latest_price ORDER BY ticker;
   ```
   → je Asset genau eine Zeile mit dem letzten Handelstag; der Kurs entspricht `close` in `price_features` an diesem Tag.
4. `.venv/Scripts/python.exe app.py` → M-Prüfpunkte im Browser:
   - Kopf: „Datenstand: TT.MM.JJJJ · Forecast: TT.MM.JJJJ“ (Datum des letzten erfolgreichen Laufs je Pipeline, ohne Uhrzeit).
   - Auswahlfeld „Assets“: Anzeigenamen (`short_name`), ohne die Benchmark `IWDA.L`; beim ersten Aufruf alle Assets ausgewählt.
   - Ein Asset abwählen → Market-Grafik, Tabelle und Heatmap aktualisieren sich. Seite neu laden (F5) → Auswahl bleibt erhalten. Alle abwählen → Hinweis „Keine Daten für die Auswahl“, leere Tabelle.
   - Drei Regler (Market, Portfolio, Technical) mit Jahresmarken und gleichem Bereich; Verschieben ändert die Zeitraumanzeige der jeweiligen Sektion, nur der Market-Regler ändert Grafiken.
   - Market-Tabelle: Renditen in Prozent mit Vorzeichen (z. B. `+12.34%`), Volatilität in Prozent; Färbung rot/grün in Stufen, Werte nahe 0 ungefärbt, Schrift in gefärbten Zellen nicht fett; Tooltip am Spaltenkopf „Farbskala relativ zu den Werten der Tabelle“; Zebra-Streifen bleiben sichtbar.
   - Sektionen Portfolio, Technical, Backtesting mit Hinweis „Inhalt folgt in AP 14/15“.
5. Neuer Datenstand ohne Neustart: Dashboard offen lassen, `run_pipeline.py` oder `run_forecast_pipeline.py` ausführen, danach die Seite neu laden → in der Konsole des Dashboards erscheint „Dashboard cache: new data version …, cache cleared“; ein geänderter Datenstand bzw. Forecast-Tag ist im Kopf sichtbar.

**Abnahme (Nutzer, 2026-12-20):** abgenommen, Checkliste Schritte 1–5 geprüft, Commit `cee7f39`.

**Nächster Schritt:** AP 13 (siehe unten).

### AP 13 – Market-Sektion · ✅ abgenommen 2026-12-20 (Commit `023ba48`)

Vorbereitet nach Abschnitt 1 (Liste ab Phase 5): MIGRATION_PLAN Kap. 5 (AP 13); FUNCTION_MATRIX F-12.04–F-12.06, A-01, A-06, Kap. 4; PROJECT_ANALYSIS Q2/Q2c, Q16, Q17f/Q17i, Q18a/Q18b; Quellcode `core/dashboard_adapter.py`, `core/metrics.py`, `dashboard/sections/market.py`, `dashboard/figures.py`; Altlogik `main:core/dashboard_adapter.py:163-185, 560-608`; Referenztests `tests/regression/test_metrics_reference.py`, `test_process_prices_reference.py`.

**Befunde:**
- Die Market-Sektion in `main` zeigt nur Aktien (`stock_rets`), nie die Benchmark; die Benchmark erscheint nur in der Portfolio-Sektion (`main:core/dashboard_adapter.py:893-987`).
- Kumulierung in `main` mit `ffill` nur für die Grafik (`:583`); Tabelle mit Gesamt-, ann. Rendite und Altformel der Vola (`:596-608`).
- In `main` heißt die Market-Tabelle `stock_performance_table`, `performance_table` ist die Portfolio-Tabelle (AP 14). In `013` trägt die Market-Tabelle seit AP 12 die id `performance_table`.
- `core/metrics.py` (AP 08) deckt F-06.03–F-06.07 ab; die Kennzahlen lassen sich spaltenweise in einem Aufruf berechnen.

**Entscheidungen bei der Vorbereitung (Nutzer, 2026-12-20, jeweils Empfehlung; T2 ergänzt):**
1. T1 Kumulierte Renditen über `core.metrics.cumulate_returns` (Startwert 1000) im Reglerzeitraum; `ffill` nur in der Figur wie `main`; Beschriftung „Cumulative Returns“/„Asset“ wie `main`; Zeitraum in der Textanzeige wie AP 12.
2. T2 Tabellen-id `stock_performance_table` wie `main`. **Ergänzung des Nutzers:** Die Portfolio-Tabelle in AP 14 heißt `portfolio_performance_table` (vermerkt im Steckbrief AP 14).
3. T3 Keine Benchmark in der Market-Sektion (wie `main`); der Adapter filtert Benchmark-Ticker heraus.
4. T4 Fehlende Kennzahl: Zeile bleibt, Zelle zeigt „–“ (`nully` der Formate).
5. T5 R-Test gegen Log-Renditen auf echten Handelstagen aus `features/daily_trading_data.pkl` (Altformeln für Gesamt- und ann. Rendite, `std · sqrt(252)` für die Vola, `corr()`), Toleranz 1e-12, plus Nachweis A-06 an LYP6.DE.
6. T6 Kennzahlen der Tabelle spaltenweise in einem Aufruf (Regel 8).

**Geänderte und neue Dateien:**
- `core/dashboard_adapter.py`: Kennzahlen, Kumulierung und Korrelation über `core.metrics` (`total_return`, `annualized_return`, `annualized_vola`, `cumulate_returns`, `correlation`), spaltenweise (T6); neu `market_tickers` (ohne Benchmark, T3), `market_returns`; fehlende Werte als `None` (T4). Import der Altformeln aus `misc.utils` entfernt.
- `dashboard/figures.py`: `ffill` nur für die Darstellung, Beschriftung wie `main`, Titel „Cumulative Stock Returns“.
- `dashboard/sections/market.py`: Tabellen-id `stock_performance_table`, Überschrift „Correlation Matrix“ wie `main` (dort mit Tippfehler).
- `dashboard/styles/table_styles.py`: Konfigurationseintrag `stock_performance_table`, Hinweis auf `portfolio_performance_table`.
- `dashboard/components/tables.py`: Formate mit `nully` „–“.
- Tests: neu `tests/regression/test_market_reference.py`, `tests/unit/test_dashboard_figures.py`; erweitert `tests/integration/test_dashboard.py` (Market: Vola-Formel, Benchmark, fehlende Kennzahl, Startwert 1000; Dash-Callback mit Benchmark in der Auswahl), `tests/unit/test_table_styles.py` (`nully`, neue Tabellen-id).
- Doku: MIGRATION_PLAN (AP 13 Entscheidungen, AP 14 Tabellen-id), dieser Status.

**Ersetzte Altteile (funktional, gelöscht in AP 16):** Altkennzahlen `calc_total_return`, `calc_annualized_mean_return`, `calc_annualized_vola` im Dashboard-Adapter, Inline-Kumulierung; `dashboard/callbacks.py` (bereits seit AP 12 durch `sections/market.py` ersetzt). Ende der Einschränkung aus Regel 6: Market ist vollständig.

**Optimierungen:** T6 umgesetzt; Gleichheit mit der Berechnung je Asset durch den R-Test belegt (1e-12).

**Tests (2026-12-20):** `pytest` → 486 bestanden (11 neu), inkl. `slow` und `regression`.
- U: Figur füllt Lücken nur in der Darstellung (Lücke vor dem ersten Wert bleibt, Eingabe unverändert), Beschriftung; leere Auswahl → Hinweisfiguren; Formate zeigen „–“.
- I: Vola nach `std · sqrt(252)`; Benchmark aus Tabelle, Kumulierung und Korrelation herausgefiltert, nur Benchmark → leere Tabelle; eine Beobachtung → Vola `None`, Gesamtrendite vorhanden; Kumulierung ab 1000; Dash-Callback mit Benchmark in der Auswahl liefert nur die Aktien.
- R: Performance-Tabelle über den Adapter (gesamter Zeitraum und Teilzeitraum 2024-03-01 bis 2025-06-30) gegen die Altformeln bzw. die korrigierte Vola für 4GLD.DE, GAGG.MI, LYP6.DE (1e-12); Altformel der Vola weicht ab (A-01); Kumulierung und Korrelation gegen `main` (1e-12); A-06: LYP6.DE 29,8 % (Werktagsraster) gegen 36,1 % (echte Handelstage) im selben Zeitraum.

**Abnahme-Checkliste (Nutzer, Q20l):**
1. `.venv/Scripts/python.exe -m pytest` → 486 bestanden (etwa 9 Minuten).
2. `.venv/Scripts/python.exe app.py` → M-Prüfpunkte im Browser:
   - Market-Grafik „Cumulative Stock Returns“: Linien starten bei 1000 am Beginn des Reglerzeitraums, y-Achse „Cumulative Returns“, Legende „Asset“ mit Anzeigenamen; keine Linienunterbrechungen an Feiertagen.
   - Performance-Tabelle: Volatilität jetzt nach korrigierter Formel (für typische Aktien etwa 15–40 % statt der bisherigen höheren Werte); Renditen mit Vorzeichen in Prozent; Färbung wie in AP 12.
   - Regler auf einen sehr kurzen Zeitraum (ein Handelstag) → Volatilität „–“.
   - Überschrift „Correlation Matrix“ über der Heatmap; Achsen mit Anzeigenamen; keine Benchmark (`IWDA.L`) in Grafik, Tabelle und Heatmap.
3. Optional Plausibilität (schreibgeschützt, ein Asset aus der Auswahl, gesamter Zeitraum):
   ```sql
   SELECT a.ticker, COUNT(*) AS n, EXP(SUM(r.daily_returns)) - 1 AS total_return, AVG(r.daily_returns) * 252 AS ann_return
   FROM return_features r JOIN assets a USING (asset_id) WHERE a.ticker = 'MSFT' GROUP BY a.ticker;
   ```
   → `total_return` und `ann_return` entsprechen der Tabellenzeile bei voll aufgezogenem Regler (Anzeige in Prozent).

**Abnahme (Nutzer, 2026-12-20):** abgenommen, Checkliste geprüft, Commit `023ba48`.

**Nächster Schritt:** AP 14 (siehe unten).

### AP 14 – Portfolio · ✅ abgenommen 2026-12-20 (Commit `74c51f7`)

Vorbereitet nach Abschnitt 1 (Liste ab Phase 5): MIGRATION_PLAN Kap. 5 (AP 14, Vorgabe `portfolio_performance_table`); FUNCTION_MATRIX F-10.01–F-10.08, F-11.01–F-11.05, F-12.07, F-12.08, A-01, A-08, A-19, A-20, A-22–A-25; PROJECT_ANALYSIS Q20a–Q20d, Q18e, Q17h; Altlogik `main:core/portfolio_generator.py`, `main:core/dashboard_adapter.py:187-251, 700-1026, 1142-1158`, `main:config/constant.json`; Referenzdaten `data/processed/portfolio_long_position.pkl`, `portfolio_performance.csv`, `data/raw/stock_returns.csv`; vorhandene Views `v_latest_price` (AP 12), `v_latest_future_forecast` (AP 11a).

**Befunde:**
- `main` verwirft nach dem Zuschnitt auf den Regler die erste Zeile und setzt NaN → 0 (`_return_cleaning`, `:1152-1158`), für Bestandteile und Benchmark; die Market-Sektion verwirft keine Zeile.
- Die Max-Sharpe-Zielfunktion in `main` skaliert die Rendite mit einem positiven Faktor (A-19); bei `risk_free_rate` 0 ändert das die Gewichte nicht, nur die Konvergenz von SLSQP. Ein R-Vergleich der Gewichte mit Toleranz 0,001 ist damit möglich.
- `constant.json` in `013` fehlen die Spaltennamen der Portfolio-Tabellen (`sharpe_ratio`, `bench_corr`, `opt_weight`, `act_weight`, `long_pos`, `amount`, `benchmark`); `port_keys` enthält noch `equal`.
- Referenz für die Stückzahl-Logik (A-08): `portfolio_long_position.pkl` (je Typ `OPTIMAL_WEIGHT`, `ACTUAL_WEIGHT`, `LONG_POSITION`, `AMOUNT`); Kurs = `AMOUNT / LONG_POSITION` nur für Positionen > 0; `investment` aus `parameter.legacy.json`.
- Die Custom-Eingaben speichert `main` in einem `dcc.Store` ohne `storage_type` (nur im Speicher der Seite, nach dem Neuladen leer).

**Entscheidungen bei der Vorbereitung (Nutzer, 2026-12-20: alle Empfehlungen übernommen):**
- U1 Erste Zeile des Reglerzeitraums: wie `main` verworfen (vor der Fensterbestimmung nach Q20b); so sind die R-Vergleiche bei gleicher Historie identisch.
- U2 Spaltennamen in `constant.json["dashboard"]` ergänzen: „Sharpe Ratio“, „Benchmark Correlation“, „Optimal Weight“, „Actual Weight“, „Long Position“, „Amount (EUR)“, „Price (EUR)“, „Price Date“, „Benchmark“; `port_keys.equal` entfernen. Benchmark-Zeile und -Linie heißen „Benchmark (<Anzeigename>)“.
- U3 Long-Positionen: zusätzlich Kurs (EUR) und Kursdatum je Asset; Asset ohne Kurs: Zeile bleibt mit „–“ und Hinweis.
- U4 Custom-Eingaben wie `main` im Speicher der Seite (`dcc.Store` ohne `storage_type`), Beschriftung mit Anzeigenamen; neue Bestandteile starten mit 0.
- U5 Hinweise gesammelt unter der Grafik: gekürztes Fenster (Start und bestimmendes Asset), kein gemeinsamer Tag, ausgeblendeter Typ (Optimierung fehlgeschlagen bzw. Custom ungültig), Zukunftslinie (prognostizierter Gewichtsanteil je Typ, ältere Prognosen mit `as_of_date`, Grund ohne Zukunftslinie), Asset ohne Kurs.
- U6 Tabellen-Styling: `portfolio_performance_table` (Renditen divergierend in Prozent mit Vorzeichen, Vola Volatilitätsskala, Sharpe divergierend als Zahl, Korrelation zur Benchmark neutral nach Betrag S3), `weight_table` (Gewichte als Heatbar in Prozent über `port_keys`), `long_positions` (Gewichte als Heatbar, Stückzahl und Betrag als Zahl).
- U7 Umsetzung in zwei Schritten mit einer Abnahme am Ende: (1) `core/portfolio.py` mit U- und R-Tests, (2) Adapter, Sektion und Styling.

**Geänderte und neue Dateien:**
- neu `core/portfolio.py` (ohne DB und Dash): `common_window` (Q20b mit U1; Benchmark auf eigenen Handelstagen im Fenster), `portfolio_returns` (Matrixprodukt), `min_variance_weights`/`max_sharpe_weights` (SLSQP, Kovarianz und Mittelwerte einmal je Optimierung, Prüfung `success` und endliche Gewichte, ungerundet), `performance` (über `core.metrics`, Sharpe mit `risk_free_rate`, Korrelation zur Benchmark), `long_positions` (Logik `get_actual_invest`; ohne Kurs NaN), `future_returns` und `forecast_weight_share` (Q20c), `update_custom_weights` (Umverteilung wie `main`) und `check_custom_weights` (Toleranz 0,001).
- `core/metrics.py`: neu `portfolio_volatility(weights, daily_cov)` = √(wᵀ Σ · 252 w), Matrixform der Vola (F-10.04, Q2c).
- `core/dashboard_adapter.py`: neu `records`, `PortfolioView`, `benchmark_ticker`, `latest_prices` (`v_latest_price`), `latest_forecasts` (`v_latest_future_forecast`, Ist-Kurs nach `quote_id`), `portfolio_view` (Orchestrierung, Hinweise U5), `_portfolio_future`; Einstellungen `port_keys`, `investment`, `risk_free_rate`, `quote_id`.
- neu `dashboard/sections/portfolio.py`: Bedienelemente und ids wie `main` (`weight_filter`, `portfolio_constituents`, `weights_container`, `weights_validation_message`, `custom_weights_store`, `portfolio_checklist`, `portfolio_slider`, `portfolio_performances`, `portfolio_dropdown`), neu `portfolio_notes`; Tabellen `portfolio_performance_table`, `weight_table` (Spalten = angezeigte Typen), `long_positions`; reine Hilfen `constituents_update`, `weight_inputs`, `validation_message`; 4 Callbacks plus Zeitraumanzeige und 3 Styling-Callbacks.
- `dashboard/figures.py`: neu `portfolio_figure` (historisch durchgezogen, Zukunft gestrichelt in der Farbe des Typs, Benchmark dünn grau).
- `dashboard/components/tables.py`: Format `integer` (Stückzahl), Textspalte `TEXT` (Kursdatum).
- `dashboard/styles/table_styles.py`: `TABLE_CONFIG` für `portfolio_performance_table`, `weight_table`, `long_positions` (U6).
- `dashboard/layout.py`, `dashboard/sections/placeholders.py`: Portfolio aus dem Gerüst in das eigene Modul.
- `config/constant.json`: Spaltennamen nach U2, `port_keys.equal` entfernt.
- Tests: neu `tests/unit/test_portfolio.py`, `tests/unit/test_dashboard_portfolio_section.py`, `tests/integration/test_dashboard_portfolio.py`, `tests/regression/test_portfolio_reference.py`, eingefrorene Kopie `tests/regression/legacy/portfolio_generator.py` (Optimierer, `get_returns`, `get_actual_invest`, `_return_cleaning`, Custom-Callback aus `main` @ d9fe228); erweitert `tests/unit/test_table_styles.py`, `tests/unit/test_dashboard_figures.py`, `tests/integration/test_dashboard.py` (12 statt 5 Callbacks).
- Doku: MIGRATION_PLAN (AP 14 Entscheidungen), FUNCTION_MATRIX (F-10.01, F-11.02, F-12.07 nach U1, U3, U4), dieser Status.

**Befunde bei der Umsetzung:**
- Der Referenzlauf für `portfolio_long_position.pkl` hatte `investment` = 1800 (AMOUNT / ACTUAL_WEIGHT in allen Zeilen gleich), nicht 5000 aus `parameter.legacy.json`. Der R-Test leitet das Investment aus der Referenz ab.
- `main` zeigt die Custom-Eingaben auf 2 Stellen gerundet; nach einer Umverteilung auf drei Titel (je 0,333…) wird die Summe damit ungültig (0,99). `013` zeigt 4 Stellen.

**Abweichungen (nur Darstellung bzw. Folge von Q18a, keine neue Fachentscheidung):**
- Die Benchmark bleibt auf ihren eigenen Handelstagen im Fenster (keine Nullrenditen an Tagen, an denen nur die Bestandteile handeln); die Korrelation zur Benchmark läuft paarweise über die gemeinsamen Tage wie F-06.07.
- Die gestrichelte Zukunftslinie beginnt am letzten historischen Punkt (in `main` mit Lücke).
- Max-Sharpe bei Portfoliovola 0: Sharpe nicht definiert (I1), die Optimierung gilt als fehlgeschlagen und der Typ wird mit Hinweis ausgeblendet.

**Ersetzte Altteile (funktional, gelöscht in AP 16):** `core/portfolio_generator.py` (`get_returns`, `get_max_sharpe_weights`, `get_min_var_weights`, `get_actual_invest`, `get_portfolio_performance`, Zielfunktionen), `get_equal_weights` und Schlüssel `equal` (entfernt), Portfolio-Teil von `main:core/dashboard_adapter.py` (`:700-1026`, `_return_cleaning`), `misc/utils.get_future_returns`.

**Optimierungen:** Kovarianz und mittlere Renditen einmal je Optimierung; Portfoliorendite als Matrixprodukt. Nachweis: Gewichte gleich `main` (Toleranz 0,001, A-25), Portfoliorenditen gleich der Schleife `get_returns` (1e-12).

**Tests (2026-12-20):** `pytest` → 547 bestanden (61 neu), inkl. `slow` und `regression`.
- U (`core/portfolio.py`, Seed 14): Fenster mit verworfener erster Zeile, gekürztes Fenster mit bestimmendem Asset, NaN → 0 im Fenster, Benchmark auf eigenen Tagen, kein gemeinsamer Tag; Portfoliorendite mit fehlenden Gewichten; Min-Varianz minimal und Vola gleich `annualized_vola(R·w)`; Max-Sharpe optimal bezüglich `sharpe_ratio` mit `risk_free_rate` 0 und 0,02; ungerundete Gewichte; simuliertes `success = false` und nicht-endliche Gewichte → kein Ergebnis mit Protokoll; ein Bestandteil → Gewicht 1; Kennzahlen mit Benchmark-Zeile; Long-Positionen wie `main`, ohne Kurs NaN; Zukunft: Schritt 1 aus dem Ist-Kurs, nur nach dem Fensterende, Asset ohne Prognose trägt 0 bei, Gewichtsanteil, fehlender Ist-Kurs; Custom-Umverteilung in 8 Fällen gleich dem Callback aus `main`; Prüfung gültig/leer/ungültig.
- U (Sektion, Styling, Figur): Bestandteile folgen der globalen Auswahl, Validierungstexte wie `main`, Eingaben mit Anzeigenamen; Tabellenkonfiguration vollständig aus `constant.json`, ohne `EQUAL WEIGHTS`; Text- und Ganzzahlspalte; Figur mit gestrichelter Zukunft in gleicher Farbe und dünner Benchmark.
- I (Test-DB, Adapter und Dash): Tabellen, Linien und Benchmark-Zeile „Benchmark (<Anzeigename>)“; Zukunftslinie aus `adj_close` am `as_of_date`, Gewichtsanteil im Hinweis; ohne Zukunftslinie bei Reglerende vor dem Datenrand bzw. ohne Prognose; ältere Prognose gekennzeichnet, nur Schritte nach dem Fenster; gekürztes Fenster und Asset ohne Kurs (Zeile mit „–“); kein gemeinsamer Tag; keine Bestandteile; ungültige Custom-Summe ausgeblendet, Hinweis nur bei gewähltem Custom; tatsächliche Gewichte; fehlgeschlagene Optimierung ausgeblendet; Dash-Callbacks (Layout, Hauptcallback, leere Bestandteile A-20, Bestandteile aus der globalen Auswahl, Umverteilung beim Entfernen).
- R: `common_window` gleich `_return_cleaning`; Gewichte Min-Varianz/Max-Sharpe gegen die eingefrorene Kopie auf `data/raw/stock_returns.csv` (4GLD.DE + GAGG.MI gesamte Historie; + LYP6.DE 2024-03-01 bis 2025-12-31), Toleranz 0,001; Portfoliorendite gleich `get_returns` (1e-12); Stückzahlen, tatsächliche Gewichte und Beträge gegen `portfolio_long_position.pkl` für Max-Sharpe, Min-Varianz und Custom.

**Abnahme-Checkliste (Nutzer, Q20l):**
1. `.venv/Scripts/python.exe -m pytest` → 547 bestanden (etwa 7–11 Minuten).
2. `.venv/Scripts/python.exe app.py` → M-Prüfpunkte in der Portfolio-Sektion:
   - Bestandteile: nur Assets der globalen Auswahl, mit Anzeigenamen; ein Asset in der globalen Auswahl abwählen → verschwindet aus den Bestandteilen; wieder wählen → erscheint als Bestandteil.
   - Portfoliotypen: genau drei (MINIMUM VARIANCE, MAXIMUM SHARPE RATIO, CUSTOM WEIGHTS), kein EQUAL WEIGHTS.
   - Custom Weights: Eingaben mit Anzeigenamen; Summe 1 → „✔️ Valid Custom Weights“; Summe ≠ 1 → rote Meldung, CUSTOM WEIGHTS verschwindet aus Grafik und Tabellen, Hinweis unter der Grafik. Einen Bestandteil abwählen → sein Gewicht wird auf die übrigen verteilt, die Summe bleibt 1. Nach dem Neuladen der Seite sind die Eingaben leer (Speicher der Seite).
   - Grafik: Linien je Typ ab 1000, gestrichelte Zukunftslinie in gleicher Farbe schließt am letzten Tag an, Benchmark dünn grau als „Benchmark (<Anzeigename>)“. Hinweis „Zukunftslinie, prognostizierter Gewichtsanteil …“.
   - Regler rechts vom Datenrand wegziehen → keine gestrichelte Linie, Hinweis „Das Reglerende liegt vor dem Datenrand“.
   - Ein Asset mit kurzer Historie in die Bestandteile aufnehmen, Regler ganz links → Hinweis „Gemeinsames Fenster ab … bestimmt durch …“, Linien beginnen erst dort.
   - Alle Bestandteile abwählen → leere Grafik und leere Tabellen, kein Fehler (A-20).
   - Performance-Tabelle: Zeilen je Typ plus Benchmark-Zeile; Renditen in Prozent mit Vorzeichen, Vola in Prozent, Sharpe und Korrelation als Zahl; Benchmark-Korrelation der Benchmark-Zeile 1,00.
   - „Actual Weight“ im ersten Auswahlfeld → Gewichte etwas kleiner (Restbetrag nicht investiert), Linien und Kennzahlen ändern sich leicht.
   - Gewichtstabelle: nur die angezeigten Typen als Spalten, Balken nach Gewicht.
   - Long Positions: Typ wählbar; Spalten mit Kurs (EUR) und Kursdatum; Summe der Beträge höchstens `portfolio.investment`.
3. Optional Plausibilität (schreibgeschützt):
   ```sql
   SELECT * FROM v_latest_price;
   ```
   → Kurs und Kursdatum entsprechen den Spalten „Price (EUR)“ und „Price Date“ der Long-Positionen.
   ```sql
   SELECT a.ticker, f.as_of_date, MIN(f.target_date) AS first_target, COUNT(*) AS steps
   FROM v_latest_future_forecast f JOIN assets a USING (asset_id) GROUP BY a.ticker, f.as_of_date;
   ```
   → Assets mit `as_of_date` vor dem letzten Renditetag erscheinen im Hinweis „Ältere Prognosen“.

**Abnahme (Nutzer, 2026-12-20):** abgenommen, Checkliste geprüft, Commit `74c51f7`.

#### Nachtrag zu AP 12 und AP 14 (N1–N5) · ✅ abgenommen 2026-12-20

Anpassungswünsche des Nutzers nach der Abnahme von AP 14, vor AP 15.

**Entscheidungen (Nutzer, 2026-12-20):**
1. N1 Datenstand und Forecast im Kopf mit Uhrzeit: „Datenstand: TT.MM.JJJJ hh:mm · Forecast: TT.MM.JJJJ hh:mm“ in Ortszeit. Ändert O1 aus AP 12 (dort nur Datum).
2. N2 Custom Weights mit höchstens 3 Nachkommastellen (weniger Stellen möglich). Schrittweite der Eingabe 0,001; Eingaben mit mehr Stellen werden auf 3 Stellen gerundet gespeichert und angezeigt. Nach einer Umverteilung geht die Rundungsdifferenz auf das größte Gewicht, damit die Summe genau 1 bleibt (z. B. 6 × 1/6 → 5 × 0,167 + 0,165).
3. N3 Wiederhinzufügen eines Bestandteils: Der zuletzt gültige Stand (Summe innerhalb 0,001) dieser Zusammensetzung wird vollständig wiederhergestellt, Variante (b). Änderungen an den übrigen Gewichten während der Abwahl gehen dabei verloren. Das Entfernen mit gleichmäßiger Verteilung des Deltas bleibt wie in `main`. Ohne gespeicherten Stand starten neue Bestandteile wie bisher mit 0. Die Stände liegen im Speicher der Seite (wie U4) und sind nach dem Neuladen leer.
4. N4 Die Validierungsmeldung der Custom Weights erscheint nur, wenn CUSTOM WEIGHTS in der Typ-Checkliste oder im Auswahlfeld der Long Positions gewählt ist (gleiche Regel wie der Hinweis unter der Grafik). Die Eingabefelder bleiben sichtbar.
5. N5 (Nutzer, nach Prüfung von N1–N4) Custom Weights in Prozent: Eingabe 0–100 (z. B. 40 statt 0,4) mit „%“ neben dem Feld; Summe und Delta der Warnung in Prozent („⚠️ Actual sum of Custom Weights: 120.0% · Delta: -20.0%“), ebenso der Hinweis unter der Grafik („Summe 120.0 % statt 100 % (Toleranz 0,1 %)“). Gespeichert und gerechnet wird weiter mit Anteilen; die Umrechnung erfolgt nur in der Sektion. Die Genauigkeit aus N2 (3 Nachkommastellen des Anteils) entspricht einer Nachkommastelle in Prozent (Schrittweite 0,1); die Toleranz 0,001 entspricht 0,1 %.

**Geänderte Dateien:**
- `core/dashboard_adapter.py`: `local_date` → `local_datetime` (Format `TT.MM.JJJJ hh:mm`, N1).
- `dashboard/sections/header.py`: Docstring (N1).
- `core/portfolio.py`: neu `WEIGHT_DECIMALS`, `round_weights` (N2), `composition_key`, `next_custom_weights` (N3); `update_custom_weights` unverändert (Umverteilung wie `main`).
- `dashboard/sections/portfolio.py`: Eingabe in Prozent mit Schrittweite 0,1 (N2, N5; `to_percent`, `from_percent`, `PERCENT_DECIMALS`), Warnung in Prozent (N5); neuer Speicher `custom_weights_history`, Callback über `next_custom_weights` (N3); Validierungsmeldung abhängig von Typ-Checkliste und Long-Positions-Auswahl (N4).
- `core/dashboard_adapter.py`: Hinweis zur ungültigen Custom-Summe in Prozent (N5).
- Tests: `tests/unit/test_portfolio.py` (Rundung mit fester Summe, Eingaben ohne erzwungene Summe, Wiederherstellen über mehrere Schritte, Variante (b) nach Zwischenänderung, ungültige Stände nicht gespeichert), `tests/unit/test_dashboard_portfolio_section.py` (Umrechnung Prozent/Anteil, Eingabe 0–100 mit einer Stelle, Warnung in Prozent, Meldung nur bei Custom), `tests/unit/test_dashboard_adapter.py` (Uhrzeit in Ortszeit, Zeitzone EST5EDT), `tests/integration/test_dashboard.py` (Umbenennung), `tests/integration/test_dashboard_portfolio.py` (Speicher `custom_weights_history`, Eingaben in Prozent, Wiederherstellen im Callback, Meldung je Auswahl, Hinweis in Prozent).
- Doku: MIGRATION_PLAN (AP 12 O1, AP 14 Nachtrag), FUNCTION_MATRIX (F-11.05, F-12.16), dieser Status.

**Tests (2026-12-20):** `pytest` → 555 bestanden (8 neu), inkl. `slow` und `regression`; der Vergleich der Umverteilung mit dem Callback aus `main` ist unverändert grün.

**Abnahme-Checkliste (Nutzer, Q20l):**
1. `.venv/Scripts/python.exe -m pytest` → 555 bestanden.
2. `.venv/Scripts/python.exe app.py` → M-Prüfpunkte:
   - Kopf: „Datenstand: TT.MM.JJJJ hh:mm · Forecast: TT.MM.JJJJ hh:mm“; die Uhrzeit entspricht dem Ende des letzten erfolgreichen Laufs in Ortszeit.
   - Custom Weights in Prozent mit „%“ neben dem Feld: 40 und 12,5 lassen sich ohne Markierung eingeben; 12,345 wird nach Enter bzw. Verlassen des Feldes als 12,3 angezeigt.
   - Ungültige Summe (z. B. 70 + 50) mit gewähltem CUSTOM WEIGHTS → „⚠️ Actual sum of Custom Weights: 120.0% · Delta: -20.0%“; Hinweis unter der Grafik „Summe 120.0 % statt 100 %“.
   - Bei sechs Bestandteilen mit gültiger Summe einen entfernen und danach weitere, bis die Gewichte ungleichmäßige Werte haben: Die Summe bleibt gültig („✔️ Valid Custom Weights“, wenn CUSTOM WEIGHTS gewählt ist).
   - Gewichte z. B. 50 · 30 · 20 eingeben → den dritten Bestandteil abwählen (60 · 40) → wieder hinzufügen → 50 · 30 · 20. Das gilt auch, wenn die beiden übrigen Gewichte in der Zwischenzeit geändert wurden.
   - CUSTOM WEIGHTS weder in der Typ-Checkliste noch bei den Long Positions gewählt → keine Validierungsmeldung, auch bei ungültiger Summe; CUSTOM WEIGHTS in einem der beiden gewählt → Meldung erscheint.

**Abnahme (Nutzer, 2026-12-20):** Nachtrag N1–N5 abgenommen, Checkliste geprüft.

#### Nachtrag N6 und N7 · ✅ abgenommen 2026-12-20 (Commit `5d40b0c`)

**Entscheidung (Nutzer, 2026-12-20):** N6 Alle Gewichte in „Weight store for selected portfolios“ (`weight_table`) und „Long Positions“ (`long_positions`, Optimal und Actual Weight) werden mit einer Nachkommastelle in Prozent angezeigt (z. B. 33.3%). Nur Anzeige; gerechnet wird weiter ungerundet (Q20d). Die übrigen Prozentspalten (Volatilität in den Performance-Tabellen) bleiben bei zwei Stellen.

**Entscheidung (Nutzer, 2026-12-20):** N7 Custom Weights werden in Prozent mit höchstens einer Nachkommastelle eingegeben (N2/N5). Gleiche Gewichte mit einer Nachkommastelle sollen für alle Portfoliotypen genau gleiche Kennzahlen ergeben. **Befund:** Bisher rechneten Min-Varianz und Max-Sharpe mit den ungerundeten Gewichten des Optimierers (Q20d (d), A-25: Rundung nur in der Anzeige), Custom mit den eingegebenen 0,1-%-Werten. Daher wichen die Kennzahlen bei gleich angezeigten Gewichten leicht ab. **Umsetzung:** Die optimierten Gewichte werden vor jeder Verwendung (Portfoliorendite, Kennzahlen, Long-Positionen, tatsächliche Gewichte, Zukunftslinie, Gewichtstabelle) auf 0,1 % gerundet: negative SLSQP-Reste auf 0, auf Summe 1 normiert, Rundungsdifferenz auf das größte Gewicht wie bei den Custom Weights (N2). Die Optimierer liefern weiter ungerundete Gewichte; der R-Vergleich mit `main` prüft diese unverändert. Folge: Die optimierten Portfolios weichen je Gewicht um höchstens 0,05 Prozentpunkte vom exakten Optimum ab. Das ändert Q20d (d) für die optimierten Gewichte.

**Geänderte Dateien:**
- `dashboard/components/tables.py`: neues Format `percent_1` (Prozent, eine Nachkommastelle, fehlende Werte „–“).
- `dashboard/styles/table_styles.py`: `weight_table` (alle Typen) und `long_positions` (Optimal Weight, Actual Weight) mit `percent_1`.
- `core/portfolio.py`: neu `rounded_portfolio_weights` (N7).
- `core/dashboard_adapter.py`: optimierte Gewichte über `rounded_portfolio_weights` (N7).
- Tests: `tests/unit/test_table_styles.py` (Format `.1%`, Gewichtsspalten beider Tabellen mit `percent_1`); `tests/unit/test_portfolio.py` (Rundung mit Summe 1 und Abstand ≤ 0,001 zum Optimum, Abschneiden negativer Reste, gleiche Gewichte → identische Kennzahlen); `tests/integration/test_dashboard_portfolio.py` (Custom mit den angezeigten Min-Varianz-Gewichten → identische Kennzahlen; Gegenprobe ohne Rundung schlägt fehl).
- Doku: MIGRATION_PLAN (AP 14 Nachtrag), FUNCTION_MATRIX (F-10.03, F-10.04, F-12.08, A-25), dieser Status.

**Tests (2026-12-20):** `pytest` → 560 bestanden (5 neu), inkl. `slow` und `regression`.

**Abnahme-Checkliste (Nutzer, Q20l):**
1. `.venv/Scripts/python.exe -m pytest` → 560 bestanden.
2. `.venv/Scripts/python.exe app.py` → In „Weight store for selected portfolios“ und „Long Positions“ erscheinen alle Gewichte mit einer Nachkommastelle (z. B. 33.3%); Balken unverändert; Kurs, Betrag und Stückzahl unverändert; Volatilität in der Performance-Tabelle weiter mit zwei Stellen.
3. N7: MINIMUM VARIANCE und CUSTOM WEIGHTS einblenden, die angezeigten Min-Varianz-Gewichte aus der Gewichtstabelle als Custom Weights eingeben → beide Zeilen der Performance-Tabelle identisch, Linien deckungsgleich, Long-Positionen beider Typen gleich. Ebenso mit MAXIMUM SHARPE RATIO.

**Abnahme (Nutzer, 2026-12-20):** Nachtrag N6 und N7 abgenommen, Checkliste geprüft, Commit `5d40b0c`.

**Nächster Schritt:** AP 15 (siehe unten).

### AP 15 – Technical und Backtesting · ✅ abgenommen 2026-12-21 (Commit `4857641`)

Vorbereitet nach Abschnitt 1 (Liste ab Phase 5): MIGRATION_PLAN Kap. 0, 1, 5 (AP 15 mit Zusatz aus AP 11b), 6; FUNCTION_MATRIX F-12.09–F-12.14, F-08.04, F-08.05, A-02, A-07, A-14, A-21; PROJECT_ANALYSIS Q4/Q4c, Q5c-Nachtrag, Q7/Q7b/Q7c, Q10, Q11, Q17f, Q18d, Q19e, Q19i, Q20i; Quellcode `core/dashboard_adapter.py`, `core/strategy.py`, `core/metrics.py`, `dashboard/`, `sql/dashboard/`; Altlogik `main:core/dashboard_adapter.py:253-551, 609-677`.

**Befunde:**
- Views werden nur bei `reset-schema` neu angelegt (`CREATE VIEW IF NOT EXISTS`); neue Views entstehen beim nächsten Pipeline-Lauf. Deshalb wird keine bestehende View geändert.
- `v_forecast_backtest` liefert `adj_close` und `close`, nicht die Zielspalte der Konfiguration.
- Jeder Forecast-Lauf mit neuen Daten erzeugt eine eigene Prognose über `prediction_days` Schritte; die Prognosen überlappen sich (in `main` eine Prognose je Modell).
- F-12.09/Q7b (nur aktives Modell) und der AP-11b-Nachtrag (Auswahl aller Modelle) ergänzen sich: Holdout mit Auswahl aller Bewertungsversionen, Out-of-Sample mit den Prognosen des jeweils aktiven Modells (nur das aktive Full-Fit-Modell schreibt `future`-Prognosen).

**Entscheidungen bei der Vorbereitung (Nutzer, 2026-12-21: alle Empfehlungen übernommen):**
1. V1 Technical-Asset (`tick_dropdown_analysis`) aus der globalen Auswahl ohne Benchmark; ein gewähltes Asset bleibt, solange es in der Auswahl steht, sonst das erste; leere Auswahl → leere Grafiken mit Hinweis.
2. V2 Kursgrafik: Kurs nach `quote_id` mit `sma_opt_short/long`, Legende „SMA n Days“ aus `ma_strategy`; Gesamt- und ann. Rendite im Titel aus `daily_returns` im Reglerzeitraum über `core.metrics` (wie Market; in `main` ohne die Rendite des ersten Tages); ohne MA-Ergebnis nur Kurs mit Hinweis (A-07).
3. V3 MA-Strategie: `core.strategy.backtest` über die gesamte Historie, Kumulierung ab 1 wie `main`, nur auf den Reglerzeitraum zugeschnitten; Position gestrichelt auf zweiter Achse; Titel „Trading strategy with out-performance of +x.x % (optimization period a → b)“ (Prozent statt Rohzahl).
4. V4 Histogramm: Tagesrenditen über die gesamte Historie, unabhängig vom Regler.
5. V5 Fundamentaldaten: `fundamentals` (EUR, `period = 'FY'`), Checkliste aus `constant.json`, gruppierte Balken je Berichtsdatum; ohne Daten bzw. NULL-Werte (kein Wechselkurs) mit Hinweis.
6. V6 Stock-Infos: neue View `v_latest_stock_info`, Checkliste aus `data.stock_infos`, gruppierte Balken über die Assets der Auswahl, Stichtag im Hover, fehlender Wert ohne Balken (A-02).
7. V7 Backtesting-Asset (`tick_dropdown_models`): globale Auswahl ohne Benchmark, nur Assets mit Bewertungsversionen oder Prognosen; sonst Hinweis.
8. V8 Holdout: Mehrfachauswahl `checklist_models` mit allen Bewertungsversionen (neueste zuerst, ★ aktives Modell, RMSE in der Beschriftung), vorbelegt mit der Version des aktiven Modells (ohne aktives Modell die neueste); Grafik Ist (Zielspalte) gegen Prognose; `validation_table` je gewählter Version, Parameter (`definition`) als Tooltip.
9. V9 Out-of-Sample: Mehrfachauswahl `forecast_runs` der Prognoseläufe, vorbelegt mit dem neuesten Lauf mit Ist-Kursen (sonst dem neuesten); Grafik mit Ist-Kurs ab dem frühesten gewählten `as_of_date`, Schritte mit Ist am h-ten Handelstag (A-18), spätere am `target_date`; `forecast_backtest_table` mit RMSE/MAE/MAPE je Lauf über `forecast_errors` (nicht gespeichert, Q7c) und Horizont (Q19i).
10. V10 Ist-Spalte nach der Zielspalte der Konfiguration im Adapter (Abfrage `v_forecast_backtest` ⋈ `model_versions` ⋈ `model_configs`); bestehende Views unverändert.
11. V11 Spaltennamen in `constant.json["dashboard"]`; RMSE/MAE als Zahl, MAPE in Prozent, n als ganze Zahl; keine Farbskala (wie `main`).
12. V12 Module `dashboard/sections/technical.py` und `backtesting.py`; `dashboard/sections/placeholders.py` entfernt (in AP 12 entstanden, kein Altcode). Titel englisch wie `main`, Hinweise deutsch wie AP 14.
13. V13 Zwei Schritte (Technical, Backtesting), eine Abnahme.

**Geänderte und neue Dateien:**
- neu `sql/dashboard/08_v_latest_stock_info.sql` (neuester Wert je Asset und Kennzahl mit `as_of_date`, V6).
- `core/dashboard_adapter.py`: neu `TechnicalView`, `HoldoutView`, `ForecastBacktestView`; Technical: `_prices` (Kurse und `sma_opt_*` je Asset gecacht), `ma_strategy`, `technical_view`, `fundamentals_view`, `stock_infos_view`; Backtesting: `backtest_tickers`, `model_evaluations`, `model_options`, `holdout_view`, `_forecast_runs` (Zielspalte, V10), `forecast_run_options`, `forecast_backtest_view`; Einstellungen `fundamental_measures`, `stock_info_measures`, `prediction_days`.
- `dashboard/figures.py`: neu `quote_ma_figure`, `ma_strategy_figure`, `return_histogram`, `fundamentals_figure`, `stock_infos_figure`, `holdout_figure`, `forecast_backtest_figure`.
- neu `dashboard/sections/technical.py` (Auswahlhilfe `asset_dropdown_update`, 4 Callbacks plus Zeitraumanzeige), `dashboard/sections/backtesting.py` (4 Callbacks); `dashboard/layout.py` bindet beide ein; gelöscht `dashboard/sections/placeholders.py`.
- `dashboard/styles/table_styles.py`: `TABLE_CONFIG` für `validation_table` und `forecast_backtest_table` (V11).
- `config/constant.json`: Spaltennamen `model`, `config`, `origin`, `active`, `trained_at`, `data_end`, `horizon`, `eval_window`, `n_obs`, `rmse`, `mae`, `mape`, `forecast_date`.
- Tests: neu `tests/unit/test_dashboard_technical_section.py`, `tests/integration/test_dashboard_technical.py`, `tests/integration/test_dashboard_backtesting.py`; angepasst `tests/integration/test_dashboard.py` (20 statt 12 Callbacks).
- Doku: MIGRATION_PLAN (AP 15 Entscheidungen, View-Tabelle Kap. 2), FUNCTION_MATRIX (F-12.09, F-12.13, F-12.14), dieser Status.

**Ersetzte Altteile (funktional, gelöscht in AP 16):** Technical- und Backtesting-Teil von `main:core/dashboard_adapter.py` (`_stock_section`, `_model_section`, `_register_callbacks_analysis` ohne Market, `_register_callbacks_backtesting`; Eingaben `moving_avg`, `opt_moving_avg`, `fundamentals`, `stock_infos`, `model_backtest`, `model_validation`, `models`), `misc/utils.create_in_pred_fig`/`plot_to_image` (Darstellung jetzt interaktiv, F-08.04). Im AP entfernt: `dashboard/sections/placeholders.py`. Ende der Einschränkung aus Regel 6: alle Sektionen vollständig.

**Optimierungen:** keine (wie Steckbrief).

**Tests (2026-12-21):** `pytest` → 591 bestanden (31 neu), inkl. `slow` und `regression`.
- U (Sektion, Figuren): Asset-Auswahl behält das gewählte Asset bzw. nimmt das erste; Kursgrafik mit SMA-Legende und Renditen im Titel, ohne MA-Ergebnis nur Kurs; Strategie-Figur mit zweiter Achse und Titel mit Optimierungszeitraum, ohne Ergebnis Hinweis; Histogramm; Fundamentaldaten gruppiert bzw. Hinweis; Stock-Infos mit Stichtag im Hover; Holdout- und Out-of-Sample-Figur.
- I Technical (Test-DB, Seed 15): Strategie über die gesamte Historie, nur zugeschnitten, gleich `backtest` + `cumulate_returns(start=1)` (Q20i); Kurs nach `quote_id` mit `sma_opt_*`; Titelrenditen gleich `core.metrics` auf `daily_returns` im Zeitraum (1e-12); Histogramm unabhängig vom Regler; Asset ohne MA-Ergebnis; Fundamentaldaten nur FY, Reihenfolge der Checkliste, NULL mit Hinweis, Asset ohne Daten; `v_latest_stock_info` neuester Wert je Asset und Kennzahl; Stock-Infos ohne Benchmark, fehlender Wert ohne Zeile; Dash-Callbacks.
- I Backtesting (synthetische Konfigurationen, Versionen, Prognosen): nur Assets mit Modellen; alle Bewertungsversionen ohne Full-Fit, neueste zuerst, Vorbelegung aktives Modell bzw. neueste; Ist je Zielspalte (`adj_close`/`close`), Kennzahlen und Tooltip je Version; Version ohne Kennzahlen; Läufe neueste zuerst, Vorbelegung neuester Lauf mit Ist-Kursen; h-ter Handelstag bei fehlendem Handelstag (A-18), Ist nach Zielspalte `close` (V10), RMSE/MAE/MAPE gleich `forecast_errors` (1e-12); Lauf ohne Ist-Kurse mit Hinweis; abweichender Horizont gekennzeichnet (Q19i); Dash-Callbacks einschließlich Auswahl ohne Modell-Assets.
- R: Strategie gegen `main` unverändert durch `tests/regression/test_strategy_reference.py` (AP 09) belegt.

**Abnahme-Checkliste (Nutzer, Q20l):**
1. `.venv/Scripts/python.exe -m pytest` → 591 bestanden (etwa 8–11 Minuten).
2. `.venv/Scripts/python.exe run_pipeline.py` → Lauf `success` (legt die View `v_latest_stock_info` an).
3. Prüfabfrage (schreibgeschützt):
   ```sql
   SELECT ticker, measure, as_of_date, ROUND(value, 2) AS value FROM v_latest_stock_info ORDER BY ticker, measure;
   ```
   → je Asset und Kennzahl genau eine Zeile mit dem neuesten Stichtag (Benchmark enthalten, im Dashboard ausgeblendet).
4. Laufende Instanz von `app.py` beenden (`netstat -ano | findstr :8050`), dann `.venv/Scripts/python.exe app.py` → M-Prüfpunkte:
   - **Technical:** Auswahlfeld mit den Assets der globalen Auswahl (ohne `IWDA.L`); Asset wechseln → alle Grafiken folgen; ein Asset in der globalen Auswahl abwählen → verschwindet aus dem Auswahlfeld.
   - Kursgrafik: Kurs und zwei SMA-Linien „SMA n Days“ (Fenster wie `SELECT * FROM ma_strategy`); Titel mit ann. und Gesamtrendite für den Reglerzeitraum; Regler verschieben → Titel und Ausschnitt ändern sich.
   - MA-Strategie: Markt- und Strategierendite, Position gestrichelt (±1, linke Achse); Titel „… out-performance of +x.x% (optimization period … → …)“; nach Verschieben des Reglers beginnen die Linien nicht bei 1 (über die gesamte Historie berechnet, Q20i).
   - Histogramm: ändert sich beim Verschieben des Reglers nicht.
   - Fundamentals: Checkliste mit den 9 Kennzahlen, Balken je Berichtsjahr in EUR; ein ETF oder Asset ohne FMP-Daten → „Keine Fundamentaldaten für …“.
   - Stock Infos: `trailingPE`/`forwardPE` als gruppierte Balken über die Assets der Auswahl; Hover zeigt „As of“.
   - **Backtesting:** Auswahlfeld nur mit Assets, die Modelle haben (`forecast_flag`); Modellauswahl mit allen Bewertungsversionen, die Version des aktiven Modells mit ★ vorbelegt; weitere Versionen hinzufügen → zusätzliche Linien und Tabellenzeilen; Tooltip der Spalte „Model“ zeigt die Parameter.
   - Out-of-Sample: Prognoseläufe wählbar, vorbelegt der neueste mit Ist-Kursen; Tabelle mit Horizont und RMSE/MAE/MAPE (bei einem Lauf ohne Ist-Kurse n = 0, Kennzahlen „–“ und Hinweis „Noch keine Ist-Kurse …“).
5. Optional Plausibilität (schreibgeschützt):
   ```sql
   SELECT a.ticker, v.version_id, v.config_name, v.origin, v.rmse, v.is_selected
   FROM v_model_evaluations v JOIN assets a USING (asset_id) ORDER BY a.ticker, v.trained_at DESC;
   ```
   → entspricht den Optionen der Modellauswahl (RMSE, ★ bei `is_selected = 1`).

#### Nachtrag W1–W4 und Korrektur FutureWarning · ✅ abgenommen 2026-12-21 (Commit `4857641`)

Anpassungswünsche des Nutzers nach der Prüfung von AP 15 (2026-12-21).

**Entscheidungen (Nutzer, 2026-12-21):**
1. W1 Kennzahlen und Datum aus den Titeln der Kursgrafik („Optimal Moving Averages – <Asset>“) und der Strategiegrafik („Trading Strategy – <Asset>“) entfernt; der Zeitraum steht in der Zeitraumbox. Die Kennzahlen stehen in einer Kennzahlenleiste (Kacheln) über der jeweiligen Grafik: Kursgrafik „Annualized mean return“ und „Total return“ (Reglerzeitraum); Strategiegrafik „Outperformance“, „Strategy return“ und „Market return“ aus `ma_strategy` mit Unterzeile „Optimierungszeitraum TT.MM.JJJJ – TT.MM.JJJJ (unabhängig vom Regler)“ (Q20i, Variante A des Vorschlags). Werte in Prozent mit Vorzeichen, Richtung zusätzlich als ▲/▼ in Grün/Rot, fehlende Werte „–“.
2. W2 Die Strategiegrafik zeigt denselben Zeitraum wie die Kursgrafik (gemeinsamer x-Bereich = Kurstage im Reglerzeitraum), nicht erst ab der Verfügbarkeit beider SMAs.
3. W3 Vor dem Strategiestart zeigt „Market Returns“ den Kurs relativ zum Tag vor der ersten Strategierendite (Kurs / Kurs(d0), dort genau 1; Nutzerwahl „normierte Marktlinie“ statt Kurs in EUR auf eigener Achse). Ab dem Start sind alle Werte unverändert wie `main` (R-Test AP 09); Position und Strategielinie beginnen am Strategiestart. Liegt der Start im Reglerzeitraum, erscheint der Hinweis „Strategie ab … verfügbar (SMA n erst ab dann definiert) …“.
4. W4 Das Rendite-Histogramm folgt dem Zeitraumregler (ändert V4; F-12.12 Art „Anpassen“).

**Korrektur FutureWarning (Befund des Nutzers):** `DashboardAdapter._forecast_runs` warf „Setting an item of incompatible dtype is deprecated“, wenn ein Asset noch keinen Prognoseschritt mit Ist-Kurs hat: `v_forecast_backtest` liefert dann keine Zeile, die Ist-Spalten sind nach dem Join `object` (nur None). Behoben durch explizite Umwandlung nach float vor der Zuweisung. Test: Asset ganz ohne Ist-Kurse mit FutureWarning als Fehler; Gegenprobe ohne Korrektur schlägt fehl.

**Geänderte Dateien:**
- neu `dashboard/components/kpis.py` (Kacheln `kpi_tile`, Zeile `kpi_row`, `signed_percent`, `direction_marker`).
- `core/dashboard_adapter.py`: `TechnicalView` um `strategy_start`, `strategy_return`, `market_return`; neue reine Funktion `strategy_frame` (W2, W3); `ma_strategy` liest `strategy_return`/`market_return`; Histogramm-Renditen im Reglerzeitraum (W4); Hinweis zum Strategiestart; Umwandlung nach float in `_forecast_runs`.
- `dashboard/figures.py`: `quote_ma_figure(view, label)` und `ma_strategy_figure(view, label)` mit Titel ohne Kennzahlen und Datum, gemeinsamer x-Bereich (`_period_range`).
- `dashboard/sections/technical.py`: Kennzahlenleisten `quote_kpis` und `strategy_kpis` (Ausgaben `quote_kpis`, `strategy_kpis` im Grafik-Callback; Zahl der Callbacks unverändert 20).
- Tests: `tests/unit/test_dashboard_technical_section.py` (Titel, x-Bereich, Kurs vor dem Start, Kacheln mit Vorzeichen, Markierung und Unterzeile, fehlende Werte), `tests/integration/test_dashboard_technical.py` (Strategie auf allen Kurstagen, Normierung vor dem Start mit 1 am Tag d0, Werte ab dem Start unverändert, Hinweis zum Strategiestart, Histogramm im Zeitraum, Kennzahlen aus `ma_strategy`, Dash-Callback mit Kennzahlenleisten), `tests/integration/test_dashboard_backtesting.py` (FutureWarning).
- Doku: MIGRATION_PLAN (AP 15 Nachtrag), FUNCTION_MATRIX (F-12.10–F-12.12), dieser Status.

**Tests (2026-12-21):** `pytest` → 596 bestanden, inkl. `slow` und `regression`.

**Abnahme-Checkliste (Nutzer, Q20l):**
1. `.venv/Scripts/python.exe -m pytest` → 596 bestanden.
2. Laufende Instanz von `app.py` beenden, `.venv/Scripts/python.exe app.py` → M-Prüfpunkte in Technical:
   - Titel „Optimal Moving Averages – <Asset>“ und „Trading Strategy – <Asset>“ ohne Kennzahlen und Datum.
   - Über der Kursgrafik zwei Kacheln „Annualized mean return“ und „Total return“; Regler verschieben → Werte ändern sich.
   - Über der Strategiegrafik drei Kacheln „Outperformance“, „Strategy return“, „Market return“ mit Unterzeile „Optimierungszeitraum … (unabhängig vom Regler)“; Regler verschieben → Werte bleiben gleich. Werte entsprechen `SELECT outperformance, strategy_return, market_return FROM ma_strategy` (in Prozent).
   - Regler ganz nach links: Beide Grafiken beginnen am selben Tag; in der Strategiegrafik verläuft „Market Returns“ schon vor dem Strategiestart (Kursverlauf, am Strategiestart bei 1), Strategie und Position beginnen erst dort; Hinweis „Strategie ab … verfügbar …“ unter der Grafik.
   - Histogramm ändert sich beim Verschieben des Reglers.
3. Backtesting mit einem Asset, dessen Prognosen noch keine Ist-Kurse haben (z. B. direkt nach dem ersten Forecast-Lauf) → keine FutureWarning mehr im Terminal.

**Abnahme (Nutzer, 2026-12-21):** AP 15 einschließlich Nachtrag W1–W4 abgenommen, Commit `4857641`.

**Nächster Schritt:** AP 16 (siehe unten).

### AP 16 – Altcode-Bereinigung · ✅ abgenommen 2026-12-22 (Commit `8774c78`)

Vorbereitet nach Abschnitt 1 (Liste ab Phase 5): MIGRATION_PLAN Kap. 5 (AP 16), 6.3; FUNCTION_MATRIX Kap. 4, F-02.03, F-04.04, F-07.11, F-08.06, F-09.11, F-10.09, F-11.06, F-X.07, F-X.09; die Abschnitte „Ersetzte Altteile“ aller APs in diesem Status; Abhängigkeitsprüfung per `git grep` und AST über alle versionierten `.py`-Dateien.

**Befunde (Abhängigkeitsprüfung, verifiziert):**
- Kein Modul des neuen Codes importiert Altmodule. Ausnahme war `core/finance_adapter.py`: Es brauchte aus `misc/utils.py` nur `get_last_business_day`.
- Kein Test importiert Altcode. Die eingefrorenen Kopien in `tests/regression/legacy/` haben keine Abhängigkeit auf Projektmodule und bleiben erhalten (Kap. 6.3).
- Die `.pkl`-Referenzdateien in `data/` und `features/` enthalten nur pandas- und numpy-Objekte (per `pickletools` geprüft). Das Löschen der Altmodule macht sie also nicht unlesbar.
- `matplotlib` nutzte nur der Altteil von `misc/utils.py`. `alpha_vantage` und `bs4` waren ungenutzte Importe in `core/finance_adapter.py`, `pmdarima` gehörte zu `ArimaModel` in `core/legacy_models.py` und `mttkinter` zu `ForecastModeling.py`. `tensorflow` wird nicht direkt importiert, ist aber das Keras-Backend und bleibt.
- `db/connections.py` wurde nirgends importiert. `core/asset_adapter.py` gab es auf `013` nicht mehr (AP 03).
- Alle vier Einstiegspunkte rufen `setup_logging()` selbst in `main()` auf. Der Import-Nebeneffekt in `core/logging_config.py` ist damit überflüssig.
- `model_versions.evaluation_log_path` wird nirgends befüllt (offen seit AP 11b, N7), steht aber im Schema, im Repository und in zwei Tests.
- Die Notebooks unter `notebooks/` sind nicht versioniert und importieren keinen gelöschten Projektcode. `arima_analysis.ipynb` nutzt `pmdarima` und `matplotlib`.
- Verbleibende Nennungen der Altmodule sind Herkunftsangaben in Docstrings (`main:…`) und bleiben.

**Entscheidungen bei der Vorbereitung (Nutzer, 2026-12-21: X1–X5 übernommen):**
1. X1 `model_versions.evaluation_log_path` bleibt als ungenutzte Spalte, mit Kommentar in der DDL. Kein Migrationsschritt (Q20n), keine Änderung für bestehende Datenbanken.
2. X2 `db/connections.py` (ungenutzt) wird mitgelöscht.
3. X3 Neuer Test `tests/unit/test_no_legacy_code.py` sichert die Bereinigung dauerhaft ab.
4. X4 Der Nutzer deinstalliert die entfernten Pakete in `.venv` und führt danach die Tests aus. `matplotlib` darf für die Notebooks installiert bleiben. Korrektur 2026-12-22: `beautifulsoup4` bleibt installiert, weil `yfinance` es braucht.
5. X5 `MIGRATION_REPORT.md` als Gerüst mit den belegten Fakten; Abschluss in Phase 9.

**Gelöschte Dateien:**
- Altskripte: `GetAndProcessData.py`, `DataAnalysis.py`, `ForecastModeling.py`, `PortfolioConstruction.py`, `RunPipeline.py`, `Visualization.py`.
- `core/file_adapter.py`, `core/portfolio_generator.py`, `core/legacy_models.py` (`OneStepLSTM` alt, `MultiStepLSTM`, `ArimaModel`, `DummyModel`, altes Tuning), `core/legacy_base_model.py`.
- `dashboard/callbacks.py`, `dashboard/layout_data.py`, `db/connections.py`.
- `scripts/` (nur leere `__init__.py` in `scripts/`, `scripts/ingest/`, `scripts/process/`).

**Geänderte und neue Dateien:**
- `misc/utils.py`: nur noch `get_last_business_day`. Entfernt sind alle Altfunktionen (`calculate_returns`, `calc_*`, `cumulate_returns`, `rename_*`, `harmonize_tickers`, `ts_train_test_split`, `get_business_day`, `get_best_modelid`, `get_latest_modelid`, `get_future_returns`, `get_log_path`, `create_in_pred_fig`, `plot_to_image`, `get_list_intersection`, `read_json`; Konfiguration läuft über `config/settings.py`) und der `matplotlib`-Import.
- `core/finance_adapter.py`: Modul-Docstring; entfernt sind `get_last_quote` (F-02.03), `get_company_name`, `_quote_converter`, `_fundamental_converter`, `fx_config`/`read_json` und die Importe `alpha_vantage`/`bs4`. Unverändert bleiben `get_trade_data`, `get_fx_history`, `get_stock_infos`, `get_fundamental`, `has_fmp_api_key`, `mask_secret`, `_establish_fmb_connection`, `_download_data`.
- `core/logging_config.py`: kein `setup_logging()` mehr beim Import (F-X.07).
- `requirements.txt`: `alpha_vantage`, `beautifulsoup4`, `pmdarima`, `mttkinter` und `matplotlib` entfernt; Kommentar zu `tensorflow` als Keras-Backend. `requirements-dev.txt` unverändert.
- `sql/schema/12_model_versions.sql`: Kommentar „ungenutzt seit AP 16“ an `evaluation_log_path` (X1). Er wirkt nur bei neu angelegten Datenbanken, bestehende bleiben unverändert.
- neu `tests/unit/test_no_legacy_code.py` (X3).
- neu `MIGRATION_REPORT.md` (Gerüst, X5).
- Doku: MIGRATION_PLAN (Kap. 1.2, AP 16 Entscheidungen, Kap. 6.3), FUNCTION_MATRIX (F-X.09, Kap. 4 mit Stand nach AP 16, `db/connections.py`, entfernte Pakete), dieser Status (außerdem AP 15 als abgenommen markiert).

**Ersetzte Altteile:** alle Altteile mit Verbleib „ersetzt“ oder „entfällt“ aus FUNCTION_MATRIX Kap. 4 sind gelöscht. Damit sind F-02.03, F-04.04, F-07.11, F-08.06, F-09.11, F-10.09, F-11.06 und F-X.09 umgesetzt.

**Optimierungen:** keine.

**Tests (2026-12-21):** `pytest` → 614 bestanden (18 neu), auch mit `-W error::FutureWarning`, inkl. `slow` und `regression`.
- U `test_no_legacy_code.py` (18): Jede gelöschte Datei fehlt. Ein AST-Scan aller Projektdateien außer `.venv`, Daten, Notebooks und `tests/regression/legacy/` findet keinen Import der gelöschten Module und keinen Import von `alpha_vantage`, `bs4`, `pmdarima`, `mttkinter`, `matplotlib`. Der Scan erfasst die Kernmodule. `misc/utils.py` enthält nur `get_last_business_day`. Ein Neuladen von `core.logging_config` ändert Handler und Level des Root-Loggers nicht, erst `setup_logging()` setzt INFO.
- Gegenprobe: Ein vorübergehend eingefügtes `import pmdarima` in `misc/schema_utils.py` lässt den Scan fehlschlagen (danach wiederhergestellt).
- Alle übrigen Tests sind unverändert grün, insbesondere `tests/unit/test_raw_prices.py` (nutzt `finance_adapter.get_last_business_day`) und die R-Tests gegen die eingefrorenen Kopien.

**Abnahme-Checkliste (Nutzer, Q20l):**
1. Entfernte Pakete in `.venv` deinstallieren (X4):
   ```
   .venv/Scripts/python.exe -m pip uninstall -y alpha_vantage pmdarima mttkinter
   ```
   `beautifulsoup4` **nicht** deinstallieren (Korrektur 2026-12-22, siehe Befund bei der Abnahme). Danach `.venv/Scripts/python.exe -m pip check` → „No broken requirements found.“
   `matplotlib` darf bleiben (Notebooks). Wer `notebooks/arima_analysis.ipynb` weiter nutzen will, lässt auch `pmdarima` installiert; die Anwendung braucht es nicht.
2. `.venv/Scripts/python.exe -m pytest` → 614 bestanden (etwa 8–11 Minuten), danach `git status` → keine neuen Dateien außer den hier genannten.
3. `.venv/Scripts/python.exe run_pipeline.py` → Lauf `success`, Log-Ausgaben wie bisher in der Konsole (Logging kommt jetzt nur aus `main()`).
4. `.venv/Scripts/python.exe run_forecast_pipeline.py` → Lauf `success`.
5. Laufende Instanz von `app.py` beenden (`netstat -ano | findstr :8050`), dann `.venv/Scripts/python.exe app.py` → alle vier Sektionen (Market, Portfolio, Technical, Backtesting) laden ohne Fehler im Terminal.
6. Optional `.venv/Scripts/python.exe run_maintenance.py --help` → Unterbefehle wie bisher.

**Befund bei der Abnahme (Nutzer, 2026-12-22):** Nach der Deinstallation laut ursprünglicher Checkliste brach `run_pipeline.py` mit `ModuleNotFoundError: No module named 'bs4'` ab. Ursache: `yfinance` 0.2.61 hängt selbst von `beautifulsoup4>=4.11.1` ab (`Requires-Dist` in den Paketmetadaten). Der Projektcode importiert `bs4` nicht; der Eintrag in `requirements.txt` war trotzdem der einzige Hinweis auf das Paket, und die Checkliste hätte es nicht zur Deinstallation nennen dürfen. Behoben durch die Neuinstallation von `beautifulsoup4==4.12.3` in `.venv`; `pip check` meldet danach keine fehlenden Abhängigkeiten, der Import von `yfinance` und `core.finance_adapter` funktioniert. `requirements.txt` bleibt ohne den Eintrag, weil es nur direkte Abhängigkeiten führt (Q20h) und `pip install -r requirements.txt` das Paket über `yfinance` mitinstalliert. Der Abschnitt zu X4 und Schritt 1 der Checkliste sind korrigiert; `alpha_vantage`, `pmdarima` und `mttkinter` braucht laut `pip check` kein installiertes Paket. Ohne `bs4` scheitern auch die Tests, die `core.finance_adapter` importieren, schon beim Sammeln (z. B. `tests/unit/test_raw_prices.py`, gegengeprüft); Schritt 2 ist deshalb nach der Neuinstallation zu wiederholen.

**Abnahme (Nutzer, 2026-12-22):** alle Schritte der korrigierten Checkliste erfolgreich (Tests, `run_pipeline.py`, `run_forecast_pipeline.py`, Dashboard mit allen vier Sektionen), Commit `8774c78`. Damit sind alle Arbeitspakete 01–16 abgenommen.

**Nächster Schritt:** Phase 9: Regressionsprüfung (CLAUDE.md §9, Schritt 8) und Abschluss von `MIGRATION_REPORT.md` (Schritt 9).

## 6. Phase 8 – Regressionsprüfung · ✅ abgenommen 2026-12-22 (Commit `aa6a76d`)

Vorbereitet nach CLAUDE.md §9 (Schritt 8): FUNCTION_MATRIX Kap. 0.3 (Regressionstests), Testspalte aller 105 Zeilen, Kap. 3 (A-01 bis A-25) und Kap. 5 (H-01, H-02); MIGRATION_PLAN Kap. 6.3 und 6.4; `tests/regression/`, Referenz-Manifest und die Dateien in `data/` und `features/`.

**Befunde der Vorbereitung (verifiziert):**
- 18 Matrixzeilen haben die Testart R. 16 waren durch Tests in `tests/regression/` abgedeckt, F-X.09 durch AP 16. Ohne R-Test war **F-10.06 Portfolio-Kennzahlen**.
- 20 der 25 Abweichungen waren in Tests genannt. Für A-05, A-12, A-13, A-22 und A-24 fehlte die Nennung; bei A-05 (Ticker, die nicht mehr in der Liste stehen) und A-12 (gleiche Kennzahlen bei gleicher Konfiguration, gleichen Daten und gleichem Seed) fehlte auch der im Register beschriebene Nachweis.
- Die Tests nutzten 7 der 23 Referenzdateien. Für die meisten übrigen war der Grund dokumentiert (H-01 leer, H-02 keine gültige ML-Referenz). Neu: Die Portfolio-Artefakte in `data/processed/` stammen aus einem älteren Stand und lassen sich nicht nachrechnen (H-03).
- Ein Vergleich über `db/data.db` ist nicht möglich (anderes Asset-Universum als die Referenz, rückwirkend angepasste Yahoo-Kurse). Das Dashboard aus `main` lässt sich nicht parallel betreiben (Branchwechsel, Live-Abrufe bei Yahoo).

**Entscheidungen (Nutzer, 2026-12-22: Y1–Y6 übernommen):**
1. Y1 R-Test für F-10.06 gegen `main:core/portfolio_generator.get_portfolio_performance`.
2. Y2 Einmaliger erweiterter Lauf der R-Tests je Ticker über alle 36 Ticker, umschaltbar über `QUANTX_REGRESSION_ALL=1`; Standard bleibt `TEST_TICKERS` (Q20m).
3. Y3 Nachweistabelle A-01 bis A-25; fehlende Nachweise ergänzen, vorhandene mit A-Verweis versehen.
4. Y4 Befund H-03 festhalten.
5. Y5 Gesamtlauf mit Ausweis übersprungener Tests und FutureWarning als Fehler.
6. Y6 Abschließende manuelle Prüfung des Dashboards durch den Nutzer.

**Ergebnisse:**
- **Y1:** `test_portfolio_reference.py` um zwei Tests erweitert (je zwei Auswahlen). Gesamt- und ann. Rendite und Korrelation der Portfoliozeilen sind gleich `main` (1e-12), Vola und Sharpe folgen der korrigierten Formel (A-01), die Altformel weicht ab. Benchmark-Zeile: `main` füllt die Lücken des Werktagsrasters mit 0, neu zählt die Benchmark auf ihren eigenen Handelstagen (A-06, Q18a). Die Gesamtrendite ist in beiden Fällen gleich, die ann. Rendite und die Korrelation unterscheiden sich nur durch diese Lückentage. Dafür wird jetzt auch `data/raw/benchmark_returns.csv` genutzt.
- **Y2:** Der erste Lauf über alle 36 Ticker zeigte bei 10 Tickern Abweichungen in Indikatoren und Renditen (Renditen bis 1,1e-6). Ursache ist die Eingabe, nicht der Code (H-04): `ADJUSTED_CLOSE` in `features/daily_trading_data.pkl` stammt aus einem späteren Yahoo-Abruf und weicht relativ um bis zu 6,4e-7 von den Kursen ab, mit denen `main` gerechnet hat. Mit dem Kurs aus `main` als Eingabe stimmt der neue Code für alle 36 Ticker auf ≤ 5,4e-16 überein. Die R-Tests verwenden deshalb an den gemeinsamen Tagen den Kurs aus `main` (`with_main_quotes`), die Toleranzen sind unverändert. Danach: **305 R-Tests über alle 36 Ticker bestanden** (Indikatoren und Renditen, Modelldaten, Kennzahlen, Market, MA-Strategie je Grid-Kombination und Optimum), Laufzeit etwa 2 Minuten. Erwartete Ausnahmen nach A-07 oder A-09 waren nicht nötig.
- **Y3:** Neu `test_assets_removed_from_list_are_still_processed` (A-05) in `test_data_pipeline.py`; der Test zu `--force-refit` prüft jetzt gleiche `best_epoch` und gleiche RMSE/MAE/MAPE (rel. 1e-4) bei gleicher Konfiguration, gleichen Daten und gleichem Seed (A-12), dreimal hintereinander stabil. A-Verweise ergänzt für A-12/A-13, A-22 und A-24. Alle 25 Abweichungen haben einen benannten Test (Tabelle in MIGRATION_REPORT §5).
- **Y4:** H-03 und H-04 in FUNCTION_MATRIX Kap. 5.
- **Y5:** `pytest -rs -W error::FutureWarning` → **621 bestanden** (7 neu), keine übersprungenen Tests, keine FutureWarning; 383 unit, 164 integration, 74 regression, davon 31 `slow`; Laufzeit etwa 11 Minuten.

**Geänderte Dateien:**
- `tests/regression/reference.py`: `regression_tickers()`/`REGRESSION_TICKERS` (Y2), `with_main_quotes` (H-04).
- `tests/regression/test_portfolio_reference.py` (Y1), `test_reference_data.py` (Tickerauswahl, Absicherung H-04), `test_process_prices_reference.py`, `test_model_data_reference.py`, `test_metrics_reference.py`, `test_market_reference.py`, `test_strategy_reference.py` (Tickerauswahl, Kurs aus `main`).
- `tests/integration/test_data_pipeline.py` (A-05), `tests/integration/test_forecast_pipeline.py` (A-12, A-Verweis), `tests/integration/test_dashboard_portfolio.py` und `tests/unit/test_portfolio.py` (A-Verweise).
- Anwendungscode nur durch den Befund bei der Abnahme: `dashboard/figures.py` (Sperre um plotly express, Z1); neu `tests/unit/test_dashboard_figures_threads.py`.
- Doku: FUNCTION_MATRIX (H-03, H-04), MIGRATION_REPORT (§5, §6), dieser Status.

**Abnahme-Checkliste (Nutzer, Q20l):**
1. `.venv/Scripts/python.exe -m pytest -rs` → 623 bestanden, keine übersprungenen Tests (etwa 5–11 Minuten).
2. Optional der erweiterte Lauf über alle 36 Ticker (PowerShell):
   ```
   $env:QUANTX_REGRESSION_ALL = "1"; .venv/Scripts/python.exe -m pytest tests/regression -q; Remove-Item Env:QUANTX_REGRESSION_ALL
   ```
   → 305 bestanden (etwa 2 Minuten).
3. Y6 Abschließende manuelle Prüfung, `.venv/Scripts/python.exe app.py` auf dem aktuellen Datenstand:
   - **Kopf und Auswahl:** „Datenstand … · Forecast …“ mit Uhrzeit; Auswahlfeld mit Anzeigenamen ohne `IWDA.L`; Auswahl bleibt nach F5 erhalten; alle abwählen → Hinweise statt Fehler in allen Sektionen.
   - **Regler:** drei Regler mit gleichem Bereich, Zeitraumanzeige je Sektion.
   - **Market:** kumulierte Renditen ab 1000 ohne Lücken an Feiertagen; Tabelle mit Vorzeichen, Vola nach korrigierter Formel, Färbung in Stufen; Korrelationsmatrix ohne Benchmark.
   - **Portfolio:** drei Typen ohne Gleichgewichtung; Custom Weights in Prozent, ungültige Summe → Meldung und ausgeblendeter Typ; Umverteilung beim Abwählen und Wiederherstellen beim Hinzufügen; Zukunftslinie gestrichelt bzw. Hinweis bei Reglerende vor dem Datenrand; Hinweis zum gemeinsamen Fenster bei kurzer Historie; Performance-Tabelle mit Benchmark-Zeile (Korrelation 1,00); Gewichte und Long-Positionen mit einer Nachkommastelle, Kurs (EUR) und Kursdatum; alle Bestandteile abwählen → leere Ausgaben ohne Fehler.
   - **Technical:** Kursgrafik mit zwei SMA-Linien und Kennzahlenleiste; Strategiegrafik über denselben Zeitraum, Kennzahlenleiste mit Optimierungszeitraum; Histogramm folgt dem Regler; Fundamentaldaten und Stock-Infos bzw. Hinweise.
   - **Backtesting:** nur Assets mit Modellen; Holdout mit Modellauswahl (★ aktives Modell) und Tabelle; Out-of-Sample mit Laufauswahl, Horizont und Kennzahlen.
   - **Terminal:** keine Fehler und keine FutureWarning.

**Befund bei der Abnahme (Nutzer, 2026-12-22, Y6):** Beim ersten Laden des Dashboards brach der Callback `_update_stock_infos` mit `ValueError: Invalid value` aus `plotly.express.bar` ab.
- Ursache (verifiziert): plotly express liest die prozessweit geteilte Standardvorlage `pio.templates["plotly"]` und legt deren Unterobjekte beim ersten Zugriff ohne Sperre an („prüfen, dann setzen“ in `plotly/basedatatypes.py:4729-4738`, plotly 5.23.0). Der Dash-Server führt Callbacks parallel in Threads aus. Beim ersten Laden laufen in der Technical-Sektion `_update_fundamentals` und `_update_stock_infos` gleichzeitig und greifen als erste Balkenfiguren auf `template.data.bar` zu. Jeder Thread legt eine eigene Liste an, die zweite überschreibt die erste; der erste Thread findet seine Spurobjekte dann nicht mehr (`_index_is` → `ValueError`). Danach ist die Liste angelegt; der Fehler tritt deshalb höchstens einmal je Start auf und hängt vom Zeitverhalten ab. Die Tests fanden ihn nicht, weil der Test-Client Callbacks nacheinander in einem Thread ausführt.
- Nachstellung: 8 Threads mit `px.bar` in frischen Prozessen, Vorlage geladen, Unterobjekte noch nicht angelegt: 15 von 15 Läufen mit dem Fehler; mit vorab angelegten Unterobjekten oder serialisierten Aufrufen 0 von 15.
- Korrektur Z1 (Nutzer, 2026-12-22): `dashboard/figures.py` ruft alle vier Funktionen von plotly express (`px.line`, `px.imshow`, 2 × `px.bar`) über `_px` unter einer modulweiten Sperre auf. Inhalt und Aussehen der Grafiken bleiben gleich; wegen des GIL entsteht praktisch keine Wartezeit. `go.Figure` liest die Vorlage nur über eine Kopie und braucht keine Sperre. Verworfen: Kopie der Vorlage je Aufruf (Z2, etwa 22 ms je Grafik, schützt nur die Vorlage), Server ohne Threads, Update von plotly.
- Test: neu `tests/unit/test_dashboard_figures_threads.py` (2 Tests): frische Vorlage im Zustand nach dem Prozessstart, kurzes Thread-Wechselintervall, 8 Threads rufen gleichzeitig `fundamentals_figure` und `stock_infos_figure` auf, 5 Runden. Gegenprobe ohne Sperre: 3 von 3 Läufen schlagen mit `ValueError: Invalid value` fehl; mit Sperre 3 von 3 grün.
- Tests nach der Korrektur: `pytest -rs -W error::FutureWarning` → **623 bestanden** (2 neu), keine übersprungenen Tests, keine FutureWarning.
- Abnahme-Checkliste ergänzt: Schritt 1 erwartet jetzt 623 bestanden; Schritt 3 (Y6) nach dem Neustart von `app.py` wiederholen.

**Abnahme (Nutzer, 2026-12-22):** Regressionsprüfung einschließlich Korrektur Z1 abgenommen, Commit `aa6a76d`.

#### Nachtrag B1/B2 – Backtesting: Tooltip ohne Ausblenden, Markierung des Portfolio-Laufs · ✅ abgenommen 2026-12-22 (Commit `388b63c`)

Rückfragen des Nutzers nach der Abnahme von Phase 8 (2026-12-22).

**Befunde (verifiziert):**
- Der Tooltip der Holdout-Tabelle verschwand nach 2 Sekunden: `tooltip_duration` der Dash-`DataTable` stand auf dem Standard 2000 ms, und der Tooltip hing nur an der Zelle „Model“.
- Out-of-Sample: Jeder Eintrag ist ein Prognoselauf, geschrieben vom jeweils aktiven Full-Fit-Modell (`pipeline/forecast/refit.py:225-235`); ein neuer Eintrag entsteht je Lauf mit neuen Daten, ohne neue Daten nur bei einer neuen Version (`--force-refit`, Tuning, Modellwechsel) mit gleichem Datum. Es gibt keine Obergrenze (die Aufbewahrung löscht nur Modelldateien, F-09.08). Das Portfolio nutzt je Asset die neueste Prognose (`v_latest_future_forecast`: höchstes `as_of_date`, bei Gleichstand höchste Version); in der Auswahl war das nicht erkennbar, vorbelegt ist der neueste Lauf mit Ist-Kursen.

**Entscheidungen (Nutzer, 2026-12-22):**
1. B1 Tooltip der Holdout-Tabelle nur in der Spalte „Model“, ohne automatisches Ausblenden (`tooltip_duration=None` nur für `validation_table`); die übrigen Tabellen bleiben bei 2000 ms. Präzisiert durch den Nutzer (2026-12-22): Ein erster Stand mit dem Tooltip in jeder Zelle der Zeile wurde verworfen; in den übrigen Spalten erscheint kein Tooltip.
2. B2 Der Lauf der Portfolio-Sektion trägt in der Auswahl „Out-of-Sample Forecasts“ und in der Legende der Grafik die Markierung „◆ Portfolio“; Hinweis unter der Auswahl. Bestimmt wird er über dieselbe View wie die Portfoliorendite (`v_latest_future_forecast`), daher immer übereinstimmend. Vorbelegung unverändert (V9).

**Geänderte Dateien:**
- `dashboard/components/tables.py`: `build_table(..., tooltip_duration=2000)`.
- `dashboard/sections/backtesting.py`: `validation_table` mit `tooltip_duration=None`; Hinweise zu Tooltip und Markierung.
- `core/dashboard_adapter.py`: Konstante `PORTFOLIO_MARK`; neu `portfolio_forecast_run` (gecacht je Asset); Markierung in `forecast_run_options` und in den Legendennamen von `forecast_backtest_view`; Tooltip in `holdout_view` unverändert nur in der Spalte „Model“.
- Tests: `tests/integration/test_dashboard_backtesting.py` (Tooltip nur in der Spalte „Model“; Markierung in Auswahl und Legende; Markierung folgt `v_latest_future_forecast`, auch bei zwei Versionen mit gleichem Datum; Layout: nur `validation_table` ohne Ausblenden), `tests/unit/test_table_styles.py` (Standard und `None`).
- Doku: FUNCTION_MATRIX (F-12.09), dieser Status.

**Regressionstest:** kein neuer R-Test nötig. Die Änderungen betreffen nur die Darstellung; Werte, Kennzahlen und Tooltip-Text bleiben gleich, die R-Tests vergleichen Berechnungen mit `main`.

**Tests (2026-12-22):** `pytest -rs -W error::FutureWarning` → **626 bestanden** (3 neu), keine übersprungenen Tests, keine FutureWarning.

**Abnahme-Checkliste (Nutzer, Q20l):**
1. `.venv/Scripts/python.exe -m pytest -rs` → 626 bestanden.
2. `app.py` neu starten → Backtesting:
   - Holdout-Tabelle: über eine Zelle der Spalte „Model“ fahren → Tooltip mit den Parametern erscheint und bleibt stehen, solange der Cursor auf der Zelle ist; beim Verlassen der Zelle verschwindet er. In den übrigen Spalten erscheint kein Tooltip.
   - Out-of-Sample: genau ein Eintrag je Asset trägt „◆ Portfolio“ (der oberste); wird er ausgewählt, trägt auch seine Linie in der Legende „◆ Portfolio“.
3. Optional Plausibilität (schreibgeschützt):
   ```sql
   SELECT a.ticker, f.as_of_date, f.version_id FROM v_latest_future_forecast f JOIN assets a USING (asset_id)
   GROUP BY a.ticker, f.as_of_date, f.version_id;
   ```
   → Datum und Version (#) entsprechen dem markierten Eintrag.

**Abnahme (Nutzer, 2026-12-22):** Nachtrag B1/B2 abgenommen, Commit `388b63c`.

## 7. Phase 9 – Abschlussbericht · ✅ abgenommen 2026-12-22

`MIGRATION_REPORT.md` vom Gerüst (AP 16, X5) zum Abschlussbericht ausgebaut: Ergebnis in Kürze, Ziel, Vorgehen je Phase, Arbeitspakete mit Commits (AP 07 `ba74428` und AP 11b `6c42d50` aus der Git-Historie ergänzt), Zielarchitektur (Einstiegspunkte, Schichten, 13 Tabellen, 1 Index, 8 Views), Abweichungen A-01 bis A-25 mit Testnachweis, Testergebnisse (Endstand 626 grün), Befunde aus Regressionsprüfung und Abnahmen, offene Punkte und Empfehlungen.

**Befunde bei der Erstellung (verifiziert):**
- MIGRATION_PLAN Kap. 2 führte den View `v_asset_names` noch ohne Kennzeichnung, obwohl er in AP 12 (O5) entfallen ist; in der View-Tabelle als entfallen markiert. Die übrigen 8 Views und die 13 Tabellen stimmen mit `sql/` überein.
- PROJECT_OVERVIEW.md (vom Nutzer, Stand 2026-11-28): Abschnitte 9 und 10 sind überholt; zunächst nicht geändert, als Hinweis im Bericht (Abschnitt 9, Punkt 7). Nach der Abnahme auf Wunsch des Nutzers aktualisiert (siehe unten).

**Geänderte Dateien:** `MIGRATION_REPORT.md`, `MIGRATION_PLAN.md` (View-Tabelle), dieser Status. Kein Code, keine Tests geändert.

**Abnahme-Checkliste (Nutzer):**
1. `MIGRATION_REPORT.md` lesen; insbesondere Abschnitt 1 (Ergebnis), 8 (Befunde) und 9 (offene Punkte) auf Vollständigkeit und Richtigkeit prüfen.
2. Entscheiden, ob einzelne offene Punkte aus Abschnitt 9 als Folgearbeit eingeplant werden sollen.

**Abnahme (Nutzer, 2026-12-22):** Abschlussbericht abgenommen.

**Nachtrag nach der Abnahme – PROJECT_OVERVIEW.md aktualisiert (2026-12-22, Auftrag des Nutzers):** Gliederung (1–10) und englische Sprache beibehalten, Inhalt gegen Code und Schema geprüft:
- Ablauf über die vier Einstiegspunkte (Daten-, Forecast-Pipeline, Dashboard, Wartung) statt des früheren Ablaufs aus `main`.
- Asset-Verwaltung über `universe.*` in `parameter.json`; Spalten `benchmark_flag` und `forecast_flag` (es gibt kein `active_flag`, wie es die frühere Fassung annahm).
- Datenmodell mit 13 Tabellen nach Kategorien, 8 Views; Dashboard-Cache im Prozess je `run_id` statt einer Cache-Tabelle.
- Kennzahlen zentral in `core/metrics.py`, MA-Strategie, LSTM-Ablauf (Bedarfsprüfung, Holdout, Auswahl nach RMSE, Full-Fit, Aufbewahrung, Tuning), Portfolio-Regeln (drei Typen, A-22), Dashboard-Sektionen.
- Abschnitt 9 beschreibt jetzt das Migrationsergebnis, Abschnitt 10 die offenen Punkte aus MIGRATION_REPORT §9.

**Ergebnis:** Die Migration ist nach CLAUDE.md §9 abgeschlossen. Commit durch den Nutzer; über eine Übernahme nach `main` entscheidet der Nutzer (CLAUDE.md §6).

**Nachtrag – README.md erstellt (2026-12-22, Auftrag des Nutzers):** neue Datei im klassischen Aufbau (Features, Tech Stack, Projektstruktur, Voraussetzungen, Installation, Konfiguration, Nutzung und Wartung, Datenmodell, Tests, Dokumentation, Disclaimer), Sprache Englisch wie PROJECT_OVERVIEW. Inhalte gegen Code geprüft (Kommandozeilenoptionen, Umgebungsvariablen `DB_TYPE`, `SQLITE_PATH`, `API_KEY_FMP` nur als Namen aus `db/engine.py` und `core/finance_adapter.py`, Port 8050 aus `app.py`). PROJECT_OVERVIEW.md vom Nutzer abgenommen und committet.
