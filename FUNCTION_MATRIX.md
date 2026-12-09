# QuantX – Funktionsmatrix (FUNCTION_MATRIX)

Stand: 2026-12-09 (Block C) · Analysebasis: `main` @ `d9fe228`, `011_Database` @ `ecb3590`, `013_FeatureIntegration` @ `ec23a09`
Die Altmodule (`GetAndProcessData.py`, `DataAnalysis.py`, `ForecastModeling.py`, `core/finance_adapter.py`, `misc/utils.py`, `core/portfolio_generator.py` u. a.) sind in `main` und `013` byte-identisch [V]. Ein Codeverweis auf ein Altmodul gilt deshalb für beide Branches.
Entscheidungen (`Q…`) und Befunde (`9.x`, `§…`) verweisen auf PROJECT_ANALYSIS.md.

---

## 0. Erstellungsregeln und Vorgehen

### 0.1 Zweck
Die Matrix verbindet PROJECT_ANALYSIS.md mit MIGRATION_PLAN.md. Für jede fachliche Funktion hält sie fest: Ist-Stand in `main`, Ist-Stand in `013`, Zielbild, Migrationsart und Abhängigkeiten. Sie beschreibt **was**, nicht **wie**.

### 0.2 Regeln
1. **Was, nicht wie:** Ist, Ziel und Migrationsart gehören in die Matrix. Klassen, DDL und Modulschnitte gehören in MIGRATION_PLAN.md.
2. **Eine Quelle für Entscheidungen:** Entscheidungen stehen nur in PROJECT_ANALYSIS §10. Die Matrix verweist darauf (`Q5g`) und wiederholt sie nicht.
3. **Eine Quelle für den Fortschritt:** Die Matrix hält den Stand zum Zeitpunkt der Analyse fest. Fortschritt (Erstellung der Matrix und Umsetzung) steht nur in MIGRATION_STATUS.md und wird dort über die IDs zugeordnet. Die Spalte „AP“ wird einmalig beim Planen gefüllt.
4. **Belegpflicht:** Jede Aussage über `main` bzw. `013` hat einen Codeverweis und gilt als [V], sofern nicht ausdrücklich [A] (Annahme) oder [O] (offen) vermerkt ist.
5. **Zuschnitt:** Eine Zeile ist eine fachlich testbare Einheit, die **genau einem** Arbeitspaket zugeordnet werden kann. Ein Arbeitspaket darf mehrere Zeilen umfassen.
6. **Stabile IDs:** Zeilen werden nie gelöscht oder umnummeriert. Was wegfällt, erhält die Art „Entfällt“.
7. **Jede Abweichung ist registriert:** Jede fachliche Abweichung von `main` (insbesondere Art „Korrigieren“) hat einen Eintrag in Kap. 3.
8. **Abhängigkeiten nur nach rückwärts:** keine Ringabhängigkeiten. Daraus leitet der Plan die Reihenfolge ab.
9. **Vollständigkeit:** Jede Funktion aus `main` hat eine Zeile, jede Entscheidung Q1–Q17 ist mindestens einer Zeile zugeordnet, jede Altdatei aus Q14 steht in Kap. 4, und jede Zieltabelle hat Erzeuger und Verbraucher (Kap. 2).
10. **Kein Zielbild ohne Entscheidung:** Ist ein Zielbild durch keine Entscheidung und keinen unveränderten Ist-Stand gedeckt, wird es in Kap. 5 als offener Punkt (`K-..`) geführt. Die Zeile erhält dann Art „–“ und den Verweis auf den K-Punkt.
11. **Nur lesen:** keine Codeänderungen, kein Branchwechsel (`main` nur per `git show`), kein Lesen von `.env`.
12. **Sprache:** Text auf Deutsch, Bezeichner wie im Code (Englisch).

### 0.3 Legende Haupttabelle
| Spalte | Inhalt |
|---|---|
| ID | `F-<Bereich>.<Nr>`, stabil |
| main | Umsetzung in `main` mit Codeverweis |
| 013 | ✔ vollständig · ◐ teilweise · ✘ fehlt · ⚠ fehlerhaft. Altcode, der in `013` nur liegt, aber nicht an die neue Architektur angebunden ist, zählt als ✘ („nur Altcode“). |
| Ziel | Zielbild in einem Satz |
| Art | Migrationsart (siehe unten) |
| Basis | Entscheidung/Befund aus PROJECT_ANALYSIS |
| Abh. | Vorbedingungen (IDs). Querschnittszeilen haben IDs `F-X.<Nr>`; die Platzhalter `X:<Thema>` aus Block A/B sind in Block C ersetzt. |
| Test | U = Unit · I = Integration · R = Regression gegen `main` · M = manuelle Abnahme im Dashboard |
| Abw. | Verweis auf Kap. 3 |
| AP | Arbeitspaket (wird im Migrationsplan gefüllt) |

**Migrationsarten:**
- **Übernehmen:** Logik aus `main` fachlich unverändert, technisch an die neue Struktur angepasst.
- **Anpassen:** Logik aus `main`, aber fachlich an die neue Architektur angepasst.
- **Korrigieren:** Fehler aus `main` wird bewusst behoben (immer mit Eintrag in Kap. 3).
- **Neu:** kein Gegenstück in `main`; die Funktion stammt aus einer Entscheidung.
- **Vorhanden:** `013` deckt die Funktion bereits ab; nur Abnahme bzw. Test nötig.
- **Entfällt:** wird bewusst nicht übernommen bzw. entfernt.

**Regressionstests (R):** Die neue Fachfunktion wird mit den **Eingangsdaten aus `data/` bzw. `features/`** gespeist und mit den Ergebnisdateien aus `main` verglichen. Ein neuer Abruf bei Yahoo ist keine Referenz, weil Yahoo `adj_close` rückwirkend anpasst. Zum Umfang der Referenzdaten siehe H-01.

### 0.4 Bereiche und Blöcke
| Block | Bereiche | Zusätzlich |
|---|---|---|
| **A – Daten** | 01 Assets · 02 Datenabruf · 03 Speicherung roh · 04 Vorverarbeitung · 05 Indikatoren und MA-Strategie · 06 Renditen und Kennzahlen · 14 Fundamentaldaten und Stock-Infos | Kap. 2 Datenobjekt-Matrix |
| **B – ML** | 07 LSTM-Forecasting · 08 Evaluation und Backtest · 09 Modell-Metadaten und Refit | – |
| **C – Portfolio, Dashboard, Querschnitt** | 10 Portfolio · 11 Gewichte · 12 Dashboard (je Sektion) · 13 Cache und Refresh · X Querschnitt (Schema/Reset, Upsert, Orchestrierung, `pipeline_runs`, Konfiguration, Test-Infrastruktur) | Platzhalter `X:…` durch IDs ersetzen, Gesamtprüfung nach Regel 9 |

### 0.5 Vorgehen je Block
1. Funktionsinventar aus `main` (Codeverweise, nur lesend)
2. Abgleich mit `013` (Ist-Status)
3. Zielbild aus PROJECT_ANALYSIS §10 zuordnen
4. Funktionen ergänzen, die nur aus Entscheidungen stammen (Art „Neu“)
5. Kap. 2–5 für den Block fortschreiben
6. Review durch den Nutzer, danach Commit nur nach Freigabe; Status in MIGRATION_STATUS.md

### 0.6 Festlegungen (2026-12-07)
- Zuschnitt: fachliche Fähigkeiten, nicht einzelne Python-Funktionen.
- Erstellung in drei Blöcken mit je einem Review.
- Offene Punkte aus Kap. 5 werden **vor** dem Migrationsplan entschieden.
- Kap. 3 (Abweichungen) und Kap. 4 (Altcode) werden je Block fortgeschrieben. Block C prüft sie abschließend auf Vollständigkeit.

---

## 1. Funktionsmatrix

### 01 Asset- und Tickerverwaltung
| ID | Funktion | main | 013 | Ziel | Art | Basis | Abh. | Test | Abw. | AP |
|---|---|---|---|---|---|---|---|---|---|---|
| F-01.01 | Asset anlegen | Tickerliste `ticker` in `parameter.json`, jedes Skript liest sie selbst (`GetAndProcessData.py:142`) | ◐ `ingest_assets.run` (`pipeline/ingest_assets.py:12-19`), `AssetRepository.add_asset` (`core/asset_adapter.py:21-50`); mutiert `PARAMETER["ticker"]` (`pipeline/ingest_assets.py:15`) | `ticker` + `benchmark_tick` legen nur neue Assets an; Entfernen aus der Liste ändert nichts | Anpassen | Q17c, Q8, 9.6 | F-X.01 | U, I | – | |
| F-01.02 | Stammdaten abrufen und aktualisieren | `shortName` live beim Dashboard-Start (`core/finance_adapter.py:106-115`, `Visualization.py:42/45`); Währung je Kursabruf (`core/finance_adapter.py:37`) | ◐ nur beim ersten Anlegen (`core/asset_adapter.py:24-44`), `name` = `longName`, keine Aktualisierung | ein `.info`-Aufruf je Asset und Lauf; Upsert von `long_name`, `short_name`, `currency`, `quote_type`; Spalte `name` entfällt | Anpassen | Q16, Q16a, Q11 (Hinweis), Q5g | F-01.01 | U, I | – | |
| F-01.03 | Benchmark kennzeichnen | eigener Parameter `benchmark_tick`, eigene Renditedatei | ✔ `update_benchmark_flag` (`core/asset_adapter.py:77-100`), Vergleich per `LIKE` | `benchmark_flag` per `=`; Benchmark nie im Portfolio und nicht auswählbar | Anpassen | Q12, 9.6, Q17f | F-01.01 | U | – | |
| F-01.04 | Prognose-Kennzeichen | – (Training für alle Ticker) | ✘ | `forecast_flag` aus eigener Tickerliste in `parameter.json`, alle anderen `false` | Neu | Q5g, Q17a | F-01.01 | U, I | – | |
| F-01.05 | Aktiv-Kennzeichen | – | ✔ `update_active_flag`, `get_active_ids` (`core/asset_adapter.py:52-75, 102-112`); Filter `core/dashboard_adapter.py:104`, `dashboard/layout_data.py:11` | `active_flag` entfällt; Pipeline verarbeitet alle Assets | Entfällt | Q17a, Q17b | – | U | – | |
| F-01.06 | Asset entfernen | – | ✘ (`sql/maintenance/` leer) | expliziter Wartungsbefehl; Ausgestaltung bei Umsetzung; Löschung nur nach Freigabe | Neu | Q17d | F-01.01 | I | – | |
| F-01.07 | Anzeigename auflösen | `rename_dataframe`/`rename_dictionary` ersetzen Ticker durch `shortName` (`misc/utils.py:75-109`) | ◐ Pivot direkt auf `assets.name` (`core/dashboard_adapter.py:100/121`) | Parameter `display_name_field`, Ersatzregel (anderes Feld, dann Ticker), Leerzeichen zusammenfassen; an genau einer Stelle; Schlüssel = Ticker/ID | Anpassen | Q16, Q9 | F-01.02 | U | – | |

### 02 Datenabruf (Yahoo Finance, FX)
| ID | Funktion | main | 013 | Ziel | Art | Basis | Abh. | Test | Abw. | AP |
|---|---|---|---|---|---|---|---|---|---|---|
| F-02.01 | Kursdaten abrufen | `FinanceAdapter.get_trade_data` (`core/finance_adapter.py:18-44, 225-246`): `yf.download(auto_adjust=False)` ab `base_start` bis zum letzten Business Day, sofortige EUR-Umrechnung, je Aufruf `.info` für die Währung | ◐ gleicher Adapter über `ingest_raw_prices.get_prices` (`pipeline/ingest_raw_prices.py:11-23`) | Abruf in Originalwährung, ohne Umrechnung und ohne `.info` (Währung aus `assets`); fehlende Daten protokollieren, kein Abbruch | Anpassen | Q3, Q11 (Hinweis), Q17e, 9.4 | F-01.02 | U, I | – | |
| F-02.02 | FX-Kurse abrufen | innerhalb des Adapters je Ticker (`_quote_converter`, `core/finance_adapter.py:178-223`) und je Berichtsdatum (`_fundamental_converter`, `:137-175`); Mapping `config/exchange_rates.json` | ◐ nur innerhalb von `get_trade_data`, nicht gespeichert | einmal je Währung aus `assets.currency` und Berichtswährung der Fundamentaldaten; Start je Währung = frühestes Datum aus Rohpreisen und Fundamentaldaten − 7 Tage; Ticker per Regel `<Währung>EUR=X`, Ausnahmen in `exchange_rates.json`; ohne Kurs: protokollieren, EUR-Werte NaN; GBp-Faktor vorerst ignoriert | Anpassen | Q3, Q3c, Q18h | F-01.02, F-03.01, F-14.02 | U, I | A-10 | |
| F-02.03 | Letzter Kurs für Long-Positionen | `FinanceAdapter.get_last_quote` (`core/finance_adapter.py:46-77`), live beim Dashboard-Start | ✘ (nur Altcode) | kein Live-Abruf; der letzte Kurs kommt aus `price_features` (neueste Zeile je Asset, `close` in EUR, mit Kursdatum); Verwendung in Bereich 11 | Entfällt | Q5a, Q9, Q18e | – | – | A-08 | |

### 03 Speicherung Rohdaten
| ID | Funktion | main | 013 | Ziel | Art | Basis | Abh. | Test | Abw. | AP |
|---|---|---|---|---|---|---|---|---|---|---|
| F-03.01 | Rohpreise speichern | CSV `closing_quotes` (nur `quote_id`, Business-Day-Gitter) und Pickle `daily_trading_data` (`GetAndProcessData.py:163-187`); Spaltennamen über `rename_yfcolumns` (`misc/utils.py:111-135`) | ◐ `raw_prices` per `INSERT OR IGNORE`, Werte in EUR (`pipeline/ingest_raw_prices.py:25-35`) | `raw_prices` in Originalwährung; Upsert `ON CONFLICT … DO UPDATE` übernimmt rückwirkende `adj_close`-Anpassungen | Anpassen | Q3, Q8, Q12 | F-02.01, F-X.02 | I | – | |
| F-03.02 | FX-Kurse speichern | – (nicht persistiert) | ✘ | neue Tabelle `fx_rates`, Upsert | Neu | Q3, Q8 | F-02.02, F-X.02 | I | – | |

### 04 Datenvorverarbeitung
| ID | Funktion | main | 013 | Ziel | Art | Basis | Abh. | Test | Abw. | AP |
|---|---|---|---|---|---|---|---|---|---|---|
| F-04.01 | Preise in EUR umrechnen | beim Abruf: alle Preisspalten × FX-Kurs, FX per `ffill` auf den Kursindex, Volume unverändert (`core/finance_adapter.py:178-223`) | ◐ beim Abruf über den Altadapter | in `process_prices`: `raw_prices` ⋈ `fx_rates` (ffill), Ergebnis OHLC + `adj_close` + `volume` in `price_features`; Spalte `price` entfällt | Anpassen | Q3, Q3a, Q3b, Q3c | F-03.01, F-03.02 | U, I | – | |
| F-04.02 | Zeitachse / Handelskalender | gemeinsames Business-Day-Gitter `freq="B"` von `base_start` bis `base_end`, NaN an Feiertagen (`GetAndProcessData.py:42-63`) | ◐ echte Handelstage je Asset; `base_end` wird ignoriert | echte Handelstage je Asset, kein gemeinsames Raster, kein ffill über Assets; Parameter `base_end` entfällt | Anpassen | Q18a, PA §6.3 | F-03.01 | U, R | A-06 | |
| F-04.03 | Fehlende Kurswerte | `dropna` vor dem Backtest (`DataAnalysis.py:94`), `ffill` nur für Grafiken | ◐ `clean_data` (ffill) definiert, aber ungenutzt (`pipeline/process_prices.py:30-33`) | Rohdaten unverändert; `process_prices` verwirft je Asset Zeilen ohne Kurs nach `quote_id` vor Indikatoren und Renditen und protokolliert die Anzahl; kein ffill; NaN in `high`/`low`/`volume` bleiben | Anpassen | Q18b, 9.6 | F-04.01 | U | – | |
| F-04.04 | Ticker-Harmonisierung | `harmonize_tickers` filtert Dateien auf die aktuelle Tickerliste (`misc/utils.py:204-236`) | ✔ ersetzt durch `assets` | ersetzt durch `assets` und die Dashboard-Auswahl | Entfällt | Q17 | – | – | – | |

### 05 Technische Indikatoren und MA-Strategie
| ID | Funktion | main | 013 | Ziel | Art | Basis | Abh. | Test | Abw. | AP |
|---|---|---|---|---|---|---|---|---|---|---|
| F-05.01 | SMA (feste Fenster) | – (`sma_short`/`sma_long` in `parameter.json` ungenutzt, entfallen nach Q18f) | ✔ `ma_short`/`ma_long` (`pipeline/process_prices.py:37-40`) | unverändert, nur als LSTM-Feature; Basis: Kurs nach `quote_id` in EUR | Vorhanden | Q4, Q3b, Q18f | F-04.01 | U | – | |
| F-05.02 | EMA (feste Fenster) | – | ⚠ `ewm(PARAMETER[...])` übergibt `com` statt `span` (`pipeline/process_prices.py:42-43`) | feste Fenster `ma_short`/`ma_long` als `span` (wie MACD); nur als LSTM-Feature | Anpassen | Q4a, Q18c, 9.6 | F-04.01 | U | – | |
| F-05.03 | Indikatoren RSI, MACD, ATR, OBV | `feature_engineering` (`ForecastModeling.py:71-153`), berechnet erst nach Filter auf `model_start` (`:52-69`) | ✔ gleiche Formeln (`pipeline/process_prices.py:47-91`), über die gesamte Historie | unverändert in `price_features`; Basis: Kurs nach `quote_id` sowie `high`/`low`/`volume` in EUR | Vorhanden | Q3b, PA §6.3 | F-04.01 | U, R | A-04 | |
| F-05.04 | MA-Strategie: Backtest | `vectorized_backtesting` (`DataAnalysis.py:75-116`): Position ±1, Strategierendite = Position(t−1) · Log-Rendite; kumuliert `exp(cumsum)` (`:52-57`) | ✘ (nur Altcode) | Fachlogik im Strategie-Modul ohne DB-Zugriff; Position und kumulierte Renditen werden bei Bedarf berechnet, nicht gespeichert | Übernehmen | Q4 | F-06.01 | U, R | – | |
| F-05.05 | MA-Strategie: Grid-Optimierung | `ma_optimization` (`DataAnalysis.py:118-161`): SMA1 20–60/4, SMA2 180–280/10, Kriterium max. Strategie − Markt; Train/Test über `use_ma_training`/`ma_train_ratio` (`:29-50`, `misc/utils.py:238-252`) | ✘ (nur Altcode) | gleiche Logik im Strategie-Modul; Grid-Grenzen in der Konfiguration; `use_ma_training` Standard `false`; bei weniger als `max(SMA2-Grid) + 2` gültigen Kursen kein Ergebnis; alle Kombinationen auf demselben Fenster ab der längsten SMA2 bewertet | Anpassen | Q4, Q4b, Q18d, Q18g | F-05.04 | U, R | A-07, A-09 | |
| F-05.06 | MA-Strategie: Pipeline-Schritt und Persistenz | CSV `moving_averages`, `optimal_moving_averages` (`DataAnalysis.py:206-220`) | ✘ | eigener Schritt nach `process_prices`; schreibt `ma_strategy` (eine Zeile je Asset, überschrieben, `optimized_at`) und `price_features.sma_opt_short/long`; für alle Assets mit `benchmark_flag = false`; übersprungene Assets werden protokolliert, `sma_opt_*` bleibt NULL | Anpassen | Q4, Q4c, Q8, Q18d | F-05.05, F-04.01, F-X.02, F-X.03 | I | A-05 | |

### 06 Renditen und Kennzahlen
| ID | Funktion | main | 013 | Ziel | Art | Basis | Abh. | Test | Abw. | AP |
|---|---|---|---|---|---|---|---|---|---|---|
| F-06.01 | Tägliche Log-Renditen | `calculate_returns` (`misc/utils.py:42-53`) auf Gitterkursen, getrennt für Aktien und Benchmark (`GetAndProcessData.py:157-158`) | ✔ `return_features.return` (`pipeline/process_prices.py:102-118`) | Spalte `daily_returns`; Basis: Kurs nach `quote_id` in EUR; alle Assets einschließlich Benchmark; echte Handelstage | Anpassen | Q12, Q3b, Q17a, Q18a | F-04.01, F-04.02 | U, R | A-06 | |
| F-06.02 | Rollierende Volatilität | Modell-Feature `RETURN_VOLATILITY` (`ForecastModeling.py:135-139`) | ✔ `return_features.return_vola` (`pipeline/process_prices.py:106-107`) | unverändert | Vorhanden | PA §6.3 | F-06.01 | U | – | |
| F-06.03 | Gesamtrendite und ann. Rendite | `calc_total_return` = exp(Σr) − 1, `calc_annualized_mean_return` = mean · 252 (`misc/utils.py:168-189`) | ◐ gleiche Altfunktionen, genutzt in `core/dashboard_adapter.py:70-71` | unverändert im Kennzahlenmodul mit zentraler Konstante 252 | Übernehmen | Q2b, Q2c | – | U, R | A-06 | |
| F-06.04 | Ann. Volatilität | `calc_annualized_vola` = sqrt(std · 252) (`misc/utils.py:191-201`); Optimierer rechnet korrekt (`core/portfolio_generator.py:151-170`) | ⚠ gleiche Altfunktion (`core/dashboard_adapter.py:72`) | std · sqrt(252) in einer Funktion für Tabellen, Sharpe und Optimierer | Korrigieren | Q2, Q2c, 9.1 | – | U, R | A-01, A-06 | |
| F-06.05 | Sharpe Ratio | ann. Rendite / ann. Vola, risikofreier Zins fest 0 (`core/portfolio_generator.py:143-149, 187-200`) | ✘ (nur Altcode) | im Kennzahlenmodul mit Parameter `risk_free_rate` (Standard 0.0), gleich für Anzeige und Optimierer | Anpassen | Q2a, Q2c | F-06.03, F-06.04 | U | A-01 | |
| F-06.06 | Kumulierte Renditen | `cumulate_returns` = exp(cumsum) · 1000 (`misc/utils.py:55-73`); MA-Strategie ohne Faktor 1000 (`DataAnalysis.py:52-57`) | ◐ inline dupliziert (`core/dashboard_adapter.py:38-39`) | eine Funktion im Kennzahlenmodul; Startwerte wie in `main` | Übernehmen | Q2c | – | U, R | – | |
| F-06.07 | Korrelation | Renditekorrelation der Assets (`main:core/dashboard_adapter.py:586`), Portfolio ↔ Benchmark (`core/portfolio_generator.py:148`) | ◐ Assets (`core/dashboard_adapter.py:80`), getrennt von der Figur nicht vorhanden | Berechnung außerhalb der Figurenerzeugung, auf der jeweiligen Auswahl; paarweise über NaN-Lücken, kein ffill | Übernehmen | Q17i, Q18a, CLAUDE.md §5 | F-06.01 | U, R | A-06 | |

### 14 Fundamentaldaten und Stock-Infos
| ID | Funktion | main | 013 | Ziel | Art | Basis | Abh. | Test | Abw. | AP |
|---|---|---|---|---|---|---|---|---|---|---|
| F-14.01 | Fundamentaldaten abrufen | `get_fundamentals` (`GetAndProcessData.py:99-139`), `_establish_fmb_connection` (`core/finance_adapter.py:117-135`): 3 FMP-Endpunkte, jährlich, 9 Kennzahlen aus `constant.json`; nur Tickerliste ohne Benchmark | ✘ (nur Altcode) | für alle Assets; nur konfigurierte Kennzahlen; `period` = `FY`; leere Antwort protokollieren, kein Abbruch; API-Key weiter aus der Umgebungsvariablen | Anpassen | Q10, Q10a, Q10c, Q10d, Q17a, Q17e | F-01.01 | U, I | A-05 | |
| F-14.02 | Fundamentaldaten roh speichern | Pickle-Dict (`GetAndProcessData.py:188-192`), Duplikate über `drop_duplicate_fundamental_cols` (`:13-29`) | ✘ | Long-Format in Berichtswährung, PK (`asset_id`, `report_date`, `period`, `measure`), Upsert; der PK ersetzt die Duplikatbereinigung | Anpassen | Q10b, Q8 | F-14.01, F-X.02 | I | – | |
| F-14.03 | Fundamentaldaten in EUR | `_fundamental_converter` (`core/finance_adapter.py:137-175`): FX-Download je Berichtsdatum, nur `int`-Werte, `converter` bei Fehler undefiniert; Long-CSV mit Ticker-Spalte (`DataAnalysis.py:205`) | ✘ (nur Altcode) | abgeleitete Tabelle im Long-Format; Umrechnung über `fx_rates` zum Berichtsdatum (ffill); je Asset neu berechnet | Korrigieren | Q3, Q10b, Q8, 9.4 | F-14.02, F-03.02 | U | A-03 | |
| F-14.04 | Stock-Infos abrufen | `get_stock_infos` (`GetAndProcessData.py:85-96`), Felder aus `parameter.json["stock_infos"]`; ein fehlendes Feld leert die ganze Tabelle | ✘ (nur Altcode) | aus dem einen `.info`-Aufruf je Asset und Lauf (F-01.02); ein fehlender Wert ergibt keine Zeile | Korrigieren | Q11 | F-01.02 | U | A-02 | |
| F-14.05 | Stock-Infos speichern | CSV, bei jedem Lauf überschrieben (`GetAndProcessData.py:178-182`) | ✘ | Historientabelle im Long-Format mit `as_of_date`, Upsert je Lauftag, wird nie gelöscht | Anpassen | Q11, Q8 | F-14.04, F-X.02 | I | – | |

### 07 LSTM-Forecasting
| ID | Funktion | main | 013 | Ziel | Art | Basis | Abh. | Test | Abw. | AP |
|---|---|---|---|---|---|---|---|---|---|---|
| F-07.01 | Modelldaten bereitstellen | `merge_features`, `data_cleaning` (Filter `model_start`, `dropna`), `feature_engineering` (Indikatoren neu berechnet), `filter_model_featuers` → Spalten `feature_cols + [target_col]` (`ForecastModeling.py:24-164`) | ✘ (nur Altcode) | je Asset aus `price_features`/`return_features` gelesen, keine zweite Indikatorberechnung; Zielspalte = Kurs nach `quote_id`, ausdrücklich benannt; Features (Spaltennamen) und Reihenfolge aus der Konfiguration; Datenstart `data_start` je Konfiguration (ersetzt `model_start`); Zeilen mit fehlenden Werten im Vorlauf verworfen und protokolliert | Anpassen | Q1, Q3b, Q4, Q18b, Q19h | F-04.01, F-05.01–F-05.03, F-06.02, F-09.01 | U, R | A-04, A-11 | |
| F-07.02 | Skalierung | `_data_scaling` (`core/base_model.py:56-83`): **ein** Scaler-Objekt nacheinander für alle Spalten gefittet, Zielscaler nur zufällig korrekt (9.2); Fit auf allen Daten einschließlich Holdout (`core/models.py:45`); Auswahl `get_feature_scaler` (`ForecastModeling.py:13-22`) | ✘ (nur Altcode) | ein Scaler je Spalte, Zielscaler ausdrücklich der Zielspalte zugeordnet; Scaler-Typ aus der Konfiguration; Fit nur auf Train (Bewertungsversion) bzw. auf allen Daten (Full-Fit) | Korrigieren | Q1, Q5, Q19b | F-07.01, F-07.03 | U | A-11, A-16 | |
| F-07.03 | Datenaufteilung | `_data_split` (`core/base_model.py:28-54`): Holdout = letzte `prediction_days + sequence_length` Beobachtungen, Rest nach `train_ratio` in Train/Val | ✘ (nur Altcode) | unverändert; das bewertete Fenster (letzte `prediction_days` Beobachtungen) ist für alle Konfigurationen eines Assets gleich; reicht die Historie ab `data_start` nicht für Holdout plus Train/Val, wird die Konfiguration für das Asset übersprungen und protokolliert | Übernehmen | Q5e, Q5f, Q19i | F-07.01 | U | – | |
| F-07.04 | Sequenzbildung | `_create_sequences` (`core/models.py:427-443`) | ✘ (nur Altcode) | unverändert | Übernehmen | – | F-07.03 | U | – | |
| F-07.05 | Netzaufbau | `build_model` (`core/models.py:49-118`): LSTM-Schichten nach `n_layers`/`neurons`, `Dropout`-Schicht nach `drop_rates`; `drop_rates_recurrent` und `dense_activation` werden gelesen, aber nicht angewendet; Dense-Ausgabe über alle Spalten (multivariat) | ✘ (nur Altcode) | Dropout-Schicht nach `drop_rates`, `recurrent_dropout` aus `drop_rates_recurrent`, Dense-Aktivierung aus `dense_activation`; Konfiguration wird geprüft, keine stillen Ersatzwerte; Dense-Ausgabe weiter multivariat | Korrigieren | Q5, Q19c | F-07.04, F-09.01 | U | A-17 | |
| F-07.06 | Training | `train` (`core/models.py:146-212`): `epochs`, `batch_size`, EarlyStopping (`val_loss`, `patience`, beste Gewichte), TensorBoard `models/<T>/training_logs/<model_id>`; Modellbeschreibung als Text `model_facts`; kein Seed | ✘ (nur Altcode) | Verfahren unverändert; Seed der Konfiguration vor jedem Fit gesetzt (`keras.utils.set_random_seed`); Log-Pfad in `model_versions`; `model_facts` ersetzt durch Metadaten | Anpassen | Q5, Q5c, Q19g | F-07.05, F-09.01 | U, I | – | |
| F-07.07 | Hyperparameter-Tuning | `hyperparameter_tuning`, `_build_model_hp` (`core/models.py:120-144, 318-425`): Hyperband über `kerastuner`, Schalter `use_hp_tuning` (aktuell `false`) | ✘ (nur Altcode) | Schritt der Forecast-Pipeline, nur auf ausdrücklichen Aufruf je Asset; Suchraum aus `parameter.json`; nur Train/Val; gleicher Netzaufbau wie F-07.05; Ergebnis = neue Konfiguration `origin = 'tuned'` mit Tuning-Metadaten, höchstens eine aktive je Asset; `use_hp_tuning` entfällt | Anpassen | Q19e | F-07.05, F-09.01, F-X.05 | U, I | – | |
| F-07.08 | Rekursive Prognose | `_predict` (`core/models.py:294-316`): 1-Schritt-Prognose aller Spalten, rekursiv über den Horizont, Zielwert = **Spalte 0** (RSI statt Kurs, 9.2); `predict` (`:254-292`) setzt Werktage `freq="B"` ab dem Folgetag als Index | ✘ (nur Altcode) | Zielwert aus der benannten Zielspalte, inverse Skalierung mit dem Zielscaler; Ergebnis je Schritt `horizon_step`; `target_date` bei `future` Werktag wie `main` (Anzeige), bei `holdout` tatsächlicher Handelstag | Korrigieren | Q1, 9.2, Q19f | F-07.02, F-07.05 | U | A-11, A-18 | |
| F-07.09 | Produktive Prognose persistieren | Prognose nur im Speicher, beim Dashboard-Start neu erzeugt (`get_future_returns`, `misc/utils.py:354-388`) | ✘ | aktives Full-Fit-Modell prognostiziert `prediction_days`; Schreiben in `forecasts` mit `kind='future'`, `as_of_date`, `horizon_step`; alle Läufe bleiben erhalten | Neu | Q7, Q7a, Q5a | F-07.08, F-09.07, F-X.01 | I | A-14 | |
| F-07.10 | Forecast-Pipeline und Schritt „Forecast/Refit“ | eigenes Skript (`ForecastModeling.py:266-327`); Training nur mit `use_model_training`; Refit implizit im Backtest und beim Dashboard-Start | ✘ (`run_pipeline.py` endet nach `process_prices`) | eigener Einstiegspunkt `run_forecast_pipeline.py`: (a) optional Tuning (F-07.07), (b) „Forecast/Refit“ für alle Assets mit `forecast_flag = true` nach Ablauf (1)–(4) aus Q5, (c) Aufbewahrung (F-09.08); Optionen `--ticker`, `--force-refit`, `--tune`, Ablauf je Asset immer vollständig; setzt einen erfolgreichen Datenlauf voraus; Fehler je Asset protokollieren, kein Abbruch; Lauf in `pipeline_runs` mit `pipeline = 'forecast'` | Neu | Q5, Q5a, Q5g, Q17a, Q17e, Q19e | F-01.04, F-07.09, F-09.04–F-09.09, F-X.03 | I | – | |
| F-07.11 | Weitere Modelltypen | `MultiStepLSTM` (`core/models.py:483`), `ArimaModel` (`:813`), `DummyModel` (`:997`); erzeugt wird nur `OneStepLSTM` (`ForecastModeling.py:300-302`) | ✘ (nur Altcode) | nicht übernommen; Datenmodell bleibt für weitere Typen offen | Entfällt | Q13 | – | – | – | |

### 08 Evaluation und Backtest
| ID | Funktion | main | 013 | Ziel | Art | Basis | Abh. | Test | Abw. | AP |
|---|---|---|---|---|---|---|---|---|---|---|
| F-08.01 | Holdout-Prognose | `evaluate` (`core/models.py:214-252`): Prognose ab dem Ende des Validierungssets über `len(y_test)` Tage, Vergleich mit den letzten `prediction_days` Beobachtungen → Versatz um `sequence_length` Tage (K-08) | ✘ (nur Altcode) | Kontext = erste `sequence_length` Tage des Holdouts, bewertet werden die letzten `prediction_days` Tage (für alle Konfigurationen gleich); Holdout-Prognosen je Version in `forecasts` mit `kind='holdout'`, `as_of_date` = letzter Kontexttag | Korrigieren | Q7, Q7a, Q19a | F-07.08 | U, I | A-15 | |
| F-08.02 | Holdout-Kennzahlen | nur RMSE, auf 3 Stellen gerundet, als Attribut `rmse` im Pickle (`core/models.py:230-231`) | ✘ (nur Altcode) | RMSE, MAE, MAPE ungerundet, einmalig je Version in `model_versions` mit `eval_start`, `eval_end`, `eval_n_obs` und dem verwendeten `prediction_days` | Anpassen | Q7c, Q19i | F-08.01, F-08.03, F-09.02 | U, I | A-12 | |
| F-08.03 | Kennzahlenfunktion Prognosegüte | sklearn-Funktionen an zwei Stellen (`core/models.py:230`, `ForecastModeling.py:253-255`); MAPE als Anteil, nicht in % | ✘ | eine vektorisierte Funktion im Kennzahlenmodul für Pipeline und Dashboard | Anpassen | Q7c, Q2c | – | U | – | |
| F-08.04 | Evaluationsgrafik | `create_in_pred_fig`, `plot_to_image` (`misc/utils.py:410-461`): Bild in TensorBoard `models/<T>/evaluation_logs/<model_id>` | ✘ (nur Altcode) | bleibt erhalten; Pfad in `model_versions` | Übernehmen | Q5c | F-08.01 | M | – | |
| F-08.05 | Out-of-Sample-Backtest | `model_backtesting` (`ForecastModeling.py:197-263`): Live-Abruf ab `model_start`, Prognose je bestem Modell und Typ, Kennzahlen nur bei Überlappung (`base_end` in der Vergangenheit), sonst `break` (`:260`) | ✘ (nur Altcode) | `forecasts` (`kind='future'`, jeweils aktive Version) ⋈ Ist-Kurs aus `price_features` in SQL (View); Kennzahlen bei Bedarf über F-08.03, nicht gespeichert; Index `forecasts (asset_id, kind, target_date)`; Schritt h ↔ h-ter tatsächlicher Handelstag nach `as_of_date` (Fensterfunktion) | Anpassen | Q7, Q7b, Q7c, Q9, Q18a, Q19f | F-07.09, F-08.03, F-X.01 | I | A-14, A-18 | |
| F-08.06 | Ergebnisdateien Backtest | `model_backtesting.pkl`, `model_validation.pkl`, `model_list.pkl` (`ForecastModeling.py:313-327`) | ✘ | ersetzt durch Abfragen auf `forecasts` und `model_versions` | Entfällt | Q7 | – | – | – | |

### 09 Modell-Metadaten und Refit
| ID | Funktion | main | 013 | Ziel | Art | Basis | Abh. | Test | Abw. | AP |
|---|---|---|---|---|---|---|---|---|---|---|
| F-09.01 | Modellkonfigurationen | eine globale Konfiguration je Lauf in `parameter.json` (`model`, LSTM-Parameter, `feature_cols`, `target_col`); gespeichert nur als Text im Pickle | ✘ | `model_configs` aus `parameter.json` (`origin = 'parameter'`) und aus dem Tuning (`origin = 'tuned'`, mit Tuning-Metadaten), unveränderlich, mehrere je Asset; `optimizer`/`learning_rate` und `seed` Teil jeder Konfiguration; Standardkonfigurationen: benannte Liste mit gemeinsamen Standardwerten, gilt für alle Assets mit `forecast_flag = true`; Fingerabdruck → geänderte Definition ergibt neue Konfiguration; entfernt → inaktiv; `prediction_days` und Zielspalte global, `prediction_days` nicht im Fingerabdruck | Neu | Q5, Q5d, Q6c, Q19e, Q19h, Q19i | F-01.04, F-X.05, F-X.01 | U, I | – | |
| F-09.02 | Modellversionen und Metadaten | ganzes Objekt als Pickle (`FileAdapter.save_model`, `core/file_adapter.py:54-67`), keine Metadatenablage; `model_id` = Zeitstempel + Klasse (`core/base_model.py:85-97`), einmal je Lauf erzeugt und damit für alle Ticker gleich (`core/models.py:22`, `ForecastModeling.py:300-302`) | ✘ | `model_versions` je Fit: `config_id`, `parent_version_id`, `data_start`/`data_end`, `trained_at`, Kennzahlen, Bewertungshorizont `prediction_days`, `best_epoch`, Pfade, `is_active`, `evaluated_version_id`, Full-Fit-Kennzeichen | Neu | Q5, Q5d, Q7c, Q19i | F-09.01, F-X.01 | U, I | A-12 | |
| F-09.03 | Modellartefakte | Pickle `models/<T>/model/<model_id>.pkl` mit Keras-Netz, Scaler und Daten | ✘ (nur Altcode) | `.keras` + Scaler per `joblib` unter `models/<TICKER>/<model_id>/`; Verzeichnis wird bei Bedarf angelegt; DB speichert nur den Pfad | Anpassen | Q5, Q6 | F-09.02 | I | – | |
| F-09.04 | Prüfung auf neue Daten | `_new_data_check` (`core/models.py:445-452`): letztes Datum der neuen Daten > letztes Modelldatum | ✘ (nur Altcode) | je aktiver Konfiguration: keine Version → Erst-Training; `data_end` der neuesten Version < aktueller Datenstand des Assets → Refit; Bewertungshorizont der neuesten Version ≠ aktueller `prediction_days` → Refit; `--force-refit` → Neutraining ohne neue Daten | Anpassen | Q5, Q19e, Q19i | F-07.01, F-09.02 | U | – | |
| F-09.05 | Refit | `_refit_model` (`core/models.py:454-481`): neu skalieren, Weitertraining mit `refit_epochs` auf Train/Val, überschreibt das Pickle unter derselben `model_id`, RMSE nicht neu berechnet; ausgelöst im Backtest und beim Dashboard-Start | ✘ (nur Altcode) | neue Version mit `parent_version_id`, neue Dateien, neu berechnete Holdout-Kennzahlen; Neutraining von Grund auf (`epochs` + EarlyStopping, Seed), `best_epoch` gespeichert; `refit_epochs` entfällt | Anpassen | Q5, Q5a, Q19d, 9.3 | F-07.06, F-08.02, F-09.04 | I | A-12 | |
| F-09.06 | Gemeinsame Bewertung und Modellauswahl | `get_best_modelid` (`misc/utils.py:307-352`): lädt alle Pickles, minimaler gespeicherter `rmse` je Modellklasse | ✘ (nur Altcode) | Kandidaten = neueste Version je aktiver Konfiguration mit aktuellem `data_end` und Bewertungshorizont = aktueller `prediction_days`, bewertet auf demselben Fenster; Auswahl minimaler Holdout-RMSE per SQL; `is_active` mit Auswahlzeitpunkt | Anpassen | Q5, Q5e, Q7c, Q19i | F-08.02, F-09.05 | U, I | A-12 | |
| F-09.07 | Full-Fit | – (die neuesten `prediction_days + sequence_length` Tage fließen nie ins Training) | ✘ | ausgewähltes Modell zusätzlich auf allen Daten trainiert; übernimmt die Kennzahlen, verweist per `evaluated_version_id`; wird für die Prognose genutzt; Neutraining auf allen Daten mit `best_epoch` der bewerteten Version | Neu | Q5f, Q7c, Q19d | F-09.06 | I | A-13 | |
| F-09.08 | Aufbewahrung der Modelldateien | – (Überschreiben) | ✘ | Metadaten aller Versionen bleiben; Dateien der letzten N Versionen je Asset plus aktives Modell | Neu | Q5b | F-09.03 | I | – | |
| F-09.09 | Prognose abschalten | – | ✘ | Asset nicht mehr in der Prognose-Liste → aktive Version deaktivieren, nichts löschen; bei Wiederaufnahme wählt der nächste Lauf neu | Neu | Q5g | F-01.04, F-09.06 | I | – | |
| F-09.10 | Altmodelle | Pickles unter `models/` (inkl. Prüfskript `models/MSFT/test/check_lstm_target_column.py`) | ✘ (Ordner liegt nur im Arbeitsverzeichnis) | Ordner `models/` ohne Archivierung löschen, nur nach Freigabe im Arbeitspaket; Start mit leerem `model_configs`/`model_versions` | Entfällt | Q6, Q6b, Q6e | F-09.03 | – | – | |
| F-09.11 | Prognose und Refit im Dashboard | `get_future_returns` beim Registrieren der Callbacks (`main:core/dashboard_adapter.py:854`), Refit als Nebeneffekt; Fallback `DummyModel` greift nie (9.3) | ✘ | entfällt; das Dashboard liest nur `forecasts` (zukünftige Renditen → Block C) | Entfällt | Q5a, Q7, 9.3 | – | – | – | |
### 10 Portfolio-Berechnung und -Optimierung
Codeverweise `main:core/dashboard_adapter.py` gelten nur für `main`; die Datei ist in `013` neu geschrieben. `core/portfolio_generator.py` ist in beiden Branches identisch [V].

| ID | Funktion | main | 013 | Ziel | Art | Basis | Abh. | Test | Abw. | AP |
|---|---|---|---|---|---|---|---|---|---|---|
| F-10.01 | Renditebasis des Portfolios | historische Renditen der Bestandteile im Slider-Zeitraum, erste Zeile verworfen, NaN → 0 (`_filter_time_range`, `_return_cleaning`, `main:core/dashboard_adapter.py:892-902, 1142-1158`); Assets mit kürzerer Historie gehen vor ihrem ersten Kurs mit Rendite 0 ein | ✘ | siehe K-17 | – | Q17h, Q17i, Q18a, Q18b | F-06.01, F-12.02 | U, R | – | |
| F-10.02 | Tägliche Portfoliorendite | `get_returns` = Σ Gewicht · Rendite, NaN zählt als 0 (`core/portfolio_generator.py:35-53`) | ✘ (nur Altcode) | unverändert im Portfolio-Modul ohne DB- und Dash-Zugriff; für historische Renditen | Übernehmen | Q2c, CLAUDE.md §5 | F-10.01 | U, R | – | |
| F-10.03 | Max-Sharpe-Optimierung | SLSQP, long-only `(0,1)`, Summe 1, Start Gleichgewichtung, Ergebnis auf 3 Stellen gerundet; `_annualized_return` = `(rets · w).sum().mean() · 252`, also Faktor T/n gegenüber der ann. Portfoliorendite; risikofreier Zins 0; `opt.success` wird nicht geprüft (`core/portfolio_generator.py:55-73, 172-200`) | ✘ (nur Altcode) | gleiches Verfahren; Zielfunktion über das Kennzahlenmodul (ann. Rendite = mean · 252, Vola über Kovarianz, `risk_free_rate`); Fehlerfälle siehe K-19 | Korrigieren | Q2, Q2a, Q2c | F-10.01, F-06.03–F-06.05 | U, R | A-19 | |
| F-10.04 | Min-Varianz-Optimierung | SLSQP wie oben, Zielfunktion sqrt(wᵀ Σ · 252 w) (`core/portfolio_generator.py:75-93, 151-170`), korrekt | ✘ (nur Altcode) | unverändert; Portfoliovolatilität als Matrixform der gemeinsamen Vola-Funktion im Kennzahlenmodul; Fehlerfälle siehe K-19 | Übernehmen | Q2, Q2c | F-10.01, F-06.04 | U, R | – | |
| F-10.05 | Gleichgewichtung | Portfoliotyp `get_equal_weights` (`core/portfolio_generator.py:117-122`) | ✘ (nur Altcode) | entfällt als Portfoliotyp; die Gleichgewichtung als Startwert der Optimierer (`_init_params`, `:19-33`) bleibt | Entfällt | Q20a | – | – | A-22 | |
| F-10.06 | Portfolio-Kennzahlen | `get_portfolio_performance`: Gesamtrendite, ann. Rendite, ann. Vola (9.1), Sharpe mit Zins 0, Korrelation zur Benchmark (`core/portfolio_generator.py:143-149`); je Portfoliotyp plus Benchmark-Zeile (`main:core/dashboard_adapter.py:973-995`) | ✘ (nur Altcode) | über das Kennzahlenmodul (F-06.03–F-06.05, F-06.07); Benchmark-Zeile bleibt | Anpassen | Q2, Q2a, Q2c, Q12 | F-10.02, F-06.03–F-06.07 | U, R | A-01 | |
| F-10.07 | Zukünftige Portfoliorendite | `get_future_returns` prognostiziert beim Dashboard-Start, Log-Renditen der Prognosereihe; Schritt 1 (letzter Ist-Kurs → erste Prognose) geht verloren; Assets ohne Prognose tragen 0 bei (`misc/utils.py:354-388`, `main:core/dashboard_adapter.py:854-859, 903, 956-970`) | ✘ | siehe K-18 | – | Q5g, Q7, Q9, Q19f, Q19i | F-07.09, F-10.02, F-13.01 | U, I | – | |
| F-10.08 | Ort der Portfoliologik | im Dashboard-Callback (`main:core/dashboard_adapter.py:877-1026`); `PortfolioConstruction.py` nicht lauffähig (PA §4.1) | ✘ | Portfolio-Modul ohne DB- und Dash-Zugriff; das Dashboard ruft es bei Bedarf auf; Ergebnisse werden nicht persistiert; Neuberechnung bei geänderter Auswahl oder geändertem Zeitraum | Anpassen | Q9, Q17i, CLAUDE.md §5 | F-10.02–F-10.04, F-10.06, F-10.07 | U | – | |
| F-10.09 | `PortfolioConstruction.py` | nicht Teil der Pipeline, nicht lauffähig | ✘ (nur Altcode) | entfällt | Entfällt | Q14 | – | – | – | |

### 11 Portfoliogewichte
| ID | Funktion | main | 013 | Ziel | Art | Basis | Abh. | Test | Abw. | AP |
|---|---|---|---|---|---|---|---|---|---|---|
| F-11.01 | Gewichte je Portfoliotyp | Min-Varianz, Max-Sharpe, Gleichgewichtung, Custom; Auswahl der Typen über `portfolio_checklist`, Gewichtstabelle (`main:core/dashboard_adapter.py:905-912, 935-949`); Typnamen aus `constant.json["port_keys"]` | ✘ | drei Typen: Min-Varianz, Max-Sharpe, Custom; Typnamen weiter aus `port_keys` (ohne `equal`) | Anpassen | Q20a | F-10.03, F-10.04, F-11.05 | U | A-22 | |
| F-11.02 | Tatsächliche Gewichte und Long-Positionen | `get_actual_invest`: Stückzahl `floor(investment · w / Kurs)`, angepasstes Gewicht, Betrag (`core/portfolio_generator.py:124-141`); je Portfoliotyp (`main:core/dashboard_adapter.py:914-933`); Kurs live (F-02.03) | ✘ (nur Altcode) | Logik unverändert; `investment` aus der Konfiguration; Kurs aus F-11.03; Asset ohne Kurs: keine Position, als fehlend gekennzeichnet, kein Abbruch | Anpassen | Q18e, Q17e | F-11.01, F-11.03 | U, R | A-08 | |
| F-11.03 | Letzter Kurs je Asset | Live-Abruf (`Visualization.py:70-79`, F-02.03) | ✘ | `close` (EUR) der neuesten Zeile je Asset in `price_features` mit Kursdatum, als Lese-View | Neu | Q18e, Q9 | F-04.01, F-13.01 | I | A-08 | |
| F-11.04 | Umschalter optimale / tatsächliche Gewichte | `weight_filter` steuert, welche Gewichte in Grafik, Kennzahlen und Gewichtstabelle eingehen (`main:core/dashboard_adapter.py:194-198, 935-943`) | ✘ | unverändert | Übernehmen | – | F-11.01, F-11.02 | U | – | |
| F-11.05 | Custom Weights | Eingabe je Bestandteil, `dcc.Store` (Sitzung), Umverteilung des Gewichts entfernter Titel zu gleichen Teilen mit Normierung, Validierungsanzeige (Toleranz 0,001); ungültige Summen gehen unnormiert in die Berechnung ein (`main:core/dashboard_adapter.py:719-852, 890`) | ✘ | Eingabe, Umverteilung und Anzeige wie `main`; Umverteilung als reine Funktion außerhalb des Callbacks; Umgang mit ungültiger Summe siehe K-19 | – | Q17h, CLAUDE.md §5 | F-12.07 | U, M | – | |
| F-11.06 | Ungenutzte Gewichtsfunktionen | `distribute_delta_additive`, `_normalize_custom_weights`, `_validate_custom_weights`, `_get_matching_keys` (`main:core/dashboard_adapter.py:689-717, 1160-1196`), `PortfolioGenerator.get_custom_weights` (`core/portfolio_generator.py:95-115`): definiert, nie aufgerufen [V] | ✘ (nur Altcode) | nicht übernommen | Entfällt | Q14 | – | – | – | |

### 12 Dashboard
| ID | Funktion | main | 013 | Ziel | Art | Basis | Abh. | Test | Abw. | AP |
|---|---|---|---|---|---|---|---|---|---|---|
| F-12.01 | App-Einstieg und Struktur | `Visualization.py` lädt Dateien, holt Namen und Kurse live (`Visualization.py:28-47, 70-79, 81-157`); eine Klasse für Layout, Callbacks und Berechnung (`main:core/dashboard_adapter.py`, 1441 Z.) | ◐ `app.py:14-31`, `dashboard/layout.py`, `dashboard/callbacks.py`, `core/dashboard_adapter.py`; nur Market-Section, `build_portfolio_section` liefert `None` (`dashboard/layout.py:66-67`) | Struktur aus `013`: Layout, Callbacks je Sektion, Dashboard-Adapter (Datenzugriff über Views und Cache), Fachlogik in Kennzahlen-, Portfolio- und Strategie-Modul; kein Yahoo-Zugriff, kein Training; Layout als Funktion, damit ein neuer Datenstand ohne Neustart sichtbar wird | Anpassen | Q5a, Q9, Q18e, CLAUDE.md §5, 9.7 | F-13.02 | I, M | – | |
| F-12.02 | Globale Asset-Auswahl | – (Ticker aus `parameter.json`; Checkliste nur im Portfolio) | ✘ (`load_active_assets` unfertig und ungenutzt, `dashboard/layout_data.py:6-22`) | Mehrfachauswahl oben, Eingang für alle Sektionen; zeigt den Anzeigenamen, speichert den Ticker in `dcc.Store(storage_type="local")`; Vorbelegung alle Assets außer Benchmark; Abgleich mit vorhandenen Assets; neue Assets nicht automatisch ausgewählt; Benchmark nicht auswählbar | Neu | Q17f, Q17g, Q16 | F-01.03, F-01.07, F-13.01 | U, M | – | |
| F-12.03 | Zeitraumregler | drei Regler (Market, Portfolio, Technical) über den Positionsindex der Datumsachse, Jahresmarken (`main:core/dashboard_adapter.py:1083-1093, 1142-1149`) | ⚠ ein Regler (Market) auf Unix-Zeitstempeln, Umrechnung mit `datetime.fromtimestamp` (lokale Zeitzone), Wertebereich einmalig beim Start (`dashboard/layout_data.py:24-56`, `core/dashboard_adapter.py:126-131`) | siehe K-21 | – | Q9, 9.7 | F-13.02 | U | – | |
| F-12.04 | Market: kumulierte Renditen | `cumulate_returns` (Startwert 1000), `ffill` nur für die Grafik (`main:core/dashboard_adapter.py:571-584`) | ◐ inline `cumsum().apply(np.exp) · 1000`, ohne `ffill`, Pivot auf `assets.name`, Filter `active_flag` (`core/dashboard_adapter.py:35-60, 95-124`) | über F-06.06; Assets der globalen Auswahl ohne Benchmark; Schlüssel Ticker, Beschriftung Anzeigename; `ffill` nur in der Darstellung | Anpassen | Q2c, Q16, Q17f, Q18b | F-06.06, F-12.02, F-12.03, F-13.02 | U, M | A-06 | |
| F-12.05 | Market: Performance-Tabelle | Gesamtrendite, ann. Rendite, ann. Vola je Asset (`main:core/dashboard_adapter.py:596-608`) | ◐ gleiche Kennzahlen mit Altfunktionen (`core/dashboard_adapter.py:62-75`) | über das Kennzahlenmodul; Assets der globalen Auswahl | Anpassen | Q2, Q2c, Q17f | F-06.03, F-06.04, F-12.02, F-12.03 | U, R | A-01, A-06 | |
| F-12.06 | Market: Korrelationsmatrix | `returns.corr()` im Callback (`main:core/dashboard_adapter.py:586-594`) | ◐ in `build_corr_heatmap` (`core/dashboard_adapter.py:77-93`) | Berechnung über F-06.07, Figur getrennt; Assets der globalen Auswahl | Anpassen | Q17f, Q17i | F-06.07, F-12.02, F-12.03 | U, M | A-06 | |
| F-12.07 | Portfolio: Bedienelemente | `weight_filter`, `portfolio_constituents` (vorbelegt alle Assets), Custom-Eingaben, `portfolio_checklist`, Regler, `portfolio_dropdown` (`main:core/dashboard_adapter.py:187-251`); ohne Bestandteile liefert der Callback 3 statt 4 Ausgaben (`:886-887`) | ✘ (Stub) | wie `main`; `portfolio_constituents` bietet nur die Assets der globalen Auswahl an; ohne Bestandteile leere Ausgaben für alle Elemente | Korrigieren | Q17h | F-12.02, F-12.03 | M | A-20 | |
| F-12.08 | Portfolio: Grafik und Tabellen | historische (durchgezogen) und zukünftige (gestrichelt) kumulierte Portfoliorendite je Typ plus Benchmark; Kennzahlentabelle mit Benchmark-Zeile; Gewichtstabelle; Long-Positionen je gewähltem Typ (`main:core/dashboard_adapter.py:951-1026`) | ✘ | wie `main`; Long-Positionen zusätzlich mit Kursdatum je Asset; Assets ohne Kurs gekennzeichnet | Anpassen | Q18e, Q5g | F-10.02, F-10.06, F-10.07, F-10.08, F-11.01–F-11.05, F-12.07 | I, M | A-08 | |
| F-12.09 | Backtesting-Sektion | Asset-Dropdown (alle Assets), Checkliste aller Modelltypen, Out-of-Sample-Prognosen vs. Kurs, Tabelle RMSE/MAE/MAPE (`main:core/dashboard_adapter.py:253-279, 621-677`) | ✘ | nur Assets der globalen Auswahl mit Prognosen; nur das aktive Modell: Holdout der aktiven Version und die zum jeweiligen Zeitpunkt aktiven `future`-Prognosen gegen Ist-Kurse; Tabelle mit Holdout-Kennzahlen (`model_versions`) und Out-of-Sample-Kennzahlen bei Bedarf; Bewertungshorizont und optional Modellherkunft (`origin`) anzeigen | Anpassen | Q7, Q7b, Q7c, Q17f, Q19e, Q19i | F-08.02, F-08.03, F-08.05, F-12.02, F-13.01 | I, M | A-14, A-21 | |
| F-12.10 | Technical: Kurs und optimierte SMAs | Kurs mit SMA1/SMA2 aus `moving_averages.csv`, Titel mit ann. und Gesamtrendite im Zeitraum (`main:core/dashboard_adapter.py:344-436`) | ✘ | Kurs nach `quote_id` mit `sma_opt_short/long` aus `price_features`, Fensterlängen aus `ma_strategy`; Renditen im Titel über das Kennzahlenmodul aus `daily_returns`; Asset ohne Optimierungsergebnis: nur Kurs | Anpassen | Q4, Q4c, Q18d | F-05.06, F-06.03, F-12.02, F-12.03 | U, M | A-07 | |
| F-12.11 | Technical: MA-Strategie | Markt- vs. Strategierendite und Position aus `moving_averages.csv`, Outperformance aus `optimal_moving_averages.csv` im Titel (`main:core/dashboard_adapter.py:437-481`) | ✘ | Position und kumulierte Renditen bei Bedarf über F-05.04, Outperformance aus `ma_strategy`; Darstellung wie `main` | Anpassen | Q4, Q4c | F-05.04, F-05.06, F-12.10 | U, M | – | |
| F-12.12 | Technical: Rendite-Histogramm | Tagesrenditen des Assets über die gesamte Historie, unabhängig vom Regler (`main:core/dashboard_adapter.py:383, 482-491`) | ✘ | unverändert | Übernehmen | – | F-06.01, F-12.02 | M | – | |
| F-12.13 | Technical: Fundamentaldaten | Balken je Kennzahl für das gewählte Asset, Checkliste der Kennzahlen, leere Daten protokolliert (`main:core/dashboard_adapter.py:494-526`) | ✘ | aus der EUR-Tabelle (D-08), Kennzahlen aus der Konfiguration; Asset ohne Daten: leere Grafik mit Hinweis | Anpassen | Q10, Q17e | F-14.03, F-12.02 | M | – | |
| F-12.14 | Technical: Stock-Infos | gruppierte Balken je Kennzahl über alle Ticker (`main:core/dashboard_adapter.py:527-551`) | ✘ | neuester Wert je Asset und Kennzahl für die Assets der globalen Auswahl | Anpassen | Q11, Q17f | F-14.05, F-12.02 | M | A-02 | |
| F-12.15 | Tabellen-Styling | zentraler Callback für vier Tabellen: divergierende Skala (7 Stufen), Heatbars, Volatilitätsskala (`main:core/dashboard_adapter.py:67-110, 1028-1070, 1199-1441`) | ◐ `PerformanceTableStyler` nur für die Market-Tabelle, vereinfacht (`dashboard/styles/table_styles.py:5-62`) | siehe K-20 | – | CLAUDE.md §5 | – | M | – | |
| F-12.16 | Anzeige Datenstand | – | ✘ | optional: Datenstand aus `pipeline_runs.finished_at` (Entscheidung bei der Umsetzung); das Kursdatum der Long-Positionen ist Pflicht (F-12.08) | Neu | Q9a | F-X.04 | M | – | |

### 13 Dashboard-Cache und Datenaktualisierung
| ID | Funktion | main | 013 | Ziel | Art | Basis | Abh. | Test | Abw. | AP |
|---|---|---|---|---|---|---|---|---|---|---|
| F-13.01 | Lese-Views | – (Dateien) | ✘ (`sql/dashboard/` leer und nicht versioniert) | Views in `sql/dashboard/` (versioniert) für wiederkehrende Joins: Renditen mit Asset-Stammdaten ohne Asset-Filter, letzter Kurs je Asset (F-11.03), aktive Modellversion je Asset, Backtest (F-08.05); Anzeigename aus `display_name_field` mit Ersatzregel an genau einer Stelle | Neu | Q9, Q16, Q17 | F-X.01, F-01.07 | I | – | |
| F-13.02 | Cache im Prozess mit Datenstand | Dateien beim Start geladen, Neustart für neue Daten | ◐ `lru_cache` auf der Instanzmethode, nie invalidiert (`core/dashboard_adapter.py:95-96`); Reglerwerte einmalig (`dashboard/layout_data.py:24`) | Cache im Dashboard-Adapter je Asset mit Schlüssel aus der `run_id` des letzten erfolgreichen Laufs (beide Pipelines); neue `run_id` → einmaliges Neuladen, alte Einträge verworfen; Auswahl wird nach dem Cache angewendet; kein Neustart nötig | Anpassen | Q9, Q17i, Q19e, 9.7 | F-X.04, F-13.01 | U, I | – | |
| F-13.03 | Datenaktualisierung | Neulauf aller Skripte, Datenabruf nur mit `get_data` (`RunPipeline.py:8-24`) | ⚠ Voll-Reset aller Tabellen bei `env == "dev"` (`db/init_tables.py:5-6`), sonst `INSERT OR IGNORE` | manueller Lauf von `run_pipeline.py`: Voll-Abruf und Upsert, abgeleitete Tabellen je Asset ersetzt, Historientabellen nie gelöscht; idempotent; `get_data` siehe K-22 | Anpassen | Q8, Q8c | F-X.01–F-X.03 | I | – | |

### X Querschnitt
| ID | Funktion | main | 013 | Ziel | Art | Basis | Abh. | Test | Abw. | AP |
|---|---|---|---|---|---|---|---|---|---|---|
| F-X.01 | Schema-Initialisierung und Reset | – (`db/data.db` nur eingecheckt) | ◐ `init_tables.run` führt `sql/schema` und `sql/dashboard` aus, Reset bei `env == "dev"`, liest `"Parameter.json"` (`db/init_tables.py:5-15`); `drop_all_tables` über `sqlite_master`/`PRAGMA` (`misc/schema_utils.py:10-28`); eine SQL-Anweisung je Datei, mehrere schlagen fehl (`misc/schema_utils.py:47`, [V] mit In-Memory-DB geprüft) | `CREATE … IF NOT EXISTS` für alle Tabellen, Indizes und Views (versioniert); kein automatischer Reset, `env` entfällt; Reset nur per Wartungsbefehl; Tabellen über `sqlalchemy.inspect`; Schemaänderungen bestehender Tabellen (D-01, D-02, D-04, D-05) durch einmaligen Neuaufbau der Roh- und abgeleiteten Tabellen | Anpassen | Q8, Q8a, Q12, Q16a, 9.6 | – | I | – | |
| F-X.02 | Upsert und Ersetzen je Asset | – | ⚠ `INSERT OR IGNORE` (`pipeline/ingest_raw_prices.py:31`, `pipeline/process_prices.py:123, 135`), `write_sql` ohne Konfliktbehandlung (`misc/schema_utils.py:64-71`) | gemeinsame Hilfsfunktionen: Upsert `INSERT … ON CONFLICT (…) DO UPDATE` für Roh- und Historientabellen; Ersetzen je Asset in einer Transaktion für abgeleitete Tabellen; portables SQL | Anpassen | Q8, Q12 | F-X.01 | U, I | – | |
| F-X.03 | Orchestrierung Datenpipeline | `RunPipeline.py` startet Skripte per `subprocess` ohne Fehlerprüfung (`RunPipeline.py:8-24`) | ◐ `run_pipeline.py` mit `run_step`, Abbruch beim ersten Fehler, vier Schritte (`run_pipeline.py:4-23`) | `run_pipeline.py`: Schema → Assets und Stammdaten (ein `.info` je Asset, Stock-Infos) → Rohpreise → FX → Fundamentaldaten roh → `process_prices` → MA-Strategie → Fundamentaldaten EUR; fehlende Daten je Asset protokolliert, kein Abbruch; Schrittfehler → Lauf `failed`; Lauf in `pipeline_runs` mit `pipeline = 'data'` | Anpassen | Q8, Q8c, Q9, Q17a, Q17e, Q19e | F-X.01, F-X.02, F-X.04 | I | – | |
| F-X.04 | Laufprotokoll `pipeline_runs` | – | ✘ | eine Zeile je Lauf: `run_id`, `pipeline` (`data`/`forecast`), `started_at`, `finished_at`, `status` (`running`/`success`/`failed`); geschrieben von beiden Einstiegspunkten; Vorbedingung der Forecast-Pipeline: erfolgreicher Datenlauf | Neu | Q9, Q19e, Q12 | F-X.01 | U, I | – | |
| F-X.05 | Konfiguration `parameter.json` / `constant.json` | eine globale Datei für alle Skripte, über `read_json` je Modul gelesen | ◐ gleiche Datei; `ma_short`/`ma_long` ergänzt | Umbau nach den Entscheidungen: entfallen `env`, `base_end`, `sma_short`/`sma_long`, `refit_epochs`, `use_hp_tuning`, `use_model_training` und die globalen Modellparameter; `model_start` wird zu `data_start` im Block der Modell-Standardwerte, je Konfiguration überschreibbar; `base_start` bleibt Start des Datenabrufs; neu `display_name_field`, `risk_free_rate`, Prognose-Tickerliste, MA-Grid-Grenzen, Modell-Standardwerte mit Konfigurationsliste und Tuning-Suchraum; `constant.json`: `datamodel` und `columns` entfallen, `dashboard`, `fundamentals`, `port_keys` (ohne `equal`) bleiben | Anpassen | Q2a, Q4, Q5g, Q8a, Q14, Q16, Q18a, Q18f, Q18g, Q19d, Q19e, Q19h, Q20a | – | U | – | |
| F-X.06 | Konfigurationsvorlage und Prüfung | – (`parameter.json` gitignored, keine Prüfung) | ✘ | siehe K-22 | – | 9.8 | F-X.05 | U | – | |
| F-X.07 | Einstiegspunkte: Umgebung und Logging | Logging über den Import von `core/logging_config` | ◐ `load_dotenv` nur in `app.py`, `run_pipeline.py` setzt `DB_TYPE` voraus; Logging nur indirekt über Importe konfiguriert (PA §3.4, 9.6) | siehe K-23 | – | 9.6 | – | I | – | |
| F-X.08 | Test-Infrastruktur | keine Tests | ✘ (kein `pytest`; `requirements.txt` UTF-16, ohne `SQLAlchemy`, `python-dotenv`) | siehe K-23 | – | CLAUDE.md §8, 9.8, H-01, H-02 | F-X.01 | – | – | |
| F-X.09 | Altcode-Bereinigung | – | Altcode unverändert im Arbeitsverzeichnis | abschließendes Arbeitspaket nach grünen Regressionstests: Abhängigkeitsprüfung, dann Löschung der Altteile aus Kap. 4 nur nach Freigabe | Entfällt | Q14, Q6e | alle übrigen Zeilen | R | – | |

---

## 2. Datenobjekt-Matrix

Kategorie nach Q8: **roh** (Upsert) · **abgeleitet** (je Asset neu berechnet) · **Historie** (nie gelöscht) · Stammdaten · View · Datei · Browser (nur im Dashboard, nicht in der DB).
Schema bezogen auf `013`. Tabellennamen mit „(Name offen)“ werden bei der Umsetzung festgelegt.

| ID | Objekt | Kategorie | Schema | Erzeuger | Verbraucher | Basis | Bemerkung |
|---|---|---|---|---|---|---|---|
| D-01 | `assets` | Stammdaten (Upsert) | geändert: − `name`, − `active_flag`, + `forecast_flag`, + `quote_type` | F-01.01–F-01.04 | alle Bereiche | Q5g, Q16a, Q17b | |
| D-02 | `raw_prices` | roh | Semantik geändert: Originalwährung | F-03.01 | F-04.01 | Q3, Q8 | Upsert statt `INSERT OR IGNORE` |
| D-03 | `fx_rates` | roh | neu | F-03.02 | F-04.01, F-14.03 | Q3, Q3c | `rate_to_base` = EUR je Einheit Fremdwährung; Währungen und Zeitraum nach Q18h |
| D-04 | `price_features` | abgeleitet | geändert: − `price`, + `open`/`high`/`low`/`close`/`adj_close` (EUR), + `volume`, + `sma_opt_short`/`sma_opt_long`; unverändert: `sma_short`, `sma_long`, `ema_short`, `ema_long`, `rsi`, `macd`, `atr`, `obv` | F-04.01, F-05.01–F-05.03, F-05.06 | F-06.01, F-07.01, F-08.05, F-11.03, F-12.10, F-13.01 | Q3b, Q4 | `sma_opt_*` werden vom Strategie-Schritt nach `process_prices` geschrieben |
| D-05 | `return_features` | abgeleitet | geändert: `return` → `daily_returns`; unverändert: `return_vola` | F-06.01, F-06.02 | F-05.04, F-06.03–F-06.07, F-07.01, F-10.01, F-12.04–F-12.06, F-12.12, F-13.01 | Q12 | |
| D-06 | `ma_strategy` | Historie (je Asset überschrieben) | neu | F-05.06 | F-12.10, F-12.11 | Q4, Q4c | |
| D-07 | Fundamentaldaten roh (Name offen) | roh | neu | F-14.02 | F-14.03 | Q10b | Long-Format, `reported_currency` |
| D-08 | Fundamentaldaten EUR (Name offen) | abgeleitet | neu | F-14.03 | F-12.13 | Q10b | |
| D-09 | Stock-Infos (Name offen) | Historie | neu | F-14.05 | F-12.14 | Q11 | Dashboard zeigt den neuesten Wert je Asset |
| D-10 | `model_configs` | Historie | neu | F-09.01, F-07.07 | F-07.01, F-09.04–F-09.06 | Q5d, Q6c, Q19e | `name`, `fingerprint`, `is_active`, `origin`, `seed`, Tuning-Metadaten |
| D-11 | `model_versions` | Historie | neu | F-08.02, F-09.02, F-09.05–F-09.07, F-09.09 | F-07.09, F-08.05, F-09.04, F-09.06, F-09.08, F-12.09, F-13.01 | Q5d, Q7c, Q19i | Bewertungshorizont `prediction_days` je Version |
| D-12 | `forecasts` | Historie | neu | F-07.09, F-08.01 | F-08.05, F-10.07, F-12.09 | Q7, Q7a | Index (`asset_id`, `kind`, `target_date`) |
| D-13 | `pipeline_runs` | Historie | neu | F-X.04 (über F-X.03, F-07.10) | F-13.02, F-12.16, F-07.10 (Vorbedingung) | Q9, Q19e | Spalte `pipeline` (`data` / `forecast`) |
| D-14 | Views in `sql/dashboard/` | View | neu | F-13.01, F-08.05 | F-10.07, F-11.03, F-12.02, F-12.04–F-12.14, F-13.02 | Q9, Q16 | versioniert; eine Anweisung je Datei (F-X.01) |
| D-15 | Modellartefakte `models/<TICKER>/<model_id>/` | Datei | neu (ersetzt Pickles) | F-09.03, F-07.06, F-08.04 | F-07.08, F-09.08 | Q5, Q6 | |
| D-16 | Asset-Auswahl im Browser (`dcc.Store`, `local`) | Browser | neu | F-12.02 | F-12.04–F-12.14 | Q17f, Q17g | keine DB-Tabelle; speichert Ticker |
| D-17 | Custom Weights (`dcc.Store`, Sitzung) | Browser | neu (wie `main`) | F-11.05 | F-11.01, F-12.08 | Q17h | keine DB-Tabelle |

---

## 3. Abweichungsregister (bewusste Abweichungen von `main`)

| ID | Thema | main | Ziel | Basis | Folge für den Test |
|---|---|---|---|---|---|
| A-01 | Annualisierte Volatilität | sqrt(std · 252) | std · sqrt(252); Sharpe mit `risk_free_rate` | Q2, Q2a | Vola und Sharpe gegen die korrigierte Formel; Gesamt- und ann. Rendite weiterhin gegen `main` |
| A-02 | Stock-Infos | ein fehlendes Feld leert die ganze Tabelle; nur aktueller Stand | ein fehlender Wert ergibt keine Zeile; Historie je Lauftag | Q11 | keine Referenz (H-01); U mit synthetischen Fällen |
| A-03 | Fundamentaldaten in EUR | nur `int`-Werte umgerechnet, FX-Download am Berichtstag | alle Kennzahlen, FX aus `fx_rates` mit ffill | Q3, Q10 | keine Referenz (H-01); U mit synthetischen Fällen |
| A-04 | Vorlauf der Indikatoren | Indikatoren ab `model_start` berechnet | Indikatoren über die gesamte Historie ab `base_start` | PA §6.3 | Vergleich erst nach der Vorlaufphase; OBV nur über Tagesdifferenzen; MACD mit Toleranz |
| A-05 | Asset-Umfang | Fundamentaldaten, Stock-Infos und MA-Strategie nur für die Tickerliste ohne Benchmark | alle Assets in `assets` einschließlich Benchmark; MA-Strategie für alle Assets ohne Benchmark, auch für Ticker, die nicht mehr in der Liste stehen | Q17a, Q10d, Q18d | Vergleich nur für Assets, die in den Referenzdateien vorkommen |
| A-06 | Handelskalender | gemeinsames Werktagsraster; Rendite am Feiertag und am Folgetag NaN, Kursbewegung über die Lücke geht verloren (LYP6.DE: Gesamtrendite 29,8 % statt 36,1 %) | echte Handelstage je Asset; `base_end` entfällt | Q18a | F-06.01 nur auf Tagen ohne Lücke in `t` und `t-1`; F-06.03, F-06.04, F-06.07 gegen eine auf echten Handelstagen neu berechnete Referenz mit Toleranz |
| A-07 | MA-Strategie bei kurzer Historie | Reihe kürzer als SMA2: leere Backtests, Outperformance 0 für alle Kombinationen, 20/180 wird als „optimal“ ausgegeben | Optimierung wird übersprungen und protokolliert; keine Zeile in `ma_strategy` | Q18d | U mit synthetisch kurzer Reihe; R nur für Assets mit ausreichender Historie |
| A-08 | Kurs für Long-Positionen | Live-Abruf bei Yahoo beim Dashboard-Start (`quote_id`, aktueller bzw. vorheriger Werktag) | `close` (EUR) der neuesten Zeile je Asset in `price_features`, mit Kursdatum | Q18e | Stückzahl-Logik gegen `data/processed/portfolio_long_position.pkl` mit Kursen aus `AMOUNT / LONG_POSITION` (nur Positionen > 0); kein Vergleich der Kursquelle |
| A-09 | MA-Grid-Bewertungsfenster | jede Kombination ab der eigenen SMA2 bewertet, Ranking über unterschiedliche Zeiträume | gemeinsames Fenster ab der längsten SMA2 des Grids | Q18g | F-05.04 je Kombination gegen `main`; F-05.05 gegen einen Nachbau mit gemeinsamem Fenster, nicht gegen `optimal_moving_averages.csv` (Optimum weicht bei 14 von 36 Assets ab) |
| A-10 | Fehlender FX-Kurs | Währung ohne Eintrag in `exchange_rates.json`: Faktor 1, Werte bleiben unbemerkt in Fremdwährung; fehlgeschlagener Download bricht ab | Ticker per Regel plus Ausnahmen; ohne Kurs protokollieren, EUR-Werte NaN | Q18h | U mit synthetischer Währung ohne Kurs; keine Referenz (H-01) |
| A-11 | Zielspalte der Prognose | Prognose und RMSE aus Spalte 0 (RSI, sobald Features genutzt werden); Zielscaler nur zufällig auf dem Kurs | benannte Zielspalte = Kurs nach `quote_id`; ein Scaler je Spalte | Q1, 9.2 | kein Gleichheitsvergleich der Prognosewerte; U: Zielwert stammt aus der Kursspalte, unabhängig von der Spaltenreihenfolge |
| A-12 | Modellversionen und Auswahl | Refit überschreibt das Pickle, RMSE bleibt veraltet; Auswahl über den gespeicherten RMSE aller Pickles je Klasse | neue Version je Fit durch Neutraining (kein Weitertraining) mit neu berechnetem RMSE/MAE/MAPE; Auswahl nur unter den neuesten Versionen mit aktuellem Datenstand auf demselben Fenster | Q5, Q5e, Q7c, Q19d | I: Refit erzeugt eine neue Zeile, Vorgänger unverändert; gleiche Konfiguration, Daten und Seed → gleiche Kennzahlen mit Toleranz; Auswahl per SQL gegen synthetische Metadaten |
| A-13 | Full-Fit | die neuesten `prediction_days + sequence_length` Tage fließen nie ins Training | ausgewähltes Modell wird zusätzlich auf allen Daten trainiert | Q5f | I: `data_end` der Full-Fit-Version = letzter Datentag; Kennzahlen der bewerteten Version übernommen |
| A-14 | Out-of-Sample-Backtest | nur über ein `base_end` in der Vergangenheit, Kurse live abgerufen | persistierte `future`-Prognosen ⋈ Ist-Kurse aus `price_features` | Q7, Q18a | keine Referenz (Prognosen aus `main` wegen A-11 nicht vergleichbar, Q6d); I mit synthetischen Prognosen |
| A-15 | Holdout-Ausrichtung | Prognose ab Ende des Validierungssets, verglichen mit den letzten `prediction_days` Tagen → Versatz um `sequence_length` Tage | Kontext = erste `sequence_length` Holdout-Tage, Vergleich mit den letzten `prediction_days` Tagen | Q19a | U: synthetische Reihe mit „perfektem“ Prognostiker ergibt RMSE = 0; kein Vergleich mit dem RMSE aus `main` |
| A-16 | Datenbasis des Scalers | Fit auf allen Daten einschließlich Holdout | Bewertungsversion: Fit nur auf Train; Full-Fit: alle Daten | Q19b | U: Scaler-Parameter gegen die Kennzahlen des jeweiligen Datenteils |
| A-17 | Netzaufbau | `drop_rates_recurrent` und `dense_activation` wirkungslos; stille Ersatzwerte bei zu kurzen Listen | alle konfigurierten Hyperparameter wirken; fehlerhafte Konfiguration wird abgelehnt | Q19c | U: Schichtparameter gegen die Konfiguration; kein Vergleich mit Modellen aus `main` |
| A-18 | Zuordnung Prognose ↔ Ist-Kurs | Werktagsachse; nach jedem Börsenfeiertag Versatz um einen Tag | Schritt h ↔ h-ter tatsächlicher Handelstag nach `as_of_date`; `target_date` (`future`) nur Anzeige | Q19f | I: synthetische Kurse mit Feiertag im Horizont |
| A-19 | Max-Sharpe-Zielfunktion | ann. Rendite in der Zielfunktion = `(rets · w).sum().mean() · 252`, um den Faktor T/n zu groß; bei Zins 0 ohne Wirkung auf die Gewichte | Zielfunktion über das Kennzahlenmodul (mean · 252) mit `risk_free_rate` | Q2a, Q2c | R: Gewichte bei `risk_free_rate` 0 gegen `main` mit Toleranz (gleiche Renditebasis vorausgesetzt, K-17); U: Zielfunktion = Sharpe der Kennzahlenfunktion |
| A-20 | Portfolio ohne Bestandteile | Callback liefert 3 statt 4 Ausgaben (Fehler im Dashboard) | leere Ausgaben für alle Elemente | Q17h | M |
| A-21 | Backtesting-Sektion | alle Modelltypen nebeneinander, Auswahl per Checkliste | nur das aktive Modell (Holdout der aktiven Version, zum jeweiligen Zeitpunkt aktive `future`-Prognosen) | Q7b | I mit synthetischen Versionen; M |
| A-22 | Portfoliotyp Gleichgewichtung | vier Portfoliotypen einschließlich Gleichgewichtung | drei Typen (Min-Varianz, Max-Sharpe, Custom); Gleichgewichtung nur noch als Startwert der Optimierer | Q20a | Vergleich mit `main` nur für die verbleibenden Typen; M |

---

## 4. Altcode-Ablösung

Verbleib: **ersetzt** (Funktion wandert an die Zielstelle, Altteil wird bereinigt) · **angepasst** (Modul bleibt, wird geändert) · **entfällt**.

| Altteil | Verbleib | Ziel-ID |
|---|---|---|
| `GetAndProcessData.get_merged_quotes` | ersetzt | F-02.01, F-03.01, F-04.02 |
| `GetAndProcessData.get_daily_stock_data` | ersetzt | F-02.01, F-03.01 |
| `GetAndProcessData.get_fundamentals`, `drop_duplicate_fundamental_cols` | ersetzt | F-14.01, F-14.02 |
| `GetAndProcessData.get_stock_infos` | ersetzt | F-14.04 |
| `DataAnalysis.vectorized_backtesting`, `ma_optimization`, `get_moving_averages` | ersetzt | F-05.04, F-05.05 |
| `DataAnalysis.concat_dict_to_df`, Skriptteil `__main__` | entfällt / ersetzt | – / F-05.06 |
| `ForecastModeling.feature_engineering` (Indikatoren, Vola) | ersetzt | F-05.03, F-06.02, F-07.01 |
| `FinanceAdapter.get_trade_data`, `_download_data` | angepasst | F-02.01 |
| `FinanceAdapter._quote_converter` | ersetzt | F-04.01 |
| `FinanceAdapter._fundamental_converter` | ersetzt | F-14.03 |
| `FinanceAdapter.get_fundamental`, `_establish_fmb_connection` | angepasst | F-14.01 |
| `FinanceAdapter.get_stock_infos`, `get_company_name` | angepasst / ersetzt | F-01.02, F-14.04 |
| `FinanceAdapter.get_last_quote` | entfällt | F-02.03 |
| Importe `alpha_vantage`, `bs4` in `core/finance_adapter.py` | entfällt | Bereinigung (Q14) |
| `misc/utils.calculate_returns`, `calc_total_return`, `calc_annualized_mean_return`, `cumulate_returns` | ersetzt | F-06.01, F-06.03, F-06.06 |
| `misc/utils.calc_annualized_vola` | ersetzt | F-06.04 |
| `misc/utils.rename_dataframe`, `rename_dictionary` | ersetzt | F-01.07 |
| `misc/utils.rename_yfcolumns` | ersetzt | F-03.01 |
| `misc/utils.harmonize_tickers` | entfällt | F-04.04 |
| `misc/utils.ts_train_test_split` | ersetzt | F-05.05 |
| `misc/utils.get_business_day`, `get_last_business_day` | angepasst | F-02.01 |
| `pipeline/process_prices.clean_data` | entfällt | F-04.03 |
| `config/exchange_rates.json` | angepasst (nur noch Ausnahmen zur Ticker-Regel) | F-02.02 |
| Parameter `sma_short`/`sma_long` in `parameter.json` | entfällt | F-05.01 (Umsetzung mit F-X.05) |
| `ForecastModeling.merge_features`, `data_cleaning`, `filter_model_featuers` | ersetzt | F-07.01 |
| `ForecastModeling.get_feature_scaler` | ersetzt | F-07.02 |
| `ForecastModeling.model_building`, Skriptteil `__main__` | ersetzt | F-07.10 |
| `ForecastModeling.model_backtesting` | ersetzt | F-08.05, F-08.06 |
| `core/base_model.py` (`BaseModel`) | angepasst | F-07.02, F-07.03, F-09.02 |
| `OneStepLSTM.preprocess_data`, `build_model`, `train`, `_create_sequences` | angepasst | F-07.02, F-07.04–F-07.06 |
| `OneStepLSTM.hyperparameter_tuning`, `_build_model_hp`; Import `kerastuner` (→ `keras_tuner`) | angepasst | F-07.07 |
| Parameter `use_hp_tuning` in `parameter.json` | entfällt | F-07.07 (ersetzt durch Option der Forecast-Pipeline) |
| `OneStepLSTM.evaluate` | angepasst | F-08.01, F-08.02 |
| `OneStepLSTM.predict`, `_predict` | angepasst | F-07.08 |
| `OneStepLSTM._new_data_check`, `_refit_model` | ersetzt | F-09.04, F-09.05 |
| `MultiStepLSTM`, `ArimaModel`, `DummyModel`; Import `pmdarima` | entfällt | F-07.11 (`requirements.txt` bei der Umsetzung, Q13) |
| `misc/utils.get_best_modelid` | ersetzt | F-09.06 |
| `misc/utils.get_latest_modelid` (ungenutzt) | entfällt | – |
| `misc/utils.get_future_returns` | entfällt | F-09.11 (zukünftige Renditen aus `forecasts`: Block C) |
| `misc/utils.get_log_path` | angepasst | F-07.06 |
| `misc/utils.create_in_pred_fig`, `plot_to_image` | angepasst | F-08.04 |
| `FileAdapter.save_model`, `load_model` | ersetzt | F-09.03 |
| Parameter `refit_epochs` in `parameter.json` | entfällt | F-09.05 (Umsetzung mit F-X.05) |
| Globale Modellparameter `model`, `target_col`, `feature_cols`, `model_start`, `train_ratio`, `scaler`, `sequence_length`, `patience`, `epochs`, `batch_size`, `n_layers`, `neurons`, `drop_rates`, `drop_rates_recurrent`, `dense_activation` | ersetzt | F-09.01 (Standardwerte + Konfigurationsliste; Umsetzung mit F-X.05) |
| Parameter `use_model_training` | entfällt | F-07.10 (ersetzt durch den eigenen Einstiegspunkt der Forecast-Pipeline) |
| Ordner `models/` (Altmodelle) | entfällt | F-09.10 |
| `core/portfolio_generator.py` (`get_returns`, `get_max_sharpe_weights`, `get_min_var_weights`, `get_actual_invest`, `get_portfolio_performance`, Zielfunktionen) | ersetzt (Portfolio-Modul) | F-10.02–F-10.06, F-11.02 |
| `PortfolioGenerator.get_custom_weights` | entfällt | F-11.06 |
| `PortfolioGenerator.get_equal_weights`; Schlüssel `equal` in `constant.json["port_keys"]` | entfällt | F-10.05 (Q20a) |
| `PortfolioConstruction.py` | entfällt | F-10.09 |
| `Visualization.py` (inkl. `get_tick_mapping`, `get_actual_quotes`, `transform_df`, `transform_dict`) | entfällt | F-12.01, F-11.03, F-01.07 |
| `RunPipeline.py` | entfällt | F-X.03 |
| Parameter `get_data` | entfällt (vorgeschlagen, K-22) | F-13.03 |
| Parameter `env` | entfällt | F-X.01 (Q8a) |
| `core/dashboard_adapter.py` (`013`): Importe der Altfunktionen (`rename_*`, `calc_*`, `cumulate_returns`, `get_future_returns`), `lru_cache` auf `_load_pivot_returns`, Filter `active_flag` | angepasst | F-12.04–F-12.06, F-13.02 |
| `dashboard/layout_data.load_active_assets` | entfällt | F-12.02 |
| `dashboard/layout_data.load_slider_values` | angepasst | F-12.03, F-13.02 |
| `dashboard/styles/table_styles.PerformanceTableStyler` | angepasst | F-12.15 |
| `db/init_tables.py` | angepasst | F-X.01 |
| `misc/schema_utils.drop_all_tables`, `init_schema`, `write_sql` | angepasst | F-X.01, F-X.02 |
| `run_pipeline.py` | angepasst | F-X.03 |
| `core/logging_config.py` | angepasst | F-X.07 |
| `config/constant.json`: Abschnitte `datamodel`, `columns` | entfällt | F-X.05 (Q14) |
| `requirements.txt` | angepasst | F-X.08 |
| Leere Ordner `scripts/ingest`, `scripts/process` | entfällt | F-X.09 |
| `core/file_adapter.py` (gesamt: `save_*`, `load_*`, `_dir_check`) | entfällt | F-09.03, F-12.01, F-X.09 |
| `misc/utils.get_list_intersection` (ungenutzt [V]) | entfällt | F-X.09 |

---

## 5. Offene Punkte

Werden vor dem Migrationsplan entschieden (0.6). Das Ergebnis wird als Entscheidung in PROJECT_ANALYSIS §10 übernommen und hier nur referenziert. K-01 bis K-07 sind entschieden (2026-12-08, Q18a–Q18g). Nachtrag aus dem Review: FX-Kurse (Q18h). K-08 bis K-15 stammen aus Block B (Entscheidungen in Q19). Entschieden: K-08 (Q19a), K-09 (Q19b), K-10 (Q19c), K-11 (Q19d), K-12 (Q19e), K-13 (Q19f), K-14 (Q19g), K-15 (Q19h). Alle Punkte aus Block B sind entschieden (2026-12-08). Nachtrag aus der Rückfrage zu K-15: K-16 (Q19i, entschieden 2026-12-09). K-17 bis K-23 stammen aus Block C und sind **offen**.

| ID | Thema | Befund [V] | Empfehlung | Betrifft |
|---|---|---|---|---|
| K-01 | ✅ entschieden → Q18a · Handelskalender und `base_end` | `main` nutzt ein Business-Day-Gitter: Liegt ein Feiertag dazwischen, sind die Rendite am Feiertag **und** am Folgetag NaN (`log(P/NaN)`). Die Rendite über die Lücke geht damit verloren. `013` nutzt echte Handelstage je Asset und ignoriert `base_end`. | Echte Handelstage je Asset (wie `013`), `base_end` entfällt (Backtest über `forecasts`, Q7). Wird als Abweichung registriert; Regression nur auf Tagen ohne Lücke. | F-04.02, F-06.01, F-06.07 |
| K-02 | ✅ entschieden → Q18b · Fehlende Kurswerte | Yahoo kann einzelne NaN-Werte liefern; `clean_data` (ffill) ist ungenutzt. | Rohdaten unverändert speichern; in der Verarbeitung Zeilen ohne Kurs verwerfen, kein ffill (ffill erzeugt künstliche Nullrenditen); `clean_data` entfällt. | F-04.03 |
| K-03 | ✅ entschieden → Q18c · EMA: `com` oder `span` | `ewm(40)` ist `com = 40`, entspricht `span = 81`. MACD nutzt `span`. | `span`, wie bei MACD und passend zur Bedeutung „Fenster“ von `ma_short`/`ma_long`. | F-05.02 |
| K-04 | ✅ entschieden → Q18d (abweichend von der ursprünglichen Empfehlung: ohne Benchmark, plus Mindesthistorie) · MA-Strategie: welche Assets | `main` optimiert nur die Tickerliste; Q4 sagt „je Asset“, Q17a „alle Assets“. | Alle Assets einschließlich Benchmark (121 Backtests je Asset, geringer Aufwand). | F-05.06 |
| K-05 | ✅ entschieden → Q18e · Letzter Kurs für Long-Positionen | `main` lädt den Kurs beim Dashboard-Start live; das widerspricht „Dashboard liest nur“ (Q5a, Q9). | Letzter verfügbarer Kurs aus `price_features` (Stand des letzten Pipeline-Laufs), optional mit Anzeige des Datenstands (Q9a). | F-02.03, Block C (Bereich 11) |
| K-06 | ✅ entschieden → Q18f · Ungenutzte Parameter `sma_short`/`sma_long` | in `parameter.json` vorhanden, im Code nicht verwendet; `013` nutzt `ma_short`/`ma_long`. | Entfernen. | F-05.01 |
| K-07 | ✅ entschieden → Q18g · MA-Grid: ungleiche Bewertungsfenster | `vectorized_backtesting` verwirft per `dropna` die ersten SMA2 − 1 Tage (`DataAnalysis.py:102`). Jede Grid-Kombination wird dadurch auf einem anderen Zeitraum bewertet; 20/180 umfasst ~100 Tage mehr als 20/280. Die Outperformance-Werte sind nicht direkt vergleichbar. | Gemeinsames Fenster für die Optimierung, Einzel-Backtest unverändert. Auswirkung: anderes Optimum bei 14 von 36 Referenz-Assets. | F-05.05 |
| K-08 | ✅ entschieden → Q19a · Holdout-Bewertung: Versatz | `evaluate` prognostiziert ab dem Ende des Validierungssets, vergleicht aber mit den **letzten** `prediction_days` Beobachtungen des Holdouts (`core/models.py:222-227`). Prognose und Ist-Wert liegen damit `sequence_length` Tage auseinander (aktuell 20). Nachgestellt mit den Indizes von `_data_split`/`_create_sequences`: Bei `sequence_length` 60 werden die Prognosen für die Tage 250–339 mit den Ist-Werten der Tage 310–399 verglichen. Der RMSE misst also nicht die Prognose für den bewerteten Zeitraum. | Kontext = die `sequence_length` Beobachtungen direkt vor dem Bewertungsfenster (der erste Teil des Holdouts); bewertet werden die letzten `prediction_days` Beobachtungen. Abweichung registrieren. | F-08.01, F-08.02 |
| K-09 | ✅ entschieden → Q19b · Scaler-Fit auf allen Daten | `preprocess_data` skaliert die gesamten Modelldaten vor der Aufteilung (`core/models.py:45`, `core/base_model.py:56-83`). Mittelwert und Standardabweichung enthalten damit den Holdout; die Bewertung kennt einen Teil der Zukunft (geringer Effekt, aber systematisch). | Bewertungsversion: Scaler nur auf Train fitten, Val und Holdout damit transformieren. Full-Fit: Scaler auf allen Daten. | F-07.02 |
| K-10 | ✅ entschieden → Q19c · Nicht angewendete Hyperparameter | `build_model` liest `drop_rates_recurrent` und `dense_activation`, wendet sie aber nicht an; Dropout wirkt als eigene Schicht nach jeder LSTM-Schicht. `model_facts` liest die Dropout-Werte aus den LSTM-Schichten (dort immer 0) und beschreibt das Modell damit falsch (`core/models.py:84-110, 177-210`). Mit `parameter.json` heute: `drop_rates_recurrent` [0.2, 0.2, 0.1, 0] und `dense_activation` `linear` (wirkungslos bzw. zufällig gleich dem Default). | Jede Angabe der Konfiguration wird angewendet: `recurrent_dropout` in der LSTM-Schicht, `activation` in der Dense-Schicht, `Dropout`-Schicht wie bisher. Metadaten kommen aus der Konfiguration, nicht aus dem Netz. | F-07.05 |
| K-11 | ✅ entschieden → Q19d · Refit: Weitertraining oder Neutraining | `main` trainiert beim Refit das vorhandene Netz mit `refit_epochs` (40) weiter, mit EarlyStopping auf Val (`core/models.py:454-481`). Das Ergebnis hängt damit von der ganzen Vorgängerkette ab und lässt sich aus Konfiguration und Daten allein nicht nachbilden. Für den Full-Fit (Q5f) gibt es kein Validierungsset mehr, EarlyStopping greift dort nicht. | Neutraining je Version mit demselben Verfahren wie beim ersten Training (`epochs` + EarlyStopping); reproduzierbar aus Konfiguration, Daten und Seed und fair vergleichbar (5e). Full-Fit: Neutraining auf allen Daten mit der Epochenzahl, bei der EarlyStopping in der bewerteten Version die besten Gewichte hatte (in den Metadaten gespeichert). `refit_epochs` entfällt. | F-09.05, F-09.07 |
| K-12 | ✅ entschieden → Q19e (abweichend von der Empfehlung: Variante B mit eigener Forecast-Pipeline) · Hyperparameter-Tuning | Hyperband über `kerastuner` (alter Paketname), Schalter `use_hp_tuning` aktuell `false`. Das Tuning ändert u. a. `sequence_length` und die Netzstruktur, also die Konfiguration selbst; sein Ergebnis landet nur im Modellobjekt. | Nicht Teil der Migration (Entfällt). Konfigurationen werden in `parameter.json` festgelegt. Ein späteres Tuning wäre eine eigene Funktion, die neue Konfigurationen erzeugt. | F-07.07 |
| K-13 | ✅ entschieden → Q19f · Datumsachse der Prognose | `predict` legt den Horizont auf Werktage `freq="B"` (`core/models.py:279-287`). Das Modell lernt auf echten Handelstagen (Q18a), Schritt h ist also der h-te **Handelstag**. Jeder Börsenfeiertag im Horizont verschiebt die Zuordnung um einen Tag (bei 90 Tagen typischerweise 1–3 Tage am Ende). | `horizon_step` ist maßgeblich. `target_date` bleibt Werktag wie in `main` (für die Anzeige, kein Börsenkalender, keine neue Abhängigkeit). Der Backtest verbindet Schritt h mit dem h-ten tatsächlichen Handelstag nach `as_of_date` (Fensterfunktion in SQL). | F-07.08, F-08.05 |
| K-14 | ✅ entschieden → Q19g · Reproduzierbarkeit (Seed) | Weder `main` noch `013` setzen einen Zufalls-Seed; Trainingsergebnisse lassen sich nicht wiederholen. CLAUDE.md §8 verlangt reproduzierbare Testbedingungen und dokumentierte Seeds. | Seed als Teil der Konfiguration (Standardwert in `parameter.json`), vor jedem Fit über `keras.utils.set_random_seed` gesetzt und in `model_configs` gespeichert. Tests mit festem Seed und Toleranzen; Restunterschiede durch nicht deterministische Rechenoperationen werden dokumentiert. | F-07.06 |
| K-15 | ✅ entschieden → Q19h · Modellkonfigurationen: Deklaration und Lebenszyklus | `main` kennt eine globale Konfiguration je Lauf. Q5 verlangt mehrere unveränderliche Konfigurationen je Asset aus `parameter.json` (6c) und spricht von „aktiven Konfigurationen“, ohne festzulegen, wann eine Konfiguration aktiv ist. `model_start` filtert die Modelldaten global (`ForecastModeling.py:64`). | Liste von Konfigurationen in `parameter.json`, jede mit eindeutigem Namen und vollständiger Definition (Typ, Zielspalte, Features, `sequence_length`, Hyperparameter, Scaler, Datenstart als Ersatz für `model_start`, Seed). Jede Konfiguration gilt für alle Assets mit `forecast_flag = true`. Geänderte Definition unter gleichem Namen → neue Konfiguration, die alte wird inaktiv. Aus der Liste entfernt → inaktiv (`is_active = false`), nichts wird gelöscht. Gilt nur für `origin = 'parameter'` (getunte Konfigurationen: Q19e). | F-09.01, F-07.01 |
| K-16 | ✅ entschieden → Q19i · Änderung des Prognosehorizonts `prediction_days` | `prediction_days` (90) steht in der nicht versionierten `config/parameter.json` und bestimmt Holdout, Bewertungsfenster und Prognosehorizont (`core/base_model.py:12-13, 44`, `core/models.py:227, 274, 284`); das Netz des `OneStepLSTM` hängt nicht davon ab. Nach Q19h global und nicht im Fingerabdruck. Bei einer Änderung gibt es keinen Refit-Auslöser, die Auswahl vergleicht Versionen mit unterschiedlichen Bewertungsfenstern, und der verwendete Wert ist nachträglich nicht feststellbar. Der RMSE rekursiver Prognosen wächst mit dem Horizont. | Horizont als Teil des Bewertungskontexts: in `model_versions` speichern; Abweichung vom aktuellen Wert löst Refit aus; Auswahl nur unter Versionen mit aktuellem Horizont; Konfigurationen unverändert; zu kurze Historie überspringen und protokollieren; Dashboard nur neueste `future`-Prognose je Asset. | F-07.03, F-08.02, F-09.01, F-09.02, F-09.04, F-09.06, Block C |
| K-17 | 🔲 offen · Portfolio: Renditebasis bei Lücken und unterschiedlicher Historie | `main` verwirft die erste Zeile und setzt NaN auf 0, bevor optimiert und gerechnet wird (`main:core/dashboard_adapter.py:901-902, 1151-1158`). Auf echten Handelstagen (Q18a) ist 0 am Börsenfeiertag eines Assets korrekt: Die Kursbewegung über die Lücke steckt in der Rendite des nächsten Handelstags. Vor dem ersten Kurs eines Assets (spätere Notierung, kürzere Historie) erzeugt 0 dagegen eine künstlich risikolose Phase: Vola und Kovarianzen sinken, die Optimierer bevorzugen das Asset [A]. | Gemeinsames Fenster: Start = spätester erster Handelstag der gewählten Bestandteile innerhalb des Reglerzeitraums, Benchmark auf dasselbe Fenster; im Fenster NaN → 0 wie `main`; eine Kürzung wird im Dashboard angezeigt. Abweichung registrieren (wirkt nur bei unterschiedlichen Historien). | F-10.01, F-10.03–F-10.06, F-12.08 |
| K-18 | 🔲 offen · Zukünftige Portfoliorendite aus `forecasts` | (a) `main` bildet Log-Renditen nur innerhalb der Prognosereihe; der Schritt vom letzten Ist-Kurs zur ersten Prognose fehlt (`misc/utils.py:381-383`). (b) Die neuesten `future`-Prognosen der Assets können verschiedene `as_of_date` haben (z. B. ohne Refit, Q19i). (c) Offenes Detail aus Q5g: Assets ohne Prognose tragen 0 bei, ohne Umverteilung; hat kein Asset eine Prognose, ist die Summe 0 statt NaN. | Je Asset die neueste `future`-Prognose der aktiven Version. Rendite Schritt 1 = ln(Prognose₁ / Ist-Kurs am `as_of_date`), danach wie `main`. Zuordnung über `target_date`; nur Schritte nach dem letzten historischen Datum (wie `main`). Keine Umverteilung, aber den prognostizierten Gewichtsanteil je Portfoliotyp ausweisen; ohne jede Prognose keine Zukunftslinie. Abweichung (Schritt 1) registrieren. | F-10.07, F-12.08 |
| K-19 | 🔲 offen · Gewichte: ungültige Eingaben und Fehlerfälle | (a) Custom Weights mit Summe ≠ 1 gehen unnormiert in Rendite und Kennzahlen ein; nur die Anzeige warnt (`main:core/dashboard_adapter.py:824-852, 890`). (b) Das Ergebnis von `sco.minimize` wird nicht geprüft (`core/portfolio_generator.py:63-68, 83-88`). (c) Ein einzelner Bestandteil wird trotzdem optimiert. | (a) Custom-Portfolio nur berechnen, wenn die Summe innerhalb der Toleranz 0,001 liegt; sonst keine Linie und keine Zeile, der Hinweis bleibt. (b) bei `success = false` protokollieren, den Typ nicht anzeigen, Hinweis im Dashboard. (c) ein Bestandteil → Gewicht 1 ohne Optimierung. Abweichung (a) registrieren. | F-10.03, F-10.04, F-11.05, F-12.08 |
| K-20 | 🔲 offen · Tabellen-Styling | `main`: zentrale Konfiguration je Tabelle mit drei Stilarten (divergierend in 7 Stufen, Heatbar für Gewichte, Volatilitätsskala; `main:core/dashboard_adapter.py:67-110, 1257-1441`). `013`: neu geschriebener `PerformanceTableStyler` mit zwei Stilarten, nur für die Market-Tabelle (`dashboard/styles/table_styles.py`). | `PerformanceTableStyler` aus `013` als Basis, erweitert um eine Konfiguration je Tabelle (wie `main`) und eine Heatbar für Gewichte; ein Styling-Callback je Tabelle über eine gemeinsame Registrierfunktion. Keine fachliche Abweichung. | F-12.15 |
| K-21 | 🔲 offen · Zeitraumregler | `main`: drei Regler über den Positionsindex der Datumsachse. `013`: ein Regler auf Unix-Zeitstempeln, `datetime.fromtimestamp` mit lokaler Zeitzone (mögliche Verschiebung um einen Tag, 9.7), Wertebereich einmalig beim Start (`lru_cache`). | Drei Regler wie `main` (Market, Portfolio, Technical), gebaut über eine gemeinsame Funktion; Zeitstempel aus `013`, Umrechnung zeitzonenneutral (UTC); Wertebereich aus dem Cache (F-13.02), damit er nach einem neuen Lauf beim Neuladen der Seite stimmt. | F-12.03 |
| K-22 | 🔲 offen · Konfiguration: Vorlage, Prüfung, `get_data` | `parameter.json` ist gitignored [V] und enthält keine Secrets (PA §3.1); der Umbau (F-X.05) ist damit nirgends versioniert. Werte werden ungeprüft gelesen, Tippfehler zeigen sich erst mitten im Lauf. `get_data` steuert in `main` den Datenabruf (`RunPipeline.py:8-21`); im Zielbild ruft `run_pipeline.py` immer ab (Q8). | (a) Versionierte Vorlage `config/parameter.example.json` mit allen Schlüsseln und Standardwerten; `parameter.json` bleibt lokal. (b) Prüfung beim Laden an einer Stelle (Pflichtschlüssel, Typen, unzulässige Schlüssel wie `prediction_days` je Konfiguration, `data_start` ≥ `base_start` je Konfiguration); Fehler → Abbruch vor dem ersten Schreibzugriff. (c) `get_data` entfällt. | F-X.05, F-X.06, F-13.03 |
| K-23 | 🔲 offen · Einstiegspunkte und Test-Infrastruktur | `load_dotenv` nur in `app.py`; `run_pipeline.py` braucht ein extern gesetztes `DB_TYPE` (PA §3.4). Logging wird nur als Nebeneffekt von Importen konfiguriert. Kein `pytest`; `requirements.txt` UTF-16 und unvollständig (9.8). `get_engine` hält eine modulweite Engine (`db/engine.py:6-53`); Tests brauchen eine eigene DB, nie `db/data.db` (CLAUDE.md §7). | (a) `load_dotenv()` und Logging-Setup ausdrücklich in allen drei Einstiegspunkten (`app.py`, `run_pipeline.py`, `run_forecast_pipeline.py`). (b) `requirements.txt` als UTF-8 mit `SQLAlchemy`, `python-dotenv`, `pytest`; Versionen wie in `.venv`. (c) Tests unter `tests/` mit einer pytest-Fixture für eine temporäre SQLite-DB (`SQLITE_PATH` auf `tmp_path`, Engine zurücksetzen). (d) Hilfsfunktionen zum Laden der Referenzdaten aus `data/` und `features/` für R-Tests (H-01, H-02). | F-X.07, F-X.08 |

**Hinweise**

| ID | Hinweis |
|---|---|
| H-01 | Referenzdaten [V]: `data/` und `features/` stammen aus einem Lauf mit 36 ETFs (fast nur `.DE`, alle in EUR notiert [A]) und `base_end` 2026-02-20. `data/raw/fundamentals.pkl`, `data/processed/fundamentals.csv` und `data/raw/stock_infos.csv` enthalten **keine Werte**. Für F-14.x und die FX-Umrechnung (F-04.01) gibt es daher keine Regressionsreferenz; dort sind U-Tests mit synthetischen Daten vorgesehen. |
| H-02 | Referenzdaten ML [V]: `data/processed/model_data.pkl` enthält je Ticker die Modelldaten aus `main` (z. B. LYP6.DE: 494 Zeilen ab 2024-03-08, Spalten `QUOTE`, `RSI`, `MACD`, `ATR`, `OBV`, `RETURN_VOLATILITY`). Sie dienen als Regressionsreferenz für F-07.01 (nach der Vorlaufphase, A-04). Für Prognosen, RMSE und Backtest gibt es keine gültige Referenz (A-11, Q6d); dort sind U/I-Tests mit synthetischen Daten, festem Seed (K-14), wenigen Epochen und Toleranzen vorgesehen. |

---

## 6. Gesamtprüfung (Regel 9, Block C, 2026-12-09)

Per Skript geprüft gegen `main` (`git show`) und diese Datei [V]:

| Prüfung | Ergebnis |
|---|---|
| Jede Funktion aus `main` hat eine Zeile | ✔ Alle `def`/`class` aus den zwölf Altmodulen und `main:core/dashboard_adapter.py` sind über Namen, Codeverweis oder Kap. 4 erfasst. Die privaten Hilfsfunktionen und Callbacks des alten `DashboardAdapter` sind über die Zeilenbereiche in F-10.x bis F-12.x zugeordnet. `ArimaModel._empty_check` entfällt mit F-07.11. |
| Jede Entscheidung Q1–Q20 hat mindestens eine Zeile | ✔ außer **Q15** (Branch `012` wird nicht berücksichtigt): Q15 betrifft keine Funktion, eine Zeile ist nicht sinnvoll. |
| Jede Altdatei aus Q14 steht in Kap. 4 | ✔ sechs Altskripte, `core/file_adapter.py`, Altfunktionen in `misc/utils.py`, `constant.json` (`datamodel`, `columns`), `MultiStepLSTM`/`ArimaModel`/`DummyModel`, leere Ordner unter `scripts/` |
| Jede Zieltabelle hat Erzeuger und Verbraucher (Kap. 2) | ✔ D-01 bis D-17; keine `Block C`-Verweise mehr |
| Alle referenzierten IDs existieren, keine Platzhalter `X:` | ✔ |
| Abhängigkeiten nur rückwärts, keine Ringe (Regel 8) | ✔ per Skript geprüft (Bereiche wie `F-05.01–F-05.03` aufgelöst); F-X.09 hängt von allen übrigen Zeilen ab |
| Jede Art „Korrigieren“ hat einen Eintrag in Kap. 3 | ✔ F-06.04 (A-01), F-07.02 (A-11, A-16), F-07.05 (A-17), F-07.08 (A-11, A-18), F-08.01 (A-15), F-10.03 (A-19), F-12.07 (A-20), F-14.03 (A-03), F-14.04 (A-02) |

Offen vor dem Migrationsplan: K-17 bis K-23 (Kap. 5). Danach werden die Zeilen mit Art „–“ (F-10.01, F-10.07, F-11.05, F-12.03, F-12.15, F-X.06, F-X.07, F-X.08) und Kap. 3 fortgeschrieben.
