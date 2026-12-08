# QuantX – Funktionsmatrix (FUNCTION_MATRIX)

Stand: 2026-12-08 · Analysebasis: `main` @ `d9fe228`, `011_Database` @ `ecb3590`, `013_FeatureIntegration` @ `ec23a09`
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
| Abh. | Vorbedingungen (IDs). `X:<Thema>` ist ein Platzhalter für Querschnittszeilen, die in Block C IDs erhalten. |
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
| F-01.01 | Asset anlegen | Tickerliste `ticker` in `parameter.json`, jedes Skript liest sie selbst (`GetAndProcessData.py:142`) | ◐ `ingest_assets.run` (`pipeline/ingest_assets.py:12-19`), `AssetRepository.add_asset` (`core/asset_adapter.py:21-50`); mutiert `PARAMETER["ticker"]` (`pipeline/ingest_assets.py:15`) | `ticker` + `benchmark_tick` legen nur neue Assets an; Entfernen aus der Liste ändert nichts | Anpassen | Q17c, Q8, 9.6 | X:Schema | U, I | – | |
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
| F-03.01 | Rohpreise speichern | CSV `closing_quotes` (nur `quote_id`, Business-Day-Gitter) und Pickle `daily_trading_data` (`GetAndProcessData.py:163-187`); Spaltennamen über `rename_yfcolumns` (`misc/utils.py:111-135`) | ◐ `raw_prices` per `INSERT OR IGNORE`, Werte in EUR (`pipeline/ingest_raw_prices.py:25-35`) | `raw_prices` in Originalwährung; Upsert `ON CONFLICT … DO UPDATE` übernimmt rückwirkende `adj_close`-Anpassungen | Anpassen | Q3, Q8, Q12 | F-02.01, X:Upsert | I | – | |
| F-03.02 | FX-Kurse speichern | – (nicht persistiert) | ✘ | neue Tabelle `fx_rates`, Upsert | Neu | Q3, Q8 | F-02.02, X:Upsert | I | – | |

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
| F-05.06 | MA-Strategie: Pipeline-Schritt und Persistenz | CSV `moving_averages`, `optimal_moving_averages` (`DataAnalysis.py:206-220`) | ✘ | eigener Schritt nach `process_prices`; schreibt `ma_strategy` (eine Zeile je Asset, überschrieben, `optimized_at`) und `price_features.sma_opt_short/long`; für alle Assets mit `benchmark_flag = false`; übersprungene Assets werden protokolliert, `sma_opt_*` bleibt NULL | Anpassen | Q4, Q4c, Q8, Q18d | F-05.05, F-04.01, X:Upsert, X:Orchestrierung | I | A-05 | |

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
| F-14.02 | Fundamentaldaten roh speichern | Pickle-Dict (`GetAndProcessData.py:188-192`), Duplikate über `drop_duplicate_fundamental_cols` (`:13-29`) | ✘ | Long-Format in Berichtswährung, PK (`asset_id`, `report_date`, `period`, `measure`), Upsert; der PK ersetzt die Duplikatbereinigung | Anpassen | Q10b, Q8 | F-14.01, X:Upsert | I | – | |
| F-14.03 | Fundamentaldaten in EUR | `_fundamental_converter` (`core/finance_adapter.py:137-175`): FX-Download je Berichtsdatum, nur `int`-Werte, `converter` bei Fehler undefiniert; Long-CSV mit Ticker-Spalte (`DataAnalysis.py:205`) | ✘ (nur Altcode) | abgeleitete Tabelle im Long-Format; Umrechnung über `fx_rates` zum Berichtsdatum (ffill); je Asset neu berechnet | Korrigieren | Q3, Q10b, Q8, 9.4 | F-14.02, F-03.02 | U | A-03 | |
| F-14.04 | Stock-Infos abrufen | `get_stock_infos` (`GetAndProcessData.py:85-96`), Felder aus `parameter.json["stock_infos"]`; ein fehlendes Feld leert die ganze Tabelle | ✘ (nur Altcode) | aus dem einen `.info`-Aufruf je Asset und Lauf (F-01.02); ein fehlender Wert ergibt keine Zeile | Korrigieren | Q11 | F-01.02 | U | A-02 | |
| F-14.05 | Stock-Infos speichern | CSV, bei jedem Lauf überschrieben (`GetAndProcessData.py:178-182`) | ✘ | Historientabelle im Long-Format mit `as_of_date`, Upsert je Lauftag, wird nie gelöscht | Anpassen | Q11, Q8 | F-14.04, X:Upsert | I | – | |

<!-- Block B: Bereiche 07–09 -->
<!-- Block C: Bereiche 10–13 und X -->

---

## 2. Datenobjekt-Matrix

Kategorie nach Q8: **roh** (Upsert) · **abgeleitet** (je Asset neu berechnet) · **Historie** (nie gelöscht) · Stammdaten · View · Datei.
Schema bezogen auf `013`. Tabellennamen mit „(Name offen)“ werden bei der Umsetzung festgelegt.

| ID | Objekt | Kategorie | Schema | Erzeuger | Verbraucher | Basis | Bemerkung |
|---|---|---|---|---|---|---|---|
| D-01 | `assets` | Stammdaten (Upsert) | geändert: − `name`, − `active_flag`, + `forecast_flag`, + `quote_type` | F-01.01–F-01.04 | alle Bereiche | Q5g, Q16a, Q17b | |
| D-02 | `raw_prices` | roh | Semantik geändert: Originalwährung | F-03.01 | F-04.01 | Q3, Q8 | Upsert statt `INSERT OR IGNORE` |
| D-03 | `fx_rates` | roh | neu | F-03.02 | F-04.01, F-14.03 | Q3, Q3c | `rate_to_base` = EUR je Einheit Fremdwährung; Währungen und Zeitraum nach Q18h |
| D-04 | `price_features` | abgeleitet | geändert: − `price`, + `open`/`high`/`low`/`close`/`adj_close` (EUR), + `volume`, + `sma_opt_short`/`sma_opt_long`; unverändert: `sma_short`, `sma_long`, `ema_short`, `ema_long`, `rsi`, `macd`, `atr`, `obv` | F-04.01, F-05.01–F-05.03, F-05.06 | F-06.01, Block B (Modelldaten), Block C (Dashboard, Portfolio) | Q3b, Q4 | `sma_opt_*` werden vom Strategie-Schritt nach `process_prices` geschrieben |
| D-05 | `return_features` | abgeleitet | geändert: `return` → `daily_returns`; unverändert: `return_vola` | F-06.01, F-06.02 | F-05.04, F-06.03–F-06.07, Block C | Q12 | |
| D-06 | `ma_strategy` | Historie (je Asset überschrieben) | neu | F-05.06 | Block C (Technical Analysis) | Q4, Q4c | |
| D-07 | Fundamentaldaten roh (Name offen) | roh | neu | F-14.02 | F-14.03 | Q10b | Long-Format, `reported_currency` |
| D-08 | Fundamentaldaten EUR (Name offen) | abgeleitet | neu | F-14.03 | Block C (Technical Analysis) | Q10b | |
| D-09 | Stock-Infos (Name offen) | Historie | neu | F-14.05 | Block C (Technical Analysis) | Q11 | Dashboard zeigt den neuesten Wert je Asset |
| D-10 | `model_configs` | Historie | neu | Block B | Block B | Q5d | |
| D-11 | `model_versions` | Historie | neu | Block B | Block B, Block C | Q5d, Q7c | |
| D-12 | `forecasts` | Historie | neu | Block B | Block C (Backtesting, Portfolio) | Q7, Q7a | Index (`asset_id`, `kind`, `target_date`) |
| D-13 | `pipeline_runs` | Historie | neu | Block C | Block C (Cache) | Q9 | |
| D-14 | Views in `sql/dashboard/` | View | neu | Block C | Block C | Q9 | |
| D-15 | Modellartefakte `models/<TICKER>/<model_id>/` | Datei | neu (ersetzt Pickles) | Block B | Block B | Q5, Q6 | |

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
| `ForecastModeling.feature_engineering` (Indikatoren, Vola) | ersetzt | F-05.03, F-06.02 (Rest in Block B) |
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
| Parameter `sma_short`/`sma_long` in `parameter.json` | entfällt | F-05.01 (Umsetzung mit X:Konfiguration) |

---

## 5. Offene Punkte

Werden vor dem Migrationsplan entschieden (0.6). Das Ergebnis wird als Entscheidung in PROJECT_ANALYSIS §10 übernommen und hier nur referenziert. K-01 bis K-07 sind entschieden (2026-12-08, Q18a–Q18g). Nachtrag aus dem Review: FX-Kurse (Q18h).

| ID | Thema | Befund [V] | Empfehlung | Betrifft |
|---|---|---|---|---|
| K-01 | ✅ entschieden → Q18a · Handelskalender und `base_end` | `main` nutzt ein Business-Day-Gitter: Liegt ein Feiertag dazwischen, sind die Rendite am Feiertag **und** am Folgetag NaN (`log(P/NaN)`). Die Rendite über die Lücke geht damit verloren. `013` nutzt echte Handelstage je Asset und ignoriert `base_end`. | Echte Handelstage je Asset (wie `013`), `base_end` entfällt (Backtest über `forecasts`, Q7). Wird als Abweichung registriert; Regression nur auf Tagen ohne Lücke. | F-04.02, F-06.01, F-06.07 |
| K-02 | ✅ entschieden → Q18b · Fehlende Kurswerte | Yahoo kann einzelne NaN-Werte liefern; `clean_data` (ffill) ist ungenutzt. | Rohdaten unverändert speichern; in der Verarbeitung Zeilen ohne Kurs verwerfen, kein ffill (ffill erzeugt künstliche Nullrenditen); `clean_data` entfällt. | F-04.03 |
| K-03 | ✅ entschieden → Q18c · EMA: `com` oder `span` | `ewm(40)` ist `com = 40`, entspricht `span = 81`. MACD nutzt `span`. | `span`, wie bei MACD und passend zur Bedeutung „Fenster“ von `ma_short`/`ma_long`. | F-05.02 |
| K-04 | ✅ entschieden → Q18d (abweichend von der ursprünglichen Empfehlung: ohne Benchmark, plus Mindesthistorie) · MA-Strategie: welche Assets | `main` optimiert nur die Tickerliste; Q4 sagt „je Asset“, Q17a „alle Assets“. | Alle Assets einschließlich Benchmark (121 Backtests je Asset, geringer Aufwand). | F-05.06 |
| K-05 | ✅ entschieden → Q18e · Letzter Kurs für Long-Positionen | `main` lädt den Kurs beim Dashboard-Start live; das widerspricht „Dashboard liest nur“ (Q5a, Q9). | Letzter verfügbarer Kurs aus `price_features` (Stand des letzten Pipeline-Laufs), optional mit Anzeige des Datenstands (Q9a). | F-02.03, Block C (Bereich 11) |
| K-06 | ✅ entschieden → Q18f · Ungenutzte Parameter `sma_short`/`sma_long` | in `parameter.json` vorhanden, im Code nicht verwendet; `013` nutzt `ma_short`/`ma_long`. | Entfernen. | F-05.01 |
| K-07 | ✅ entschieden → Q18g · MA-Grid: ungleiche Bewertungsfenster | `vectorized_backtesting` verwirft per `dropna` die ersten SMA2 − 1 Tage (`DataAnalysis.py:102`). Jede Grid-Kombination wird dadurch auf einem anderen Zeitraum bewertet; 20/180 umfasst ~100 Tage mehr als 20/280. Die Outperformance-Werte sind nicht direkt vergleichbar. | Gemeinsames Fenster für die Optimierung, Einzel-Backtest unverändert. Auswirkung: anderes Optimum bei 14 von 36 Referenz-Assets. | F-05.05 |

**Hinweise**

| ID | Hinweis |
|---|---|
| H-01 | Referenzdaten [V]: `data/` und `features/` stammen aus einem Lauf mit 36 ETFs (fast nur `.DE`, alle in EUR notiert [A]) und `base_end` 2026-02-20. `data/raw/fundamentals.pkl`, `data/processed/fundamentals.csv` und `data/raw/stock_infos.csv` enthalten **keine Werte**. Für F-14.x und die FX-Umrechnung (F-04.01) gibt es daher keine Regressionsreferenz; dort sind U-Tests mit synthetischen Daten vorgesehen. |
