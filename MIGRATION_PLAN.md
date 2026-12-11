# QuantX – Migrationsplan (MIGRATION_PLAN)

Stand: 2026-12-11 (Gerüst, Kap. 0 festgelegt) · Grundlage: `FUNCTION_MATRIX.md` (Blöcke A–C freigegeben), PROJECT_ANALYSIS §10 (Q1–Q20)

---

## 0. Erstellungsregeln und Vorgehen

### 0.1 Zweck
Der Plan setzt die Funktionsmatrix in Arbeitspakete (AP) um. Die Matrix beschreibt **was** sich ändert, der Plan **wie** und **in welcher Reihenfolge**: Modulschnitt, Zielschema (DDL), Konfigurationsaufbau, Arbeitspakete, Testfälle und Abnahmekriterien.

### 0.2 Regeln
1. **Keine neuen Entscheidungen:** Fachliche Festlegungen stehen nur in PROJECT_ANALYSIS §10 und werden per `Q…` referenziert. Ergibt sich beim Planen eine fachliche Frage, wird sie in Kap. 7 als offener Punkt (`P-..`) geführt und vom Nutzer entschieden.
2. **Vollständige Zuordnung:** Jede F-ID der Matrix gehört zu genau einem AP. Die Spalte „AP“ der Matrix wird nach der Freigabe des Plans einmalig gefüllt.
3. **Abhängigkeiten nur rückwärts:** Ein AP setzt nur frühere APs voraus.
4. **Ersetzte Altteile:** Jedes AP nennt die Altteile aus FUNCTION_MATRIX Kap. 4, die es ersetzt (Checkliste für AP 15).
5. **Testbarkeit:** Jedes AP ist einzeln testbar und hat konkrete Testfälle (U/I/R/M) sowie Abnahmekriterien. Testfälle zu Abweichungen leiten sich aus FUNCTION_MATRIX Kap. 3 ab.
6. **Lauffähigkeit zwischen den APs (festgelegt 2026-12-11):** Nach jedem AP läuft die Datenpipeline und alle Tests sind grün. Das Dashboard darf zwischen AP 02 und AP 12 eingeschränkt sein.
7. **Ablauf je AP:** Branch und `git status` prüfen → umsetzen → testen → MIGRATION_STATUS.md aktualisieren → Commit durch den Nutzer.
8. **Nur `013_FeatureIntegration`:** `main` nur per `git show`, kein Branchwechsel, kein Lesen von `.env`, Tests nie gegen `db/data.db` (Q20h).
9. **Sprache:** Text auf Deutsch, Bezeichner wie im Code (Englisch).

### 0.3 Vorgehen (festgelegt 2026-12-11)
| Schritt | Inhalt | Kapitel | Review |
|---|---|---|---|
| 1 | Erstellungsregeln | 0 | Runde 1 |
| 2 | Technisches Zielbild: Modulschnitt, Zielschema (DDL), Konfigurationsaufbau | 1–3 | Runde 1 |
| 3 | AP-Schnitt und Reihenfolge | 4 | Runde 1 |
| 4 | AP-Steckbriefe | 5 | Runde 2 |
| 5 | Übergreifende Themen (DB-Neuaufbau, Altcode bis AP 15, Ablauf je AP) | 6 | Runde 2 |
| 6 | Freigabe; danach Spalte „AP“ in der Matrix und AP-Tabelle in MIGRATION_STATUS.md | – | – |

**Granularität (festgelegt 2026-12-11):** feine Aufteilung, etwa 15 mittelgroße APs. Vorläufiger Schnitt zur Orientierung (wird in Kap. 4 ausgearbeitet):

| AP | Inhalt (F-IDs) |
|---|---|
| 01 | Fundament: Konfigurationsmodul und Vorlage, Einstiegspunkte, Test-Infrastruktur (F-X.05–F-X.08) |
| 02 | Schema, Upsert, `pipeline_runs`, Orchestrierung (F-X.01–F-X.04) |
| 03 | Assets und Stammdaten (F-01) |
| 04 | Rohpreise und FX (F-02, F-03) |
| 05 | Vorverarbeitung, Indikatoren, Renditen (F-04, F-05.01–03, F-06.01–02) |
| 06 | Kennzahlenmodul (F-06.03–07, F-08.03) |
| 07 | MA-Strategie (F-05.04–06) |
| 08 | Fundamentaldaten und Stock-Infos (F-14) |
| 09 | ML-Kern (F-07.01–08) |
| 10 | Modellmetadaten, Bewertung, Refit, Auswahl, Forecast-Pipeline (F-07.09–10, F-08, F-09) |
| 11 | Dashboard-Grundgerüst: Views, Cache, Asset-Auswahl, Regler, Styling (F-12.01–03, F-12.15–16, F-13) |
| 12 | Market-Sektion (F-12.04–06) |
| 13 | Portfolio-Modul und -Sektion (F-10, F-11, F-12.07–08) |
| 14 | Technical- und Backtesting-Sektion (F-12.09–14) |
| 15 | Altcode-Bereinigung (F-X.09) |

### 0.4 Steckbrief je AP (Vorlage für Kap. 5)
Ziel · F-IDs · ersetzte Altteile · betroffene Dateien · Schnittstellen/DDL · Testfälle (U/I/R/M) · Abnahmekriterien · Risiken · Größe (S/M/L) · Abhängigkeiten

---

## 1. Modulschnitt
*(Runde 1, ausstehend)*

## 2. Zielschema (DDL)
*(Runde 1, ausstehend)*

## 3. Konfigurationsaufbau (`parameter.example.json`)
*(Runde 1, ausstehend)*

## 4. Arbeitspakete: Schnitt und Reihenfolge
*(Runde 1, ausstehend)*

## 5. AP-Steckbriefe
*(Runde 2, ausstehend)*

## 6. Übergreifende Themen
*(Runde 2, ausstehend)*

## 7. Offene Punkte
*(keine)*
