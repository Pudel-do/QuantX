# QuantX – Migrationsstatus (MIGRATION_STATUS)

Stand: 2026-12-11 · Branch: `013_FeatureIntegration`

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

PROJECT_ANALYSIS.md ist zu groß für einen einzigen Lesevorgang. Sie wird abschnittsweise gelesen (z. B. per Suche nach `Q5`, `### 4.4`).
Quellcode aus `main` wird nur per `git show main:<Pfad>` gelesen; kein Branchwechsel.

---

## 2. Phasen (CLAUDE.md §9)

| # | Phase | Status | Ergebnis |
|---|---|---|---|
| 1 | Analyse beider Branches | ✅ abgeschlossen | `PROJECT_ANALYSIS.md` (Q1–Q17 beantwortet; Q18/Q19 aus der Funktionsmatrix ergänzt) |
| 2 | Funktionsmatrix | ✅ abgeschlossen (2026-12-11) | `FUNCTION_MATRIX.md` (Blöcke A–C freigegeben, K-01 bis K-23 entschieden) |
| 3 | Migrationsplan | 🔄 in Arbeit (ab 2026-12-11) | `MIGRATION_PLAN.md` (Gerüst und Kap. 0 angelegt) |
| 4 | Freigabe des Plans | ⏳ offen | – |
| 5–8 | Umsetzung je Arbeitspaket, Tests, Regression | ⏳ offen | siehe Abschnitt 4 |
| 9 | Abschlussbericht | ⏳ offen | `MIGRATION_REPORT.md` |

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

**Nächster Schritt:** Freigabe von Runde 1 (Kap. 1–4 mit E-01 bis E-09) durch den Nutzer; danach Runde 2 (Steckbriefe, übergreifende Themen). Hinweis an den Nutzer: Sicherungskopie von `data/` und `features/` außerhalb des Projekts empfohlen (Q20h (d)). Vorgemerkt für den Plan: Konfigurationsumbau `parameter.json` (F-X.05), `pipeline_runs.pipeline` und zwei Pipeline-Einstiegspunkte (Q19e), Anzeige Kursdatum der Long-Positionen (Q18e), optionale Anzeige von Modellherkunft und Datenstand (Q19e, Q9a), Dashboard nur mit neuester `future`-Prognose je Asset (Q19i). Commits erstellt der Nutzer selbst.

---

## 4. Arbeitspakete

Noch keine. Wird nach Freigabe des Migrationsplans gefüllt.
Jedes Arbeitspaket vermerkt, welche Funktions-IDs es umsetzt und **welche Altteile es ersetzt** (Q14; Checkliste für die Altcode-Bereinigung, vgl. FUNCTION_MATRIX Kap. 4).

| AP | Titel | Funktions-IDs | Ersetzte Altteile | Status | Tests |
|---|---|---|---|---|---|
| – | – | – | – | – | – |
