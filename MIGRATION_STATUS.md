# QuantX – Migrationsstatus (MIGRATION_STATUS)

Stand: 2026-12-08 · Branch: `013_FeatureIntegration`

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
| 1 | Analyse beider Branches | ✅ abgeschlossen | `PROJECT_ANALYSIS.md` (Q1–Q17 beantwortet; Q18 aus der Funktionsmatrix ergänzt) |
| 2 | Funktionsmatrix | 🔄 in Arbeit | `FUNCTION_MATRIX.md` |
| 3 | Migrationsplan | ⏳ offen | `MIGRATION_PLAN.md` |
| 4 | Freigabe des Plans | ⏳ offen | – |
| 5–8 | Umsetzung je Arbeitspaket, Tests, Regression | ⏳ offen | siehe Abschnitt 4 |
| 9 | Abschlussbericht | ⏳ offen | `MIGRATION_REPORT.md` |

---

## 3. Phase 2 – Funktionsmatrix

Regeln, Spalten, Blockeinteilung und Vorgehen: `FUNCTION_MATRIX.md` Kap. 0.

| Block | Bereiche | Status | Bemerkung |
|---|---|---|---|
| A – Daten | 01–06, 14, Kap. 2 | ✅ freigegeben (2026-12-08) | erstellt 2026-12-07; offene Punkte K-01 bis K-07 und Nachtrag FX (Q18h) am 2026-12-08 entschieden; Hinweis H-01 |
| B – ML | 07–09 | ⏳ offen | |
| C – Portfolio, Dashboard, Querschnitt | 10–13, X; Gesamtprüfung | ⏳ offen | Platzhalter `X:…` aus Block A durch IDs ersetzen |
| Offene Punkte Block A (Kap. 5) | – | ✅ entschieden (2026-12-08) | K-01 bis K-07 → PROJECT_ANALYSIS §10, Q18a–Q18g; Nachtrag aus dem Review: FX-Kurse (Q18h, F-02.02), Klarstellung D-04/D-05; daraus neue Abweichungen A-06 bis A-10. K-07 ist neu aus K-04 entstanden |

**Nächster Schritt:** Block B (ML, Bereiche 07–09) erstellen. Commits erstellt der Nutzer selbst.

---

## 4. Arbeitspakete

Noch keine. Wird nach Freigabe des Migrationsplans gefüllt.
Jedes Arbeitspaket vermerkt, welche Funktions-IDs es umsetzt und **welche Altteile es ersetzt** (Q14; Checkliste für die Altcode-Bereinigung, vgl. FUNCTION_MATRIX Kap. 4).

| AP | Titel | Funktions-IDs | Ersetzte Altteile | Status | Tests |
|---|---|---|---|---|---|
| – | – | – | – | – | – |
