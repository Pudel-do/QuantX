# QuantX – Migrationsstatus (MIGRATION_STATUS)

Stand: 2026-12-07 · Branch: `013_FeatureIntegration`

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
| 1 | Analyse beider Branches | ✅ abgeschlossen | `PROJECT_ANALYSIS.md` (Q1–Q17 beantwortet) |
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
| A – Daten | 01–06, 14, Kap. 2 | 🔍 im Review | erstellt 2026-12-07; offene Punkte K-01 bis K-06, Hinweis H-01 |
| B – ML | 07–09 | ⏳ offen | |
| C – Portfolio, Dashboard, Querschnitt | 10–13, X; Gesamtprüfung | ⏳ offen | Platzhalter `X:…` aus Block A durch IDs ersetzen |
| Offene Punkte (Kap. 5) | – | ⏳ offen | Entscheidung vor dem Migrationsplan; Ergebnis nach PROJECT_ANALYSIS §10 |

**Nächster Schritt:** Review von Block A durch den Nutzer (inkl. Entscheidung zu K-01 bis K-06 oder Vertagung bis nach Block C). Nach Freigabe: Commit (nur mit Zustimmung), dann Block B erstellen.

---

## 4. Arbeitspakete

Noch keine. Wird nach Freigabe des Migrationsplans gefüllt.
Jedes Arbeitspaket vermerkt, welche Funktions-IDs es umsetzt und **welche Altteile es ersetzt** (Q14; Checkliste für die Altcode-Bereinigung, vgl. FUNCTION_MATRIX Kap. 4).

| AP | Titel | Funktions-IDs | Ersetzte Altteile | Status | Tests |
|---|---|---|---|---|---|
| – | – | – | – | – | – |
