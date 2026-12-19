"""Schema-Initialisierung und gestufter Neuaufbau (F-X.01, Q8, E-10).

`run()` legt nur an (`CREATE … IF NOT EXISTS`) und löscht nie.
`reset_schema(scope)` wird ausschließlich von `run_maintenance.py` aufgerufen.
"""

import logging
from pathlib import Path

from misc.schema_utils import drop_tables, drop_views, init_schema, list_tables, list_views

log = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SQL_DIRS = [
    PROJECT_ROOT / "sql" / "schema",
    PROJECT_ROOT / "sql" / "dashboard",
]

# Tabellen je Kategorie (Q8, MIGRATION_PLAN Kap. 2). Reihenfolge innerhalb
# einer Kategorie = Löschreihenfolge (abhängige Tabellen zuerst). Jedes AP,
# das eine Tabelle anlegt, trägt sie hier ein.
DERIVED_TABLES: tuple[str, ...] = (
    "price_features",
    "return_features",
    "fundamentals",
    "ma_strategy",  # nur aktueller Stand, je Lauf neu berechnet (J4, AP 09)
)
RAW_TABLES: tuple[str, ...] = (
    "raw_prices",
    "fundamentals_raw",
    "fx_rates",
)
# Stammdaten: `asset_id` ist Bezugspunkt aller Historientabellen und wird daher
# nur mit --all gelöscht (Q20n, P-05). Strukturänderungen an `assets` erfolgen
# per Migrationsschritt, der `asset_id` erhält.
MASTER_TABLES: tuple[str, ...] = (
    "assets",
)
HISTORY_TABLES: tuple[str, ...] = (
    "forecasts",  # AP 11a; vor model_versions (FK)
    "model_versions",  # AP 11a; vor model_configs (FK)
    "model_configs",  # AP 10; vor `assets` gelöscht (nur --all)
    "stock_infos",
    "pipeline_runs",
)

RESET_SCOPES = ("derived", "raw", "all")


def run() -> None:
    """Legt alle Tabellen, Indizes und Views an, falls sie fehlen."""
    init_schema(sql_dirs=SQL_DIRS)


def tables_for_scope(scope: str, existing: list[str]) -> list[str]:
    """Bestehende Tabellen eines Reset-Umfangs in Löschreihenfolge."""
    if scope not in RESET_SCOPES:
        raise ValueError(f"Unbekannter Umfang {scope!r}, erlaubt: {', '.join(RESET_SCOPES)}")

    # Abhängige Tabellen zuerst; `assets` als referenzierte Tabelle zuletzt.
    ordered = list(DERIVED_TABLES)
    if scope == "all":
        ordered += list(HISTORY_TABLES)
    if scope in ("raw", "all"):
        ordered += list(RAW_TABLES)
    if scope == "all":
        ordered += list(MASTER_TABLES)
        known = set(DERIVED_TABLES + RAW_TABLES + MASTER_TABLES + HISTORY_TABLES)
        ordered += sorted(t for t in existing if t not in known)
    return [t for t in ordered if t in existing]


def reset_schema(scope: str) -> list[str]:
    """Löscht die Tabellen des Umfangs sowie alle Views und legt das Schema neu an.

    Views werden immer neu angelegt, da sie von den Tabellen abhängen.
    Liefert die gelöschten Tabellen.
    """
    tables = tables_for_scope(scope, list_tables())
    drop_views(list_views())
    drop_tables(tables)
    run()
    log.info(f"Schema reset ({scope}): {', '.join(tables) or 'keine Tabellen'}")
    return tables
