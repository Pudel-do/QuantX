import pandas as pd
from pathlib import Path
from sqlalchemy import inspect, text
from db.engine import get_engine
import logging

log = logging.getLogger(__name__)


def list_tables() -> list[str]:
    """Tabellen der Datenbank über `sqlalchemy.inspect` (portabel, Q12)."""
    return sorted(inspect(get_engine()).get_table_names())


def list_views() -> list[str]:
    """Views der Datenbank über `sqlalchemy.inspect` (portabel, Q12)."""
    return sorted(inspect(get_engine()).get_view_names())


def drop_tables(tables: list[str]) -> None:
    """Löscht die genannten Tabellen in der angegebenen Reihenfolge.

    Abhängige Tabellen müssen vor den referenzierten stehen.
    """
    engine = get_engine()
    with engine.begin() as conn:
        for table_name in tables:
            log.info(f"Dropping table: {table_name}")
            conn.execute(text(f"DROP TABLE IF EXISTS {table_name}"))


def drop_views(views: list[str]) -> None:
    """Löscht die genannten Views."""
    engine = get_engine()
    with engine.begin() as conn:
        for view_name in views:
            log.info(f"Dropping view: {view_name}")
            conn.execute(text(f"DROP VIEW IF EXISTS {view_name}"))


def create_schema_from_sql(
    schema_dir: str | Path,
) -> None:
    """
    Führt alle SQL-Dateien eines Verzeichnisses in Namensreihenfolge aus.
    Eine Anweisung je Datei (F-X.01).
    """
    schema_dir = Path(schema_dir)
    engine = get_engine()

    if not schema_dir.exists():
        raise FileNotFoundError(f"Schema dir not found: {schema_dir}")

    with engine.begin() as conn:
        for sql_file in sorted(schema_dir.glob("*.sql")):
            log.info(f"Executing {sql_file.name}")
            sql = sql_file.read_text(encoding="utf-8")
            conn.execute(text(sql))


def init_schema(
    sql_dirs: list[str | Path],
) -> None:
    """
    Legt Tabellen, Indizes und Views an (`CREATE … IF NOT EXISTS`).
    Kein Löschen; ein Reset erfolgt nur über `run_maintenance.py reset-schema`.
    Nicht vorhandene Verzeichnisse werden übersprungen (z. B. `sql/dashboard`
    vor AP 11/12).
    """
    for sql_dir in sql_dirs:
        if not Path(sql_dir).exists():
            log.info(f"Schema dir not present, skipped: {sql_dir}")
            continue
        create_schema_from_sql(sql_dir)

def write_sql(statement: str, data) -> None:
    
    engine = get_engine()
    with engine.begin() as conn:
        conn.execute(
            text(statement),
            data.to_dict(orient="records")
        )

def read_sql(query, params):
    engine = get_engine()

    if params is None:
        df = pd.read_sql(
            sql=query,
            con=engine
        )
    else:
        df = pd.read_sql(
            sql=query,
            con=engine,
            params=params
        )
    return df
