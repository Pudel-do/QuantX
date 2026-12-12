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

def _table_columns(conn, table: str) -> list[str]:
    columns = [c["name"] for c in inspect(conn).get_columns(table)]
    if not columns:
        raise ValueError(f"Tabelle {table!r} existiert nicht")
    return columns


def _check_columns(conn, table: str, columns: list[str]) -> None:
    unknown = sorted(set(columns) - set(_table_columns(conn, table)))
    if unknown:
        raise ValueError(f"Unbekannte Spalten für {table}: {', '.join(unknown)}")


def _records(df: pd.DataFrame, columns: list[str]) -> list[dict]:
    """Zeilen als Parameter `p0..pn`; NaN/NaT → None (NULL), numpy-Typen → Python-Typen."""
    data = df[columns].astype(object).where(df[columns].notna(), None)
    return [
        {f"p{i}": (v.item() if hasattr(v, "item") else v) for i, v in enumerate(row)}
        for row in data.itertuples(index=False, name=None)
    ]


def _insert_sql(conn, table: str, columns: list[str]) -> str:
    quote = conn.dialect.identifier_preparer.quote
    cols = ", ".join(quote(c) for c in columns)
    params = ", ".join(f":p{i}" for i in range(len(columns)))
    return f"INSERT INTO {quote(table)} ({cols}) VALUES ({params})"


def upsert(table: str, key_cols: list[str], df: pd.DataFrame) -> int:
    """Schreibt `df` per `INSERT … ON CONFLICT (keys) DO UPDATE` (portabel, Q8, Q12).

    Alle Spalten von `df` müssen in der Tabelle existieren; Nicht-Schlüsselspalten
    vorhandener Zeilen werden aktualisiert. Eine Transaktion. Liefert die Zeilenzahl.
    """
    if df.empty:
        return 0
    columns = list(df.columns)
    missing_keys = [k for k in key_cols if k not in columns]
    if missing_keys:
        raise ValueError(f"Schlüsselspalten fehlen in den Daten: {', '.join(missing_keys)}")

    engine = get_engine()
    with engine.begin() as conn:
        _check_columns(conn, table, columns)
        quote = conn.dialect.identifier_preparer.quote
        update_cols = [c for c in columns if c not in key_cols]
        conflict = ", ".join(quote(k) for k in key_cols)
        if update_cols:
            action = "DO UPDATE SET " + ", ".join(
                f"{quote(c)} = excluded.{quote(c)}" for c in update_cols
            )
        else:
            action = "DO NOTHING"
        sql = f"{_insert_sql(conn, table, columns)} ON CONFLICT ({conflict}) {action}"
        conn.execute(text(sql), _records(df, columns))
    return len(df)


def replace_for_asset(table: str, asset_id: int, df: pd.DataFrame) -> int:
    """Ersetzt alle Zeilen eines Assets in einer Transaktion (abgeleitete Tabellen, Q8).

    Löschen und Einfügen werden bei einem Fehler gemeinsam zurückgerollt.
    Liefert die Zeilenzahl.
    """
    if "asset_id" not in df.columns:
        raise ValueError("Spalte asset_id fehlt in den Daten")
    if not (df["asset_id"] == asset_id).all():
        raise ValueError(f"Daten enthalten Zeilen anderer Assets als {asset_id}")

    columns = list(df.columns)
    engine = get_engine()
    with engine.begin() as conn:
        _check_columns(conn, table, columns)
        quote = conn.dialect.identifier_preparer.quote
        conn.execute(
            text(f"DELETE FROM {quote(table)} WHERE asset_id = :asset_id"),
            {"asset_id": int(asset_id)},
        )
        if not df.empty:
            conn.execute(text(_insert_sql(conn, table, columns)), _records(df, columns))
    return len(df)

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
