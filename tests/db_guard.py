"""Schutzprüfung: Tests dürfen nie die echte Datenbank `db/data.db` verwenden (Q20h c)."""

from pathlib import Path

from sqlalchemy.engine import make_url

from db.engine import DEFAULT_SQLITE_PATH

PROTECTED_DB = DEFAULT_SQLITE_PATH.resolve()


class ProductionDatabaseError(AssertionError):
    pass


def assert_not_production(url) -> None:
    """Wirft `ProductionDatabaseError`, wenn die URL auf `db/data.db` zeigt oder nicht SQLite ist."""
    url = make_url(str(url))
    if not url.drivername.startswith("sqlite"):
        raise ProductionDatabaseError(f"Tests laufen nur gegen SQLite, nicht gegen {url.drivername}")
    if not url.database or url.database == ":memory:":
        return
    if Path(url.database).resolve() == PROTECTED_DB:
        raise ProductionDatabaseError(f"Test greift auf die echte Datenbank zu: {PROTECTED_DB}")
