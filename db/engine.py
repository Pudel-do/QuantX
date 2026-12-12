import os
from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.engine import Engine

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SQLITE_PATH = PROJECT_ROOT / "db" / "data.db"

_ENGINE: Engine | None = None


def get_engine() -> Engine:
    """Liefert die modulweite Engine; Verbindungsdaten aus der Umgebung.

    `DB_TYPE` muss gesetzt sein (`sqlite` | `postgres`), es gibt keinen
    Standardwert (Q20h a). `SQLITE_PATH` ist optional, Standard ist
    `db/data.db` relativ zum Projekt (nicht zum Arbeitsverzeichnis).
    Der Postgres-Zweig ist nicht getestet (Q12).
    """
    global _ENGINE

    if _ENGINE is None:
        db_type = os.getenv("DB_TYPE")

        if not db_type:
            raise RuntimeError(
                "Umgebungsvariable DB_TYPE ist nicht gesetzt (erwartet 'sqlite' oder "
                "'postgres'). Sie wird beim Start aus der .env geladen."
            )

        if db_type == "sqlite":
            db_path = os.getenv("SQLITE_PATH") or DEFAULT_SQLITE_PATH
            connection_string = f"sqlite:///{Path(db_path).resolve()}"

            _ENGINE = create_engine(
                connection_string,
                echo=False,
                future=True,
                connect_args={"check_same_thread": False}
            )

        elif db_type == "postgres":
            user = os.getenv("PG_USER")
            password = os.getenv("PG_PASSWORD")
            host = os.getenv("PG_HOST", "localhost")
            port = os.getenv("PG_PORT", "5432")
            database = os.getenv("PG_DB")

            connection_string = (
                f"postgresql+psycopg2://{user}:{password}"
                f"@{host}:{port}/{database}"
            )

            _ENGINE = create_engine(
                connection_string,
                pool_size=10,
                max_overflow=20,
                pool_pre_ping=True,
                echo=False,
                future=True
            )

        else:
            raise ValueError(
                f"Nicht unterstützter DB_TYPE: {db_type!r} (erwartet 'sqlite' oder 'postgres')"
            )

    return _ENGINE


def reset_engine() -> None:
    """Gibt die modulweite Engine frei; der nächste `get_engine()` baut sie neu (Tests)."""
    global _ENGINE
    if _ENGINE is not None:
        _ENGINE.dispose()
    _ENGINE = None
