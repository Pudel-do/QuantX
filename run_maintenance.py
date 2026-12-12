"""Wartungsbefehle (E-08). Jeder Befehl verlangt eine Bestätigung.

Aufruf:
    python run_maintenance.py reset-schema --derived | --raw | --all

Umfang (E-10):
    --derived  nur abgeleitete Tabellen
    --raw      Roh- und abgeleitete Tabellen; `assets` bleibt (asset_id stabil, Q20n)
    --all      alle Tabellen, auch `assets` und Historie (nicht wiederherstellbar)

Weitere Unterbefehle (`remove-asset`, `deactivate-tuned`) folgen in AP 11.
"""

import argparse
import logging
import sys

log = logging.getLogger(__name__)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="QuantX-Wartungsbefehle")
    sub = parser.add_subparsers(dest="command", required=True)

    reset = sub.add_parser("reset-schema", help="Tabellen löschen und Schema neu anlegen")
    scope = reset.add_mutually_exclusive_group(required=True)
    scope.add_argument("--derived", dest="scope", action="store_const", const="derived")
    scope.add_argument("--raw", dest="scope", action="store_const", const="raw")
    scope.add_argument("--all", dest="scope", action="store_const", const="all")
    return parser


def _confirm(prompt: str, expected: str, input_fn=input) -> bool:
    answer = input_fn(f"{prompt}\nZur Bestätigung '{expected}' eingeben: ")
    return answer.strip() == expected


def reset_schema_command(scope: str, input_fn=input) -> int:
    from db.engine import get_engine
    from db.init_tables import reset_schema, tables_for_scope
    from misc.schema_utils import list_tables

    tables = tables_for_scope(scope, list_tables())
    target = get_engine().url.render_as_string(hide_password=True)
    prompt = (
        f"Datenbank: {target}\n"
        f"Umfang --{scope}: folgende Tabellen werden gelöscht und leer neu angelegt:\n"
        f"  {', '.join(tables) or '(keine)'}\n"
        "Alle Views werden neu angelegt."
    )
    if not _confirm(prompt, scope, input_fn):
        print("Abgebrochen, nichts geändert.")
        return 1
    reset_schema(scope)
    print(f"Schema-Reset --{scope} abgeschlossen.")
    return 0


def main(argv=None) -> int:
    from dotenv import load_dotenv
    from core.logging_config import setup_logging

    args = _build_parser().parse_args(argv)
    load_dotenv()
    setup_logging()

    if args.command == "reset-schema":
        return reset_schema_command(args.scope)
    return 2


if __name__ == "__main__":
    sys.exit(main())
