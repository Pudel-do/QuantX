"""Wartungsbefehle (E-08). Jeder Befehl verlangt eine Bestätigung.

Aufruf:
    python run_maintenance.py reset-schema --derived | --raw | --all
    python run_maintenance.py remove-asset <TICKER>
    python run_maintenance.py deactivate-tuned <TICKER>

Umfang (E-10):
    --derived  nur abgeleitete Tabellen
    --raw      Roh- und abgeleitete Tabellen; `assets` bleibt (asset_id stabil, Q20n)
    --all      alle Tabellen, auch `assets` und Historie (nicht wiederherstellbar)

remove-asset (F-01.06, Q17d, AP 11b, N5): löscht das Asset mit allen Daten in allen Tabellen
(eine Transaktion) und danach den Ordner `models/<TICKER>/`. `fx_rates` und `pipeline_runs`
bleiben. Abbruch, solange der Ticker noch in `universe.ticker`, `benchmark_tick` oder
`forecast_ticker` steht (sonst legt ihn der nächste Datenlauf neu an, Q17c).

deactivate-tuned (Q19e, AP 11b, N6): schaltet die aktive getunte Konfiguration ab, nichts wird
gelöscht. Die aktive Version bleibt bis zum nächsten Forecast-Lauf, der unter den übrigen
Konfigurationen neu auswählt.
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

    remove = sub.add_parser("remove-asset", help="Asset mit allen Daten und Modelldateien löschen")
    remove.add_argument("ticker")
    tuned = sub.add_parser("deactivate-tuned", help="aktive getunte Konfiguration abschalten")
    tuned.add_argument("ticker")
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


def configured_tickers(settings) -> set[str]:
    """Ticker, die die Konfiguration bei jedem Datenlauf anlegt bzw. markiert (Q17c, Q5g)."""
    u = settings.universe
    return {t.upper().strip() for t in (*u.ticker, u.benchmark_tick, *u.forecast_ticker)}


def _asset_id(ticker: str) -> int | None:
    from db.repositories.assets import AssetRepository

    return AssetRepository().get_ticker_ids().get(ticker)


def remove_asset_command(ticker: str, settings, input_fn=input) -> int:
    import shutil

    from db.repositories.assets import AssetRepository
    from pipeline.forecast.refit import MODELS_DIR, safe_dir_name

    ticker = ticker.upper().strip()
    if ticker in configured_tickers(settings):
        print(f"{ticker} steht noch in parameter.json (ticker, benchmark_tick oder forecast_ticker). "
              "Erst dort entfernen, sonst legt der nächste Datenlauf das Asset neu an. Nichts geändert.")
        return 1
    asset_id = _asset_id(ticker)
    if asset_id is None:
        print(f"Asset {ticker} nicht vorhanden, nichts geändert.")
        return 1
    repo = AssetRepository()
    counts = repo.asset_data_counts(asset_id)
    model_dir = MODELS_DIR / safe_dir_name(ticker)
    lines = "\n".join(f"  {table}: {n}" for table, n in counts.items())
    prompt = (f"Asset {ticker} (asset_id {asset_id}) wird mit allen Daten gelöscht "
              f"(nicht wiederherstellbar):\n{lines}\n"
              f"  Modelldateien: {model_dir if model_dir.exists() else '(keine)'}\n"
              "fx_rates und pipeline_runs bleiben unverändert.")
    if not _confirm(prompt, ticker, input_fn):
        print("Abgebrochen, nichts geändert.")
        return 1
    deleted = repo.remove_asset(asset_id)
    log.info(f"Asset {ticker} (asset_id {asset_id}) removed: {deleted}")
    if model_dir.exists():
        shutil.rmtree(model_dir)
        log.info(f"Model files of {ticker} removed: {model_dir}")
    print(f"Asset {ticker} entfernt.")
    return 0


def deactivate_tuned_command(ticker: str, input_fn=input) -> int:
    from db.repositories.model_configs import ModelConfigRepository

    ticker = ticker.upper().strip()
    asset_id = _asset_id(ticker)
    if asset_id is None:
        print(f"Asset {ticker} nicht vorhanden, nichts geändert.")
        return 1
    repo = ModelConfigRepository()
    active = repo.active_tuned(asset_id)
    if not active:
        print(f"{ticker} hat keine aktive getunte Konfiguration, nichts geändert.")
        return 1
    names = ", ".join(f"{name} (config {cid})" for cid, name in active)
    prompt = (f"Getunte Konfiguration von {ticker} wird deaktiviert: {names}\n"
              "Konfiguration, Versionen und Prognosen bleiben erhalten. Die aktive Version bleibt "
              "bis zum nächsten Forecast-Lauf, der unter den übrigen Konfigurationen neu auswählt.")
    if not _confirm(prompt, ticker, input_fn):
        print("Abgebrochen, nichts geändert.")
        return 1
    n = repo.deactivate_tuned(asset_id)
    log.info(f"{ticker}: {n} tuned model config(s) deactivated")
    print(f"{n} getunte Konfiguration(en) von {ticker} deaktiviert.")
    return 0


def main(argv=None) -> int:
    from dotenv import load_dotenv
    from core.logging_config import setup_logging

    args = _build_parser().parse_args(argv)
    load_dotenv()
    setup_logging()

    if args.command == "reset-schema":
        return reset_schema_command(args.scope)
    if args.command == "remove-asset":
        from config.settings import load_settings
        return remove_asset_command(args.ticker, load_settings())
    if args.command == "deactivate-tuned":
        return deactivate_tuned_command(args.ticker)
    return 2


if __name__ == "__main__":
    sys.exit(main())
