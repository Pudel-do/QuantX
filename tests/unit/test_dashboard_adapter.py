"""U-Tests AP 12: Anzeigename (F-01.07, Q16), Auswahlabgleich (F-12.02, Q17g), Cache mit
Datenstand (F-13.02, Q9) und Datum des Datenstands (F-12.16, O1)."""

import os
import subprocess
import sys
from pathlib import Path

from dash import no_update

from core.dashboard_adapter import (DataCache, display_name, local_datetime, reconcile_selection,
                                    unique_labels)
from dashboard.sections.header import SELECTION_ID, SELECTION_STORE_ID, data_status_text, selection_update

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def run_in_timezone(tz: str, code: str) -> str:
    """Führt `code` in einem Unterprozess mit gesetzter Zeitzone aus (unter Windows fehlt
    `time.tzset`; die C-Laufzeit liest `TZ` beim Prozessstart)."""
    env = {**os.environ, "TZ": tz, "PYTHONPATH": str(PROJECT_ROOT)}
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                            env=env, cwd=PROJECT_ROOT, check=True)
    return result.stdout.strip()


# --- Anzeigename ------------------------------------------------------------------------------

def test_display_name_uses_selected_field():
    assert display_name("Microsoft", "Microsoft Corporation", "MSFT") == "Microsoft"
    assert display_name("Microsoft", "Microsoft Corporation", "MSFT", "long_name") == "Microsoft Corporation"


def test_display_name_fallback_to_other_field_then_ticker():
    assert display_name(None, "Netflix, Inc.", "NFLX") == "Netflix, Inc."
    assert display_name("   ", "Netflix, Inc.", "NFLX") == "Netflix, Inc."
    assert display_name("Netflix", None, "NFLX", "long_name") == "Netflix"
    assert display_name(None, None, "NFLX") == "NFLX"
    assert display_name(float("nan"), "", "NFLX") == "NFLX"


def test_display_name_collapses_whitespace():
    assert display_name("  iShares   Core  MSCI\tWorld ", None, "IWDA.L") == "iShares Core MSCI World"


def test_unique_labels_adds_ticker_only_for_duplicates():
    assert unique_labels({"A": "Gold", "B": "Gold", "C": "Silver"}) == {
        "A": "Gold (A)", "B": "Gold (B)", "C": "Silver"}


# --- Auswahl ----------------------------------------------------------------------------------

def test_reconcile_without_stored_selection_selects_all():
    assert reconcile_selection(None, ["MSFT", "NFLX"]) == ["MSFT", "NFLX"]


def test_reconcile_drops_unknown_keeps_order_and_empty_selection():
    assert reconcile_selection(["NFLX", "GONE", "MSFT", "NFLX"], ["MSFT", "NFLX"]) == ["NFLX", "MSFT"]
    assert reconcile_selection([], ["MSFT", "NFLX"]) == []


def test_reconcile_does_not_add_new_assets():
    assert reconcile_selection(["MSFT"], ["MSFT", "NFLX", "NEW"]) == ["MSFT"]


def test_reconcile_excludes_benchmark_because_not_available():
    # verfügbar sind nur auswählbare Assets (ohne Benchmark, `selectable_assets`)
    assert reconcile_selection(["IWDA.L", "MSFT"], ["MSFT"]) == ["MSFT"]


def test_selection_update_saves_dropdown_change():
    assert selection_update(SELECTION_ID, ["MSFT"], None, lambda s: s) == (no_update, ["MSFT"])
    assert selection_update(SELECTION_ID, None, ["MSFT"], lambda s: s) == (no_update, [])


def test_selection_update_shows_reconciled_store_on_load():
    reconcile = lambda stored: reconcile_selection(stored, ["MSFT", "NFLX"])  # noqa: E731
    assert selection_update(None, None, None, reconcile) == (["MSFT", "NFLX"], no_update)
    assert selection_update(SELECTION_STORE_ID, None, ["NFLX", "GONE"], reconcile) == (["NFLX"], no_update)
    # Speicher entspricht der Anzeige → keine erneute Aktualisierung
    assert selection_update(SELECTION_STORE_ID, ["NFLX"], ["NFLX"], reconcile) == (no_update, no_update)


# --- Cache ------------------------------------------------------------------------------------

class Loader:
    def __init__(self):
        self.calls = 0

    def __call__(self):
        self.calls += 1
        return self.calls


def test_cache_hit_for_same_data_version():
    loader = Loader()
    cache = DataCache(lambda: 7)
    assert cache.get("k", loader) == 1
    assert cache.get("k", loader) == 1
    assert loader.calls == 1


def test_cache_reloads_once_after_new_data_version():
    version = {"v": 7}
    loader, other = Loader(), Loader()
    cache = DataCache(lambda: version["v"])
    cache.get("k", loader), cache.get("o", other)
    version["v"] = 8
    assert cache.get("k", loader) == 2
    assert cache.get("k", loader) == 2
    assert loader.calls == 2
    assert cache.get("o", other) == 2  # alle alten Einträge verworfen


def test_cache_without_any_successful_run():
    loader = Loader()
    cache = DataCache(lambda: None)
    cache.get("k", loader), cache.get("k", loader)
    assert loader.calls == 1


# --- Datenstand -------------------------------------------------------------------------------

def test_local_datetime_converts_utc_to_local_time():
    code = ("from core.dashboard_adapter import local_datetime; "
            "print(local_datetime('2026-12-20 03:00:00'), '|', local_datetime('2026-12-20 12:05:59'))")
    assert run_in_timezone("EST5EDT", code) == "19.12.2026 22:00 | 20.12.2026 07:05"
    assert local_datetime(None) is None and local_datetime("") is None


def test_data_status_text_uses_label_datenstand():
    assert data_status_text({"data": "20.12.2026 14:35", "forecast": None}) == \
        "Datenstand: 20.12.2026 14:35 · Forecast: –"
