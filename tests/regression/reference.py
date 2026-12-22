"""Zugriff auf die Referenzdaten aus `main` (Q20h d, Variante D1; H-01, H-02).

Die Dateien in `data/` und `features/` bleiben lokal (gitignored). Das
versionierte Manifest `reference_manifest.json` hält ihre SHA-256-Prüfsummen fest:
- Datei fehlt → Test wird übersprungen (`pytest.skip`).
- Prüfsumme weicht ab → Test schlägt mit Hinweis fehl (`pytest.fail`).

Test-Ticker (festgelegt 2026-12-12): Regressionstests prüfen nicht alle 36
Ticker der Referenzdaten, sondern nur `TEST_TICKERS`.

Erweiterter Lauf (Regressionsprüfung Phase 8, Y2): Mit der Umgebungsvariablen
`QUANTX_REGRESSION_ALL=1` laufen die R-Tests je Ticker über alle Ticker der Referenzdaten
(`REGRESSION_TICKERS`). Ohne die Variable gilt weiter `TEST_TICKERS` (Q20m).
"""

from __future__ import annotations

import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = Path(__file__).resolve().parent / "reference_manifest.json"
REFERENCE_DIRS = ("data", "features")

# 4GLD.DE und GAGG.MI: Historie ab 2020-01-02 (zwei Börsenplätze);
# LYP6.DE: kurze Historie ab 2024-02-19 (Beispiel aus H-02).
TEST_TICKERS: tuple[str, ...] = ("4GLD.DE", "GAGG.MI", "LYP6.DE")
ALL_TICKERS_ENV = "QUANTX_REGRESSION_ALL"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_manifest(root: Path = PROJECT_ROOT) -> dict:
    """Erzeugt das Manifest aus dem aktuellen Stand (nur einmalig, Referenzstand aus `main`)."""
    files = {}
    for dir_name in REFERENCE_DIRS:
        for path in sorted((root / dir_name).rglob("*")):
            if path.is_file():
                rel = path.relative_to(root).as_posix()
                files[rel] = {"sha256": file_sha256(path), "size": path.stat().st_size}
    return {
        "description": "Referenzdaten aus main @ d9fe228 (H-01, H-02); Dateien bleiben lokal.",
        "files": files,
    }


@lru_cache(maxsize=None)
def load_manifest(manifest_path: Path = MANIFEST_PATH) -> dict:
    return json.loads(manifest_path.read_text(encoding="utf-8"))


@lru_cache(maxsize=None)
def _verified(path: Path, expected: str, mtime_ns: int) -> bool:
    return file_sha256(path) == expected


def reference_path(rel_path: str, root: Path = PROJECT_ROOT,
                   manifest_path: Path = MANIFEST_PATH) -> Path:
    """Pfad einer geprüften Referenzdatei; `skip` bei Fehlen, `fail` bei Abweichung."""
    entry = load_manifest(manifest_path)["files"].get(rel_path)
    if entry is None:
        raise KeyError(f"{rel_path} ist nicht im Referenz-Manifest eingetragen")
    path = root / rel_path
    if not path.exists():
        pytest.skip(f"Referenzdatei fehlt: {rel_path}")
    if not _verified(path, entry["sha256"], path.stat().st_mtime_ns):
        pytest.fail(
            f"Referenzdatei {rel_path} weicht vom Manifest ab (Prüfsumme). "
            "Sicherungskopie von data/ und features/ zurückspielen."
        )
    return path


def load_reference(rel_path: str, **kwargs):
    """Lädt eine geprüfte Referenzdatei (`.csv` mit Index in Spalte 0, `.pkl`)."""
    path = reference_path(rel_path, **kwargs)
    if path.suffix == ".csv":
        return pd.read_csv(path, index_col=0)
    if path.suffix == ".pkl":
        return pd.read_pickle(path)
    raise ValueError(f"Nicht unterstütztes Format: {path.suffix}")


def regression_tickers() -> tuple[str, ...]:
    """Ticker der R-Tests: `TEST_TICKERS` oder, mit `QUANTX_REGRESSION_ALL=1`, alle der Referenz.

    Die Tickerliste stammt aus dem Kopf von `data/raw/closing_quotes.csv` (alle Referenzdateien
    enthalten dieselben 36 Ticker); die Prüfsumme prüfen die Tests beim Laden. Fehlt die Datei,
    bleibt es bei `TEST_TICKERS` (die Tests werden dann ohnehin übersprungen).
    """
    if os.environ.get(ALL_TICKERS_ENV) != "1":
        return TEST_TICKERS
    path = PROJECT_ROOT / "data" / "raw" / "closing_quotes.csv"
    if not path.exists():
        return TEST_TICKERS
    return tuple(sorted(pd.read_csv(path, index_col=0, nrows=0).columns))


REGRESSION_TICKERS: tuple[str, ...] = regression_tickers()


MAIN_QUOTES_FILE = "data/raw/closing_quotes.csv"
MAX_REL_QUOTE_DIFF = 1e-6


def with_main_quotes(trading: dict) -> dict:
    """Tagesdaten aus `features/daily_trading_data.pkl` mit dem Kurs aus `main` (H-04).

    `ADJUSTED_CLOSE` stammt in der features-Datei aus einem späteren Yahoo-Abruf (bis 2026-02-27)
    und weicht bei 10 der 36 Ticker relativ um bis zu ~6e-7 (float32-Genauigkeit) von den Kursen ab,
    mit denen `main` Renditen und Indikatoren berechnet hat (`closing_quotes.csv`, bis 2026-02-20).
    Damit R-Tests gleiche Eingaben vergleichen, wird `ADJUSTED_CLOSE` an den gemeinsamen Tagen durch
    den Kurs aus `main` ersetzt; OHLC ohne Anpassung und Volumen bleiben unverändert.
    `test_reference_data.py` prüft, dass die Abweichung unter `MAX_REL_QUOTE_DIFF` bleibt.
    """
    quotes = load_reference(MAIN_QUOTES_FILE)
    quotes.index = pd.to_datetime(quotes.index)
    result = {}
    for ticker, data in trading.items():
        data = data.copy()
        data.index = pd.to_datetime(data.index)
        main_quote = quotes[ticker].dropna()
        common = data.index.intersection(main_quote.index)
        data.loc[common, "ADJUSTED_CLOSE"] = main_quote.loc[common]
        result[ticker] = data
    return result


def select_tickers(obj, tickers=TEST_TICKERS):
    """Beschränkt Referenzdaten auf die Test-Ticker.

    dict (Ticker → Wert), DataFrame mit Tickern als Spalten oder
    DataFrame im Langformat mit Spalte `TICKER`.
    """
    tickers = list(tickers)
    if isinstance(obj, dict):
        return {t: obj[t] for t in tickers}
    if isinstance(obj, pd.DataFrame):
        if "TICKER" in obj.columns:
            return obj[obj["TICKER"].isin(tickers)]
        return obj[tickers]
    raise TypeError(f"Nicht unterstützter Typ: {type(obj).__name__}")
