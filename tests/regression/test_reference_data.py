"""R-Hilfsfunktionen (F-X.08, Q20h d): Manifest, skip bei Fehlen, Fehler bei Abweichung."""

import json

import pandas as pd
import pytest

from tests.regression import reference
from tests.regression.reference import (
    ALL_TICKERS_ENV,
    MAX_REL_QUOTE_DIFF,
    REGRESSION_TICKERS,
    TEST_TICKERS,
    file_sha256,
    load_manifest,
    load_reference,
    reference_path,
    regression_tickers,
    select_tickers,
    with_main_quotes,
)


@pytest.fixture
def fake_reference(tmp_path):
    root = tmp_path / "root"
    (root / "data").mkdir(parents=True)
    ok = root / "data" / "ok.csv"
    ok.write_text("idx,A\n0,1\n", encoding="utf-8")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"files": {
        "data/ok.csv": {"sha256": file_sha256(ok), "size": ok.stat().st_size},
        "data/missing.csv": {"sha256": "0" * 64, "size": 1},
    }}), encoding="utf-8")
    return root, manifest


def test_reference_path_returns_verified_file(fake_reference):
    root, manifest = fake_reference
    assert reference_path("data/ok.csv", root=root, manifest_path=manifest) == root / "data" / "ok.csv"


def test_missing_reference_file_skips(fake_reference):
    root, manifest = fake_reference
    with pytest.raises(pytest.skip.Exception):
        reference_path("data/missing.csv", root=root, manifest_path=manifest)


def test_changed_reference_file_fails(fake_reference):
    root, manifest = fake_reference
    (root / "data" / "ok.csv").write_text("idx,A\n0,2\n", encoding="utf-8")
    with pytest.raises(pytest.fail.Exception, match="weicht vom Manifest ab"):
        reference_path("data/ok.csv", root=root, manifest_path=manifest)


def test_unregistered_file_is_an_error(fake_reference):
    root, manifest = fake_reference
    with pytest.raises(KeyError):
        reference_path("data/other.csv", root=root, manifest_path=manifest)


def test_select_tickers():
    wide = pd.DataFrame({t: [1.0] for t in TEST_TICKERS + ("X.DE",)})
    assert list(select_tickers(wide).columns) == list(TEST_TICKERS)
    long = pd.DataFrame({"TICKER": ["X.DE", TEST_TICKERS[0]], "v": [1, 2]})
    assert select_tickers(long)["v"].tolist() == [2]
    assert list(select_tickers({t: 1 for t in TEST_TICKERS + ("X.DE",)})) == list(TEST_TICKERS)


def test_manifest_covers_reference_dirs():
    files = load_manifest()["files"]
    assert len(files) == 23
    assert all(p.split("/")[0] in reference.REFERENCE_DIRS for p in files)


@pytest.mark.regression
@pytest.mark.parametrize("rel_path", sorted(load_manifest()["files"]))
def test_reference_files_match_manifest(rel_path):
    reference_path(rel_path)


@pytest.mark.regression
def test_test_tickers_present_in_reference():
    quotes = load_reference("data/raw/closing_quotes.csv")
    assert set(TEST_TICKERS) <= set(quotes.columns)
    model_data = load_reference("data/processed/model_data.pkl")
    assert set(TEST_TICKERS) <= set(model_data)


def test_regression_tickers_default_and_all(monkeypatch):
    monkeypatch.delenv(ALL_TICKERS_ENV, raising=False)
    assert regression_tickers() == TEST_TICKERS
    monkeypatch.setenv(ALL_TICKERS_ENV, "1")
    if not (reference.PROJECT_ROOT / reference.MAIN_QUOTES_FILE).exists():
        pytest.skip("Referenzdatei fehlt")
    all_tickers = regression_tickers()
    assert len(all_tickers) == 36 and set(TEST_TICKERS) <= set(all_tickers)


def test_features_quotes_close_to_main_quotes():
    """H-04: `ADJUSTED_CLOSE` der features-Datei weicht höchstens um float32-Genauigkeit ab."""
    trading = select_tickers(load_reference("features/daily_trading_data.pkl"), REGRESSION_TICKERS)
    replaced = with_main_quotes(trading)
    for ticker, data in trading.items():
        data.index = pd.to_datetime(data.index)
        original, main_quote = data["ADJUSTED_CLOSE"], replaced[ticker]["ADJUSTED_CLOSE"]
        rel = ((original - main_quote).abs() / main_quote.abs()).max()
        assert rel < MAX_REL_QUOTE_DIFF, ticker
        unchanged = [c for c in data.columns if c != "ADJUSTED_CLOSE"]
        pd.testing.assert_frame_equal(replaced[ticker][unchanged], data[unchanged])
