"""R-Hilfsfunktionen (F-X.08, Q20h d): Manifest, skip bei Fehlen, Fehler bei Abweichung."""

import json

import pandas as pd
import pytest

from tests.regression import reference
from tests.regression.reference import (
    TEST_TICKERS,
    file_sha256,
    load_manifest,
    load_reference,
    reference_path,
    select_tickers,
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
