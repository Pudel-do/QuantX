"""U-Tests: Upsert und Ersetzen je Asset (F-X.02, Q8, Q12)."""

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import text

from misc.schema_utils import replace_for_asset, upsert
from tests.regression.reference import TEST_TICKERS


@pytest.fixture
def db_with_assets(test_db):
    with test_db.begin() as conn:
        for t in TEST_TICKERS:
            conn.execute(text("INSERT INTO assets (ticker) VALUES (:t)"), {"t": t})
    return test_db


def _raw(asset_id, dates, adj_close):
    return pd.DataFrame({"asset_id": asset_id, "date": dates, "adj_close": adj_close,
                         "volume": [100] * len(dates)})


def _read(engine, sql):
    return pd.read_sql(sql, engine)


def test_upsert_inserts_and_updates(db_with_assets):
    upsert("raw_prices", ["asset_id", "date"], _raw(1, ["2024-01-02", "2024-01-03"], [10.0, 11.0]))
    # rückwirkend angepasstes adj_close und ein neuer Tag
    upsert("raw_prices", ["asset_id", "date"], _raw(1, ["2024-01-03", "2024-01-04"], [10.5, 12.0]))

    df = _read(db_with_assets, "SELECT date, adj_close FROM raw_prices ORDER BY date")
    assert df["date"].tolist() == ["2024-01-02", "2024-01-03", "2024-01-04"]
    assert df["adj_close"].tolist() == [10.0, 10.5, 12.0]


def test_upsert_keeps_columns_not_in_data(db_with_assets):
    df = _raw(1, ["2024-01-02"], [10.0])
    df["close"] = 9.0
    upsert("raw_prices", ["asset_id", "date"], df)
    upsert("raw_prices", ["asset_id", "date"], _raw(1, ["2024-01-02"], [10.2]))
    row = _read(db_with_assets, "SELECT close, adj_close FROM raw_prices").iloc[0]
    assert row["close"] == 9.0 and row["adj_close"] == 10.2


def test_upsert_writes_nan_as_null(db_with_assets):
    upsert("raw_prices", ["asset_id", "date"], _raw(1, ["2024-01-02"], [np.nan]))
    with db_with_assets.connect() as conn:
        assert conn.execute(text("SELECT COUNT(*) FROM raw_prices WHERE adj_close IS NULL")).scalar_one() == 1


def test_upsert_handles_keyword_column(db_with_assets):
    # Spaltennamen werden quotiert: eigene Testtabelle mit dem SQL-Schlüsselwort `return`
    # (`return_features.return` heißt seit AP 07 `daily_returns`, Q12)
    with db_with_assets.begin() as conn:
        conn.execute(text('CREATE TABLE kw_test (asset_id INTEGER, date DATE, "return" REAL, '
                          'PRIMARY KEY (asset_id, date))'))
    df = pd.DataFrame({"asset_id": [1], "date": ["2024-01-02"], "return": [0.01]})
    upsert("kw_test", ["asset_id", "date"], df)
    df["return"] = 0.02
    upsert("kw_test", ["asset_id", "date"], df)
    assert _read(db_with_assets, 'SELECT "return" AS r FROM kw_test')["r"].tolist() == [0.02]


def test_upsert_rejects_unknown_columns(db_with_assets):
    df = _raw(1, ["2024-01-02"], [10.0])
    df["adjclose"] = 1.0
    with pytest.raises(ValueError, match="adjclose"):
        upsert("raw_prices", ["asset_id", "date"], df)


def test_upsert_requires_key_columns(db_with_assets):
    with pytest.raises(ValueError, match="Schlüsselspalten"):
        upsert("raw_prices", ["asset_id", "date"], _raw(1, ["2024-01-02"], [1.0]).drop(columns="date"))


def test_upsert_empty_frame_is_noop(db_with_assets):
    assert upsert("raw_prices", ["asset_id", "date"], _raw(1, [], [])) == 0


def _features(asset_id, dates, price):
    return pd.DataFrame({"asset_id": asset_id, "date": dates, "adj_close": price})


def test_replace_for_asset_leaves_other_assets(db_with_assets):
    replace_for_asset("price_features", 1, _features(1, ["2024-01-02", "2024-01-03"], [1.0, 2.0]))
    replace_for_asset("price_features", 2, _features(2, ["2024-01-02"], [5.0]))
    replace_for_asset("price_features", 1, _features(1, ["2024-01-03"], [3.0]))

    df = _read(db_with_assets, "SELECT asset_id, date, adj_close FROM price_features ORDER BY asset_id, date")
    assert df.values.tolist() == [[1, "2024-01-03", 3.0], [2, "2024-01-02", 5.0]]


def test_replace_for_asset_rolls_back_on_error(db_with_assets):
    replace_for_asset("price_features", 1, _features(1, ["2024-01-02"], [1.0]))
    broken = _features(1, ["2024-01-03", "2024-01-03"], [2.0, 2.5])  # doppelter Schlüssel
    with pytest.raises(Exception):
        replace_for_asset("price_features", 1, broken)
    df = _read(db_with_assets, "SELECT date, adj_close FROM price_features")
    assert df.values.tolist() == [["2024-01-02", 1.0]]  # Löschen zurückgerollt


def test_replace_for_asset_rejects_foreign_rows(db_with_assets):
    with pytest.raises(ValueError, match="anderer Assets"):
        replace_for_asset("price_features", 1, _features([1, 2], ["2024-01-02", "2024-01-02"], [1.0, 2.0]))
