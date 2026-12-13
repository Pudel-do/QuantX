"""Tests AP 03: Assets, Stammdaten, Stock-Infos (F-01.01–F-01.05, F-14.04, F-14.05, A-02).

Yahoo ist gefälscht und zählt die `.info`-Aufrufe (MIGRATION_PLAN 6.4). Ticker: Test-Ticker (Q20m).
"""

from collections import Counter
from datetime import date

import pandas as pd
import pytest
from sqlalchemy import text

from config.settings import build_settings
from db.repositories.assets import AssetRepository
from tests.regression.reference import TEST_TICKERS

T1, T2, BENCH = TEST_TICKERS
DAY1, DAY2 = date(2026, 12, 11), date(2026, 12, 12)


class CountingFinanceAdapter:
    calls: Counter = Counter()
    infos: dict = {}

    def __init__(self, tick):
        self.tick = tick

    def get_stock_infos(self):
        CountingFinanceAdapter.calls[self.tick] += 1
        info = CountingFinanceAdapter.infos.get(self.tick)
        if isinstance(info, Exception):
            raise info
        return dict(info) if info is not None else {"trailingPegRatio": None}


def default_info(ticker):
    return {"longName": f"{ticker} Long", "shortName": f"{ticker} Short", "currency": "EUR",
            "quoteType": "ETF", "trailingPE": 20.5, "forwardPE": 18.0}


@pytest.fixture
def yahoo(monkeypatch):
    import pipeline.ingest_assets

    CountingFinanceAdapter.calls = Counter()
    CountingFinanceAdapter.infos = {t: default_info(t) for t in TEST_TICKERS}
    monkeypatch.setattr(pipeline.ingest_assets, "FinanceAdapter", CountingFinanceAdapter)
    return CountingFinanceAdapter


def make_settings(template_params, constants, ticker, bench=BENCH, forecast=()):
    template_params["universe"] = {"ticker": list(ticker), "benchmark_tick": bench,
                                   "forecast_ticker": list(forecast)}
    return build_settings(template_params, constants)


@pytest.fixture
def settings_factory(template_params, constants):
    import copy
    return lambda *a, **k: make_settings(copy.deepcopy(template_params), constants, *a, **k)


def assets_df(engine):
    return pd.read_sql("SELECT * FROM assets ORDER BY ticker", engine).set_index("ticker")


def infos_df(engine):
    return pd.read_sql(
        "SELECT a.ticker, s.as_of_date, s.measure, s.value FROM stock_infos s "
        "JOIN assets a USING (asset_id) ORDER BY 1, 2, 3", engine)


def run(settings, day=DAY1):
    from pipeline import ingest_assets
    ingest_assets.run(settings, as_of_date=day)


# --- F-01.01 / F-01.02 ----------------------------------------------------------

def test_master_data_and_flags(test_db, yahoo, settings_factory):
    run(settings_factory([T1, T2], forecast=[T1]))
    df = assets_df(test_db)
    assert list(df.index) == sorted(TEST_TICKERS)
    assert df.loc[T1, "short_name"] == f"{T1} Short" and df.loc[T1, "quote_type"] == "ETF"
    assert df["benchmark_flag"].to_dict() == {T1: 0, T2: 0, BENCH: 1}
    assert df["forecast_flag"].to_dict() == {T1: 1, T2: 0, BENCH: 0}


def test_info_called_once_per_asset_and_run(test_db, yahoo, settings_factory):
    settings = settings_factory([T1, T2])
    run(settings)
    assert yahoo.calls == Counter({t: 1 for t in TEST_TICKERS})
    run(settings)
    assert yahoo.calls == Counter({t: 2 for t in TEST_TICKERS})


def test_list_only_adds(test_db, yahoo, settings_factory):
    run(settings_factory([T1, T2]))
    run(settings_factory([T1]))  # T2 aus der Liste entfernt (Q17c)
    assert T2 in assets_df(test_db).index
    assert yahoo.calls[T2] == 2  # wird weiter aktualisiert (Q17a)


def test_changed_short_name_is_updated(test_db, yahoo, settings_factory):
    settings = settings_factory([T1, T2])
    run(settings)
    yahoo.infos[T1]["shortName"] = "Neuer Name"
    run(settings)
    assert assets_df(test_db).loc[T1, "short_name"] == "Neuer Name"


def test_missing_field_keeps_stored_value(test_db, yahoo, settings_factory):
    settings = settings_factory([T1, T2])
    run(settings)
    del yahoo.infos[T1]["shortName"]
    run(settings)
    assert assets_df(test_db).loc[T1, "short_name"] == f"{T1} Short"


def test_tickers_are_normalized(test_db, yahoo, settings_factory):
    run(settings_factory([T1.lower(), f" {T2} "], bench=BENCH.lower(), forecast=[T1.lower()]))
    df = assets_df(test_db)
    assert list(df.index) == sorted(TEST_TICKERS)
    assert df.loc[BENCH, "benchmark_flag"] == 1 and df.loc[T1, "forecast_flag"] == 1


# --- Fehlende Daten (Q17e, Entscheidung 1) --------------------------------------------

@pytest.mark.parametrize("failure", [ConnectionError("Abruf fehlgeschlagen"), None])
def test_new_ticker_without_info_not_created(test_db, yahoo, settings_factory, failure):
    yahoo.infos["TYPO.DE"] = failure  # None → fast leeres dict wie bei Yahoo
    run(settings_factory([T1, "TYPO.DE"]))
    df = assets_df(test_db)
    assert "TYPO.DE" not in df.index and T1 in df.index


def test_existing_asset_without_info_keeps_data(test_db, yahoo, settings_factory):
    settings = settings_factory([T1, T2])
    run(settings, DAY1)
    yahoo.infos[T1] = ConnectionError("Abruf fehlgeschlagen")
    run(settings, DAY2)
    df = assets_df(test_db)
    assert df.loc[T1, "long_name"] == f"{T1} Long"
    infos = infos_df(test_db)
    assert set(infos[infos["ticker"] == T1]["as_of_date"]) == {DAY1.isoformat()}


# --- F-01.03 / F-01.04 ------------------------------------------------------------

def test_benchmark_flag_uses_equality(test_db, yahoo, settings_factory):
    # `_` wäre bei LIKE ein Platzhalter und träfe auch "ABXC"
    yahoo.infos.update({"AB_C": default_info("AB_C"), "ABXC": default_info("ABXC")})
    run(settings_factory(["ABXC"], bench="AB_C"))
    df = assets_df(test_db)
    assert df.loc["AB_C", "benchmark_flag"] == 1 and df.loc["ABXC", "benchmark_flag"] == 0


def test_benchmark_change_moves_flag(test_db, yahoo, settings_factory):
    run(settings_factory([T1], bench=BENCH))
    run(settings_factory([T1], bench=T2))
    df = assets_df(test_db)
    assert df["benchmark_flag"].to_dict() == {T1: 0, T2: 1, BENCH: 0}


def test_ticker_ids_without_benchmark(test_db, yahoo, settings_factory):
    """Q20o: Fundamentaldaten nutzen die Asset-Liste ohne Benchmark."""
    run(settings_factory([T1, T2], bench=BENCH))
    repo = AssetRepository()
    assert set(repo.get_ticker_ids()) == {T1, T2, BENCH}
    assert set(repo.get_ticker_ids(exclude_benchmark=True)) == {T1, T2}


def test_forecast_flag_from_list_only(test_db, yahoo, settings_factory):
    run(settings_factory([T1, T2], forecast=[T1, T2]))
    run(settings_factory([T1, T2], forecast=[T2]))
    df = assets_df(test_db)
    assert df["forecast_flag"].to_dict() == {T1: 0, T2: 1, BENCH: 0}


def test_forecast_flag_never_for_benchmark(test_db, yahoo):
    repo = AssetRepository()
    repo.upsert_master_data(pd.DataFrame({"ticker": [T1, BENCH], "long_name": None, "short_name": None,
                                          "currency": None, "quote_type": None}))
    repo.set_benchmark(BENCH)
    repo.set_forecast_flags([T1, BENCH])  # an der Prüfung von settings vorbei
    df = assets_df(test_db)
    assert df.loc[BENCH, "forecast_flag"] == 0 and df.loc[T1, "forecast_flag"] == 1


def test_empty_forecast_list(test_db, yahoo, settings_factory):
    run(settings_factory([T1, T2], forecast=[]))
    assert assets_df(test_db)["forecast_flag"].sum() == 0


# --- F-14.04 / F-14.05 (A-02) ------------------------------------------------------

def test_stock_infos_long_format(test_db, yahoo, settings_factory):
    run(settings_factory([T1, T2]))
    infos = infos_df(test_db)
    assert len(infos) == 3 * 2
    row = infos[(infos["ticker"] == T1) & (infos["measure"] == "trailingPE")].iloc[0]
    assert row["value"] == 20.5 and row["as_of_date"] == DAY1.isoformat()


def test_missing_or_non_numeric_value_gives_no_row(test_db, yahoo, settings_factory):
    del yahoo.infos[T1]["forwardPE"]          # fehlt (z. B. ETF)
    yahoo.infos[T2]["forwardPE"] = "Infinity"  # nicht numerisch
    yahoo.infos[BENCH]["trailingPE"] = float("nan")
    run(settings_factory([T1, T2]))
    infos = infos_df(test_db)
    got = set(zip(infos["ticker"], infos["measure"]))
    assert got == {(T1, "trailingPE"), (T2, "trailingPE"), (BENCH, "forwardPE")}


def test_stock_infos_history_kept(test_db, yahoo, settings_factory):
    settings = settings_factory([T1, T2])
    run(settings, DAY1)
    yahoo.infos[T1]["trailingPE"] = 21.0
    run(settings, DAY2)
    run(settings, DAY2)  # zweiter Lauf am selben Tag: letzter gewinnt, keine Kopie
    infos = infos_df(test_db)
    t1 = infos[(infos["ticker"] == T1) & (infos["measure"] == "trailingPE")]
    assert t1[["as_of_date", "value"]].values.tolist() == [[DAY1.isoformat(), 20.5], [DAY2.isoformat(), 21.0]]


def test_default_as_of_date_is_utc_today(test_db, yahoo, settings_factory):
    from datetime import datetime, timezone
    from pipeline import ingest_assets

    ingest_assets.run(settings_factory([T1, T2]))
    assert set(infos_df(test_db)["as_of_date"]) == {datetime.now(timezone.utc).date().isoformat()}
