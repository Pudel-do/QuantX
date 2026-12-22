"""I-Tests: Datenpipeline als protokollierter, idempotenter Lauf (F-X.03, F-X.04, F-13.03).

Kein Aufruf von Yahoo (MIGRATION_PLAN 6.4): `FinanceAdapter` ist gefälscht.
Ticker: Test-Ticker (Q20m).
"""

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import text

from config.settings import build_settings
from tests.regression.reference import TEST_TICKERS

TABLES = ["assets", "raw_prices", "fundamentals_raw", "fx_rates", "price_features",
          "return_features", "fundamentals"]
USD_EUR = 0.9


def fake_prices(ticker, n=180):
    """Deterministische Kurse je Ticker im Format von `FinanceAdapter.get_trade_data`."""
    rng = np.random.default_rng(sum(map(ord, ticker)))
    idx = pd.bdate_range("2024-01-01", periods=n, name="Date")
    close = 50 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    return pd.DataFrame({
        "Adj Close": close, "Close": close * 1.01, "High": close * 1.02,
        "Low": close * 0.98, "Open": close, "Volume": rng.integers(1_000, 5_000, n),
    }, index=idx)


def fake_fundamentals(ticker, endpoint):
    """FMP-Antwort im Format von `FinanceAdapter.get_fundamental` (zwei Geschäftsjahre)."""
    base = 1_000 + sum(map(ord, ticker))
    measures = {
        "income-statement": ["revenue", "ebitda", "operatingIncome", "netIncome"],
        "balance-sheet-statement": ["totalAssets", "retainedEarnings", "totalLiabilities"],
        "cash-flow-statement": ["accountsPayables", "operatingCashFlow", "netIncome"],
    }[endpoint]
    return [
        {"date": d, "period": "FY", "reportedCurrency": "USD", "symbol": ticker,
         **{m: base * (i + 1) + k for k, m in enumerate(measures)}}
        for i, d in enumerate(["2024-06-30", "2025-06-30"])
    ]


class FakeFinanceAdapter:
    failing: set = set()
    empty: set = set()
    no_fundamentals: set = set()
    fundamentals_requested: set = set()

    def __init__(self, tick):
        self.tick = tick

    @staticmethod
    def has_fmp_api_key():
        return True

    @staticmethod
    def mask_secret(message):
        return str(message)

    def get_fundamental(self, fd_kpi):
        FakeFinanceAdapter.fundamentals_requested.add(self.tick)
        if self.tick in self.no_fundamentals:
            return []
        return fake_fundamentals(self.tick, fd_kpi)

    def get_stock_infos(self):
        return {"longName": f"{self.tick} long", "shortName": f"{self.tick} short", "currency": "EUR", "quoteType": "ETF"}

    def get_fx_history(self, start):
        """Kurse wie `FinanceAdapter.get_fx_history`: konstanter Kurs ab `start` (nur EUR=X bekannt)."""
        if self.tick != "EUR=X":
            return pd.Series(dtype=float)
        return pd.Series(USD_EUR, index=pd.bdate_range(start, "2025-07-04", name="Date"))

    def get_trade_data(self, start):
        if self.tick in self.failing:
            raise ConnectionError("Abruf fehlgeschlagen")
        if self.tick in self.empty:
            return pd.DataFrame()
        return fake_prices(self.tick)


@pytest.fixture
def fake_sources(monkeypatch):
    import pipeline.ingest_assets
    import pipeline.ingest_fundamentals
    import pipeline.ingest_fx_rates
    import pipeline.ingest_raw_prices

    FakeFinanceAdapter.failing, FakeFinanceAdapter.empty = set(), set()
    FakeFinanceAdapter.no_fundamentals, FakeFinanceAdapter.fundamentals_requested = set(), set()
    monkeypatch.setattr(pipeline.ingest_assets, "FinanceAdapter", FakeFinanceAdapter)
    monkeypatch.setattr(pipeline.ingest_raw_prices, "FinanceAdapter", FakeFinanceAdapter)
    monkeypatch.setattr(pipeline.ingest_fundamentals, "FinanceAdapter", FakeFinanceAdapter)
    monkeypatch.setattr(pipeline.ingest_fx_rates, "FinanceAdapter", FakeFinanceAdapter)
    return FakeFinanceAdapter


@pytest.fixture
def test_settings(template_params, constants):
    template_params["universe"]["ticker"] = list(TEST_TICKERS[:2])
    template_params["universe"]["benchmark_tick"] = TEST_TICKERS[2]
    template_params["universe"]["forecast_ticker"] = [TEST_TICKERS[0]]
    return build_settings(template_params, constants)


def snapshot(engine):
    frames = {t: pd.read_sql(f"SELECT * FROM {t}", engine) for t in TABLES}
    return {t: df.sort_values(list(df.columns)).reset_index(drop=True) for t, df in frames.items()}


def runs(engine):
    return pd.read_sql("SELECT * FROM pipeline_runs ORDER BY run_id", engine)


def test_two_runs_are_idempotent(test_db, fake_sources, test_settings):
    from run_pipeline import run_data_pipeline

    r1 = run_data_pipeline(test_settings)
    first = snapshot(test_db)
    r2 = run_data_pipeline(test_settings)
    second = snapshot(test_db)

    assert len(first["raw_prices"]) == 3 * 180
    assert len(first["price_features"]) == 3 * 180
    for table in TABLES:
        pd.testing.assert_frame_equal(first[table], second[table], obj=table)

    log = runs(test_db)
    assert log["run_id"].tolist() == [r1, r2]
    assert log["status"].tolist() == ["success", "success"]
    assert log["pipeline"].unique().tolist() == ["data"]
    assert log["finished_at"].notna().all()


def test_retroactive_adjustment_is_updated(test_db, fake_sources, test_settings, monkeypatch):
    from run_pipeline import run_data_pipeline

    run_data_pipeline(test_settings)
    adjusted = lambda self, start: fake_prices(self.tick).assign(**{"Adj Close": lambda d: d["Adj Close"] * 0.9})
    monkeypatch.setattr(FakeFinanceAdapter, "get_trade_data", adjusted)
    run_data_pipeline(test_settings)

    expected = fake_prices(TEST_TICKERS[0])["Adj Close"].to_numpy() * 0.9
    raw = pd.read_sql("SELECT adj_close FROM raw_prices WHERE asset_id = 1 ORDER BY date", test_db)
    feat = pd.read_sql("SELECT adj_close FROM price_features WHERE asset_id = 1 ORDER BY date", test_db)
    np.testing.assert_allclose(raw["adj_close"], expected)
    np.testing.assert_allclose(feat["adj_close"], expected)  # Asset in EUR: unverändert


def test_step_failure_marks_run_failed(test_db, test_settings):
    from run_pipeline import run_data_pipeline

    def broken(settings):
        raise RuntimeError("Schritt kaputt")

    with pytest.raises(RuntimeError, match="Schritt kaputt"):
        run_data_pipeline(test_settings, steps=[("BROKEN", broken)])
    row = runs(test_db).iloc[-1]
    assert row["status"] == "failed" and row["finished_at"] is not None


def test_raw_prices_stored_in_original_currency(test_db, fake_sources, test_settings, monkeypatch):
    """AP 04 (F-02.01, F-03.01, Q3): ein USD-Asset wird ohne Umrechnung gespeichert."""
    from run_pipeline import run_data_pipeline

    usd_info = lambda self: {"longName": "x", "shortName": "x", "currency": "USD", "quoteType": "ETF"}
    monkeypatch.setattr(FakeFinanceAdapter, "get_stock_infos", usd_info)
    run_data_pipeline(test_settings)

    expected = fake_prices(TEST_TICKERS[0])
    stored = pd.read_sql(
        "SELECT a.currency, r.date, r.open, r.high, r.low, r.close, r.adj_close, r.volume "
        "FROM raw_prices r JOIN assets a USING (asset_id) WHERE a.ticker = :t ORDER BY r.date",
        test_db, params={"t": TEST_TICKERS[0]},
    )
    assert stored["currency"].unique().tolist() == ["USD"]
    assert stored["date"].tolist() == expected.index.strftime("%Y-%m-%d").tolist()
    for col, yf_col in [("open", "Open"), ("high", "High"), ("low", "Low"),
                        ("close", "Close"), ("adj_close", "Adj Close"), ("volume", "Volume")]:
        np.testing.assert_allclose(stored[col], expected[yf_col], err_msg=col)


def test_fundamentals_raw_filled_and_updated(test_db, fake_sources, test_settings, monkeypatch, caplog):
    """AP 05 (F-14.01, F-14.02): alle Assets ohne Benchmark (Q20o), nur konfigurierte
    Kennzahlen, Berichtswährung ohne Umrechnung, Upsert; ein Asset ohne Daten bricht nicht ab."""
    from run_pipeline import run_data_pipeline

    fake_sources.no_fundamentals = {TEST_TICKERS[1]}
    run_data_pipeline(test_settings)

    df = pd.read_sql(
        "SELECT a.ticker, f.report_date, f.period, f.measure, f.value, f.reported_currency "
        "FROM fundamentals_raw f JOIN assets a USING (asset_id)", test_db
    )
    measures = test_settings.constants["fundamentals"]["measures"]
    assert TEST_TICKERS[2] not in fake_sources.fundamentals_requested  # Benchmark nie angefragt (Q20o)
    assert fake_sources.fundamentals_requested == {TEST_TICKERS[0], TEST_TICKERS[1]}
    assert set(df["ticker"]) == {TEST_TICKERS[0]}
    assert len(df) == 2 * len(measures)
    assert set(df["measure"]) == set(measures)
    assert df["period"].unique().tolist() == ["FY"]
    assert df["reported_currency"].unique().tolist() == ["USD"]
    net_income = df[(df["ticker"] == TEST_TICKERS[0]) & (df["measure"] == "netIncome")
                    & (df["report_date"] == "2024-06-30")]["value"].tolist()
    gub = next(r for r in fake_fundamentals(TEST_TICKERS[0], "income-statement") if r["date"] == "2024-06-30")
    assert net_income == [gub["netIncome"]]  # GuV gewinnt vor Cashflow (F4)
    assert f"No fundamental data for {TEST_TICKERS[1]}" in caplog.text
    assert runs(test_db)["status"].tolist() == ["success"]

    changed = lambda self, fd_kpi: [] if self.tick in self.no_fundamentals else [
        {**r, "revenue": 1.0} if "revenue" in r else r for r in fake_fundamentals(self.tick, fd_kpi)
    ]
    monkeypatch.setattr(FakeFinanceAdapter, "get_fundamental", changed)
    run_data_pipeline(test_settings)

    revenue = pd.read_sql("SELECT value FROM fundamentals_raw WHERE measure = 'revenue'", test_db)
    assert revenue["value"].tolist() == [1.0] * 2
    assert pd.read_sql("SELECT COUNT(*) AS n FROM fundamentals_raw", test_db)["n"][0] == len(df)


def test_fundamentals_step_follows_raw_prices():
    """Schrittfolge nach Q18h: Rohpreise → Fundamentaldaten roh → FX → process_prices →
    MA-Strategie (AP 09) → Fundamentaldaten EUR."""
    from run_pipeline import data_steps

    names = [name for name, _ in data_steps()]
    order = ["INGEST RAW PRICES", "INGEST FUNDAMENTALS", "INGEST FX RATES",
             "PROCESS PRICES", "OPTIMIZE MA STRATEGY", "PROCESS FUNDAMENTALS"]
    assert [names.index(n) for n in order] == sorted(names.index(n) for n in order)


def test_fx_rates_and_fundamentals_in_eur(test_db, fake_sources, test_settings):
    """AP 06 (F-02.02, F-03.02, F-14.03): Assets in EUR, Fundamentaldaten in USD → nur USD
    wird geladen, ab dem frühesten Berichtsdatum − 7 Tage; EUR-Werte = Rohwert × Kurs."""
    from run_pipeline import run_data_pipeline

    run_data_pipeline(test_settings)

    fx = pd.read_sql("SELECT currency, MIN(date) AS first FROM fx_rates GROUP BY currency", test_db)
    assert fx["currency"].tolist() == ["USD"]
    assert fx["first"].tolist() == ["2024-06-24"]  # 2024-06-30 − 7 Tage = So 23.06. → erster Werktag
    joined = pd.read_sql(
        "SELECT r.value AS raw, f.value AS eur FROM fundamentals_raw r JOIN fundamentals f "
        "USING (asset_id, report_date, period, measure)", test_db)
    assert len(joined) == pd.read_sql("SELECT COUNT(*) AS n FROM fundamentals", test_db)["n"][0] > 0
    np.testing.assert_allclose(joined["eur"], joined["raw"] * USD_EUR)
    assert runs(test_db)["status"].tolist() == ["success"]


def test_missing_asset_data_does_not_abort(test_db, fake_sources, test_settings, caplog):
    from run_pipeline import run_data_pipeline

    fake_sources.failing = {TEST_TICKERS[0]}
    fake_sources.empty = {TEST_TICKERS[1]}
    run_data_pipeline(test_settings)

    assert runs(test_db)["status"].tolist() == ["success"]
    loaded = pd.read_sql(
        "SELECT DISTINCT a.ticker FROM price_features p JOIN assets a USING (asset_id)", test_db
    )["ticker"].tolist()
    assert loaded == [TEST_TICKERS[2]]
    assert f"Price download failed for {TEST_TICKERS[0]}" in caplog.text
    assert f"No price data for {TEST_TICKERS[1]}" in caplog.text
    assert "No raw prices for asset_id" in caplog.text


def test_process_prices_in_eur(test_db, fake_sources, test_settings, monkeypatch, caplog):
    """AP 07 (F-04.01, F-06.01): USD-Assets werden mit `fx_rates` in EUR umgerechnet,
    `volume` bleibt; bei konstantem Kurs sind die Log-Renditen gleich denen in USD."""
    from run_pipeline import run_data_pipeline

    usd_info = lambda self: {"longName": "x", "shortName": "x", "currency": "USD", "quoteType": "ETF"}
    monkeypatch.setattr(FakeFinanceAdapter, "get_stock_infos", usd_info)
    run_data_pipeline(test_settings)

    raw = fake_prices(TEST_TICKERS[0])
    feat = pd.read_sql(
        "SELECT p.* FROM price_features p JOIN assets a USING (asset_id) WHERE a.ticker = :t ORDER BY date",
        test_db, params={"t": TEST_TICKERS[0]})
    rets = pd.read_sql(
        "SELECT r.* FROM return_features r JOIN assets a USING (asset_id) WHERE a.ticker = :t ORDER BY date",
        test_db, params={"t": TEST_TICKERS[0]})
    assert len(feat) == len(rets) == len(raw)
    for col, yf_col in [("open", "Open"), ("high", "High"), ("low", "Low"),
                        ("close", "Close"), ("adj_close", "Adj Close")]:
        np.testing.assert_allclose(feat[col], raw[yf_col] * USD_EUR, err_msg=col)
    np.testing.assert_array_equal(feat["volume"], raw["Volume"])
    assert feat[["sma_opt_short", "sma_opt_long"]].isna().all().all()  # 180 Kurse < 282 (Q18d)
    expected = np.log(raw["Adj Close"] / raw["Adj Close"].shift(1)).to_numpy()
    np.testing.assert_allclose(rets["daily_returns"].iloc[1:], expected[1:])


def test_asset_without_fx_rate_is_skipped(test_db, fake_sources, test_settings, monkeypatch, caplog):
    """H2: Währung ohne Kurse → keine Features in Originalwährung, Lauf läuft weiter."""
    from run_pipeline import run_data_pipeline

    chf_for_first = lambda self: {"longName": "x", "shortName": "x", "quoteType": "ETF",
                                  "currency": "CHF" if self.tick == TEST_TICKERS[0] else "EUR"}
    monkeypatch.setattr(FakeFinanceAdapter, "get_stock_infos", chf_for_first)
    run_data_pipeline(test_settings)

    loaded = pd.read_sql("SELECT DISTINCT a.ticker FROM price_features p JOIN assets a USING (asset_id) "
                         "ORDER BY a.ticker", test_db)["ticker"].tolist()
    assert loaded == sorted(TEST_TICKERS[1:])
    assert "No FX rates for CHF" in caplog.text
    assert "No prices in EUR for asset_id 1, asset skipped" in caplog.text
    assert runs(test_db)["status"].tolist() == ["success"]


# --- AP 09: MA-Strategie (F-05.06; Q4c, Q18d, A-07, J3, J5) ---------------------------------

SMALL_GRID = {"sma1_grid": {"start": 2, "stop": 6, "step": 2},
              "sma2_grid": {"start": 10, "stop": 30, "step": 10}}


def small_grid_settings(template_params, constants):
    template_params["universe"]["ticker"] = list(TEST_TICKERS[:2])
    template_params["universe"]["benchmark_tick"] = TEST_TICKERS[2]
    template_params["universe"]["forecast_ticker"] = [TEST_TICKERS[0]]
    template_params["ma_strategy"].update(SMALL_GRID)
    return build_settings(template_params, constants)


def ma_rows(engine):
    return pd.read_sql("SELECT a.ticker, m.* FROM ma_strategy m JOIN assets a USING (asset_id) "
                       "ORDER BY a.ticker", engine)


def features_of(engine, ticker):
    return pd.read_sql("SELECT p.* FROM price_features p JOIN assets a USING (asset_id) "
                       "WHERE a.ticker = :t ORDER BY date", engine, params={"t": ticker})


def test_ma_strategy_written_for_assets_without_benchmark(test_db, fake_sources, template_params, constants):
    from run_pipeline import run_data_pipeline

    settings = small_grid_settings(template_params, constants)
    run_data_pipeline(settings)
    rows = ma_rows(test_db)

    assert rows["ticker"].tolist() == sorted(TEST_TICKERS[:2])  # ohne Benchmark (Q18d)
    assert rows["use_train"].tolist() == [0, 0]
    assert rows["train_ratio"].isna().all()  # nur bei use_train (J6)
    assert rows["sma_short_window"].isin([2, 4, 6]).all()
    assert rows["sma_long_window"].isin([10, 20, 30]).all()
    np.testing.assert_allclose(rows["outperformance"], rows["strategy_return"] - rows["market_return"])

    for _, row in rows.iterrows():
        feat = features_of(test_db, row["ticker"])
        assert row["sample_start"] == feat["date"].iloc[30]  # gemeinsames Fenster ab max(SMA2)
        assert row["sample_end"] == feat["date"].iloc[-1]
        # J5: gleitende Mittel über die gesamte Historie
        expected_short = feat["adj_close"].rolling(int(row["sma_short_window"])).mean()
        expected_long = feat["adj_close"].rolling(int(row["sma_long_window"])).mean()
        np.testing.assert_allclose(feat["sma_opt_short"], expected_short)
        np.testing.assert_allclose(feat["sma_opt_long"], expected_long)
        assert feat["sma_opt_long"].notna().sum() == len(feat) - int(row["sma_long_window"]) + 1

    bench = features_of(test_db, TEST_TICKERS[2])
    assert bench[["sma_opt_short", "sma_opt_long"]].isna().all().all()


def test_ma_strategy_overwritten_on_second_run(test_db, fake_sources, template_params, constants):
    from run_pipeline import run_data_pipeline

    settings = small_grid_settings(template_params, constants)
    run_data_pipeline(settings)
    first = ma_rows(test_db)
    run_data_pipeline(settings)
    second = ma_rows(test_db)

    assert len(second) == len(first) == 2  # eine Zeile je Asset (Q4c)
    cols = [c for c in first.columns if c != "optimized_at"]
    pd.testing.assert_frame_equal(first[cols], second[cols])
    assert (second["optimized_at"] >= first["optimized_at"]).all()
    assert features_of(test_db, TEST_TICKERS[0])["sma_opt_long"].notna().any()


def test_short_history_is_skipped(test_db, fake_sources, test_settings, caplog):
    """A-07: 180 Kurse < max(SMA2) + 2 = 282 → übersprungen, protokolliert, keine Zeile."""
    from run_pipeline import run_data_pipeline

    run_data_pipeline(test_settings)

    assert ma_rows(test_db).empty
    assert pd.read_sql("SELECT COUNT(*) AS n FROM price_features WHERE sma_opt_short IS NOT NULL "
                       "OR sma_opt_long IS NOT NULL", test_db)["n"].item() == 0
    assert f"{TEST_TICKERS[0]}: 180 quotes in sample, at least 282 needed" in caplog.text
    assert runs(test_db)["status"].tolist() == ["success"]


def test_outdated_results_are_removed(test_db, fake_sources, template_params, constants, caplog):
    """J3: Ein Asset ohne Ergebnis im aktuellen Lauf verliert Zeile und `sma_opt_*`."""
    import copy
    import logging

    from run_pipeline import run_data_pipeline

    caplog.set_level(logging.INFO, logger="pipeline.optimize_ma_strategy")
    default_params = copy.deepcopy(template_params)
    run_data_pipeline(small_grid_settings(template_params, constants))
    assert len(ma_rows(test_db)) == 2

    default_params["universe"]["ticker"] = list(TEST_TICKERS[:2])
    default_params["universe"]["benchmark_tick"] = TEST_TICKERS[2]
    default_params["universe"]["forecast_ticker"] = [TEST_TICKERS[0]]
    run_data_pipeline(build_settings(default_params, constants))  # Grid bis 280 → zu kurz

    assert ma_rows(test_db).empty
    assert features_of(test_db, TEST_TICKERS[0])[["sma_opt_short", "sma_opt_long"]].isna().all().all()
    assert "Removed 2 outdated ma_strategy rows" in caplog.text


def test_assets_removed_from_list_are_still_processed(test_db, fake_sources, template_params, constants):
    """A-05 (Regressionsprüfung Y3): Ein Ticker, der nicht mehr in `universe.ticker` steht, bleibt in
    `assets` (F-01.01) und erhält weiter Fundamentaldaten und MA-Strategie; die Benchmark nie."""
    import copy

    from run_pipeline import run_data_pipeline

    reduced = copy.deepcopy(template_params)
    run_data_pipeline(small_grid_settings(template_params, constants))
    first = ma_rows(test_db)

    reduced["universe"]["ticker"] = [TEST_TICKERS[0]]
    reduced["universe"]["benchmark_tick"] = TEST_TICKERS[2]
    reduced["universe"]["forecast_ticker"] = [TEST_TICKERS[0]]
    reduced["ma_strategy"].update(SMALL_GRID)
    fake_sources.fundamentals_requested = set()
    run_data_pipeline(build_settings(reduced, constants))
    second = ma_rows(test_db)

    assert second["ticker"].tolist() == sorted(TEST_TICKERS[:2])
    assert (second["optimized_at"] >= first["optimized_at"]).all()
    assert fake_sources.fundamentals_requested == {TEST_TICKERS[0], TEST_TICKERS[1]}
    assert runs(test_db)["status"].tolist() == ["success", "success"]
