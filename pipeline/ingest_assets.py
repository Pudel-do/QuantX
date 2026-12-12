import pandas as pd
import numpy as np
from sqlalchemy import text
from db.engine import get_engine
from core.finance_adapter import FinanceAdapter
from core.asset_adapter import AssetRepository


def run(settings):
    # neue Liste statt Änderung der Konfiguration (Befund 9.6)
    bench_tick = settings.universe.benchmark_tick
    ticker_list = list(settings.universe.ticker) + [bench_tick]
    for ticker in ticker_list:
        AssetRepository().add_asset(ticker)
    AssetRepository().update_active_flag(ticker_list)
    AssetRepository().update_benchmark_flag(bench_tick)

if __name__ == "__main__":
    raise SystemExit("Bitte über run_pipeline.py starten.")