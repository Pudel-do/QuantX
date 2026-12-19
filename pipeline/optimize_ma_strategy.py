"""Pipeline-Schritt: MA-Strategie je Asset (F-05.06; Q4, Q4c, Q18d, Q18g; AP 09).

Nach `process_prices`: je Asset mit `benchmark_flag = false` Kurs nach `quote_id` (EUR) aus
`price_features` lesen → Stichprobe nach `use_ma_training` → Grid-Optimierung
(`core.strategy.optimize`) → `ma_strategy` überschreiben und `sma_opt_short/long` setzen.

- `sma_opt_*` = gleitende Mittel des Kurses mit den optimalen Fenstern über die gesamte
  Historie (J5, Q20i), unabhängig von der Stichprobe.
- Zu kurze Historie oder Fehler: protokolliert, keine Zeile in `ma_strategy`, `sma_opt_*` NULL
  (Q18d, Q17e). Assets ohne Ergebnis in diesem Lauf (übersprungen, Fehler, Benchmark) werden
  am Ende bereinigt (J3).
"""

import logging

import pandas as pd

from core.indicators import sma
from core.strategy import MaOptimum, min_history, optimization_sample, optimize
from db.repositories.assets import AssetRepository
from db.repositories.ma_strategy import MaStrategyRepository
from db.repositories.pipeline_runs import utc_now
from db.repositories.prices import PriceRepository

log = logging.getLogger(__name__)


def sma_opt_frame(quotes: pd.Series, optimum: MaOptimum) -> pd.DataFrame:
    """`date`, `sma_opt_short`, `sma_opt_long` über die gesamte Historie (J5)."""
    return pd.DataFrame({
        "date": quotes.index,
        "sma_opt_short": sma(quotes, optimum.sma_short_window).to_numpy(),
        "sma_opt_long": sma(quotes, optimum.sma_long_window).to_numpy(),
    })


def strategy_row(asset_id: int, optimum: MaOptimum, ma_settings, optimized_at: str) -> dict:
    return {
        "asset_id": asset_id,
        "sma_short_window": optimum.sma_short_window,
        "sma_long_window": optimum.sma_long_window,
        "market_return": optimum.market_return,
        "strategy_return": optimum.strategy_return,
        "outperformance": optimum.outperformance,
        "use_train": bool(ma_settings.use_ma_training),
        "train_ratio": ma_settings.ma_train_ratio if ma_settings.use_ma_training else None,
        "sample_start": str(optimum.sample_start),
        "sample_end": str(optimum.sample_end),
        "optimized_at": optimized_at,
    }


def run(settings):
    ma = settings.ma_strategy
    quote_id = settings.data.quote_id
    sma1_values, sma2_values = ma.sma1_grid.values(), ma.sma2_grid.values()
    prices = PriceRepository()
    repository = MaStrategyRepository()
    optimized_at = utc_now()
    optimized = set()

    for ticker, asset_id in AssetRepository().get_ticker_ids(exclude_benchmark=True).items():
        try:
            quotes = prices.read_quotes(asset_id, quote_id)
            sample = optimization_sample(quotes, ma.use_ma_training, ma.ma_train_ratio)
            optimum = optimize(sample, sma1_values, sma2_values)
            if optimum is None:
                log.warning(f"{ticker}: {len(sample)} quotes in sample, at least "
                            f"{min_history(sma2_values)} needed, MA optimization skipped")
                continue
            repository.save(strategy_row(asset_id, optimum, ma, optimized_at),
                            sma_opt_frame(quotes, optimum))
            optimized.add(asset_id)
            log.info(f"{ticker}: optimal SMA {optimum.sma_short_window}/{optimum.sma_long_window}, "
                     f"outperformance {optimum.outperformance:.4f}")
        except Exception:
            log.exception(f"MA optimization failed for {ticker}, asset skipped")

    removed = repository.clear_except(optimized)
    if removed:
        log.info(f"Removed {removed} outdated ma_strategy rows")


if __name__ == "__main__":
    raise SystemExit("Bitte über run_pipeline.py starten.")
