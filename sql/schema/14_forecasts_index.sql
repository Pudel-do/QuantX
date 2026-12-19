-- Index für den Out-of-Sample-Backtest und die neueste Prognose je Asset (Q7c, F-08.05).
CREATE INDEX IF NOT EXISTS idx_forecasts_asset_kind_target ON forecasts (asset_id, kind, target_date);
