"""Eingefrorene Kopie der Optimierer und der Stückzahl-Logik aus `main` @ d9fe228,
`core/portfolio_generator.py:19-93, 124-141, 151-200`
(inkl. `get_returns`, `:35-53`) (MIGRATION_PLAN Kap. 6.3; Referenz für die
R-Tests in AP 14).

Inhalt unverändert bis auf Docstrings, den Konstruktor (ohne `read_json("parameter.json")`, das
Investment wird übergeben) und das Weglassen nicht benötigter Methoden. Die Max-Sharpe-Zielfunktion
enthält den Faktor T/n (A-19), die Gewichte werden auf 3 Stellen gerundet (A-25).
"""

import math

import numpy as np
import pandas as pd
import scipy.optimize as sco


class PortfolioGenerator:
    def __init__(self, returns, investment=None):
        self.rets = returns
        try:
            self.ticks = returns.columns
        except:  # noqa: E722 – wie im Original
            pass
        self.params = {"investment": investment}

    def _init_params(self):
        noa = len(self.rets.columns)
        bounds = tuple((0, 1) for x in range(noa))
        eweights = np.array(noa * [1. / noa])
        constraints = (
            {'type': 'eq',
             'fun': lambda x: np.sum(x) - 1}
        )
        self.noa = noa
        self.bounds = bounds
        self.eweights = eweights
        self.constraints = constraints

    def get_returns(self, weights):
        port_rets = pd.DataFrame(index=self.rets.index)
        for tick, weight in weights.items():
            try:
                weighted_rets = self.rets[tick] * weight
                port_rets[tick] = weighted_rets
            except:  # noqa: E722 – wie im Original (dort mit Logging)
                pass
        port_rets = port_rets.sum(axis=1)
        return port_rets

    def get_max_sharpe_weights(self):
        self._init_params()
        opt = sco.minimize(self._neg_sharpe_ratio,
                           self.eweights,
                           bounds=self.bounds,
                           constraints=self.constraints,
                           method='SLSQP')
        opt_weights = opt['x'].round(3)
        return self._create_weight_dict(ticks=self.ticks, weights=opt_weights)

    def get_min_var_weights(self):
        self._init_params()
        opt = sco.minimize(self._annualized_volatility,
                           self.eweights,
                           bounds=self.bounds,
                           constraints=self.constraints,
                           method='SLSQP')
        opt_weights = opt['x'].round(3)
        return self._create_weight_dict(ticks=self.ticks, weights=opt_weights)

    def get_actual_invest(self, weights, actual_quotes):
        weight_dict = {}
        long_pos_dict = {}
        invest = self.params["investment"]
        for tick, weight in weights.items():
            long_pos_list = []
            actual_quote = actual_quotes[tick]
            raw_amount = invest * weight
            n_shares = raw_amount / actual_quote
            n_shares_adj = int(math.floor(n_shares))
            weight_adj = actual_quote * n_shares_adj
            weight_adj = weight_adj / invest
            tick_invest = n_shares_adj * actual_quote
            long_pos_list.append(n_shares_adj)
            long_pos_list.append(tick_invest)
            weight_dict[tick] = weight_adj
            long_pos_dict[tick] = long_pos_list
        return weight_dict, long_pos_dict

    def _annualized_volatility(self, weights):
        ann_std = np.dot(weights.T, np.dot(self.rets.cov() * 252, weights))
        return np.sqrt(ann_std)

    def _annualized_return(self, weights):
        ann_rets = (self.rets * weights).sum()
        return ann_rets.mean() * 252

    def _neg_sharpe_ratio(self, weights):
        ann_ret = self._annualized_return(weights=weights)
        ann_vola = self._annualized_volatility(weights=weights)
        return -(ann_ret / ann_vola)

    def _create_weight_dict(self, ticks, weights):
        return dict(zip(list(ticks), list(weights)))


def return_cleaning(returns):
    """`main:core/dashboard_adapter.py:1151-1158`: erste Zeile verwerfen, NaN → 0."""
    return returns.iloc[1:].fillna(0)


def update_custom_weights_store(new_constituents, input_values, input_ids, stored_weights):
    """Callback-Rumpf `main:core/dashboard_adapter.py:757-822` ohne Dash-Dekorator."""
    stored_prev = (stored_weights or {}).copy()
    new_constituents = new_constituents or []

    working = stored_prev.copy()
    if input_values and input_ids:
        for item, val in zip(input_ids, input_values):
            ticker = item.get("ticker")
            if ticker is None:
                continue
            try:
                working[ticker] = float(val) if (val is not None) else 0.0
            except Exception:
                working[ticker] = 0.0

    if not new_constituents:
        return {}

    prev_keys = set(stored_prev.keys())
    new_keys = set(new_constituents)
    removed = prev_keys - new_keys
    filtered = {t: float(working.get(t, 0.0)) for t in new_constituents}

    if removed:
        removed_weight = sum(stored_prev.get(r, 0.0) for r in removed)
        remaining_prev_sum = sum(stored_prev.get(t, 0.0) for t in new_constituents)
        if abs(remaining_prev_sum) < 1e-12 and abs(removed_weight) < 1e-12:
            return {t: 0.0 for t in new_constituents}

        n = len(new_constituents)
        delta_per = removed_weight / n

        adjusted = {t: float(filtered.get(t, 0.0)) + delta_per for t in new_constituents}
        for k in adjusted:
            if adjusted[k] < 0:
                adjusted[k] = 0.0

        s = sum(adjusted.values())
        if s <= 1e-12:
            eq = 1.0 / n
            return {t: eq for t in new_constituents}
        else:
            normalized = {t: adjusted[t] / s for t in new_constituents}
            return normalized

    result = {t: float(working.get(t, 0.0)) for t in new_constituents}
    return result
