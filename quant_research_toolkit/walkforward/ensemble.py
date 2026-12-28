"""Ensemble of parameter settings traded as one account (netted mix). See docs/ensemble.md."""
import numpy as np
import pandas as pd


def net_mix(positions, prices, cost=0, weights=None):
    """Mix of settings: each keeps its position until its own next change, the account holds the weighted sum
    (default: the average) and trades only the change, so opposite trades cancel. weights: one per setting
    (e.g. robust_fit's d_j; negative trades the mirror). positions: list of DataFrames (time x asset) of units
    held from each time on; prices: DataFrame (time x asset) on every time used, flat (0 units) at the last time of a session.
    cost: per unit traded, scalar or per-asset Series (0: add costs later from turnover). Returns by time: pnl, costs, turnover, turnover_avg."""
    held = [w.reindex(prices.index).ffill().fillna(0) for w in positions]
    trades = lambda w: w.diff().fillna(w).abs()
    weights = np.full(len(held), 1 / len(held)) if weights is None else np.asarray(weights)
    W = sum(w * h for w, h in zip(weights, held))
    return pd.DataFrame({"pnl": (W.shift(1) * prices.diff()).sum(axis=1),
                         "costs": (trades(W) * cost).sum(axis=1),
                         "turnover": trades(W).sum(axis=1),
                         "turnover_avg": sum(abs(w) * trades(h).sum(axis=1) for w, h in zip(weights, held)).to_numpy()}, index=prices.index)
