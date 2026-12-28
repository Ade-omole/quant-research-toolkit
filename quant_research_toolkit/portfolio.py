"""Fixed-weight portfolios with a rebalancing rule (band, daily, monthly or never) and trading costs."""
import numpy as np
import pandas as pd


def rebalance(returns, weights, rule="band", band=0.05, cost=0.0):
    """Fixed-weight portfolio. rule: "band" (reset if any weight drifts > band), "daily", "monthly", "never".
    cost: per side, fraction of amount traded; scalar or {asset: value or Series}, missing assets free.
    Returns (daily returns, weights, rebalance days as booleans)."""
    cols = list(weights)
    c = pd.DataFrame({k: cost.get(k, 0.0) if isinstance(cost, dict) else cost for k in cols}, index=returns.index).fillna(0.0)
    new_month = np.r_[False, returns.index.month[1:] != returns.index.month[:-1]]
    out, w, n = rebalance_paths(returns[cols].to_numpy()[None], list(weights.values()), rule, band, c.to_numpy(), new_month)
    return pd.Series(out[0], returns.index), pd.DataFrame(w[0], returns.index, cols), pd.Series(n[0], returns.index)


def rebalance_paths(r, weights, rule="band", band=0.05, cost=0.0, new_month=None):
    """Same rule on many paths: r is (paths, days, assets). Also used by bootstrap.py."""
    P, T, N = r.shape
    w = np.asarray(weights, dtype=float)
    cost = np.broadcast_to(np.asarray(cost, dtype=float), (T, N))
    new_month = np.zeros(T, bool) if new_month is None else new_month
    v = np.tile(w, (P, 1))
    out, wts, n = np.empty((P, T)), np.empty((P, T, N)), np.zeros((P, T), dtype=bool)
    for t in range(T):
        start = v.sum(axis=1)
        reb = {"daily": np.ones(P, bool), "never": np.zeros(P, bool),
               "monthly": np.full(P, bool(new_month[t])),
               "band": (np.abs(v / start[:, None] - w) > band).any(axis=1)}[rule] & (t > 0)
        total = start - (cost[t] * np.abs(v - w * start[:, None])).sum(axis=1)   # pay for the trades
        v = np.where(reb[:, None], w * total[:, None], v)
        n[:, t] = reb
        wts[:, t] = v / v.sum(axis=1, keepdims=True)
        v = v * (1 + r[:, t])
        out[:, t] = v.sum(axis=1) / start - 1
    return out, wts, n
