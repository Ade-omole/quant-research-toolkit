"""Stationary block bootstrap of daily returns: normal ranges of return, drawdown and time under water, and fan charts."""
import numpy as np
import pandas as pd

from quant_research_toolkit.portfolio import rebalance_paths


def stationary_bootstrap(n_obs, horizon, n_paths=5000, mean_block=20, seed=0):
    """Index paths (n_paths x horizon), stationary bootstrap (Politis & Romano 1994): blocks of consecutive days,
    random lengths with mean `mean_block`, wrapping around the end."""
    rng = np.random.default_rng(seed)
    idx = np.empty((n_paths, horizon), dtype=int)
    idx[:, 0] = rng.integers(n_obs, size=n_paths)
    new_block = rng.random((n_paths, horizon)) < 1 / mean_block
    starts = rng.integers(n_obs, size=(n_paths, horizon))
    for t in range(1, horizon):
        idx[:, t] = np.where(new_block[:, t], starts[:, t], (idx[:, t - 1] + 1) % n_obs)
    return idx


def path_stats(r):
    """Total return, max drawdown and longest time under water for each path (rows of daily returns)."""
    eq = np.cumprod(1 + r, axis=1)
    dd = 1 - eq / np.maximum.accumulate(np.maximum(eq, 1), axis=1)       # the start counts as a high
    run = longest = np.zeros(len(r), dtype=int)
    for t in range(r.shape[1]):
        run = np.where(dd[:, t] > 0, run + 1, 0)
        longest = np.maximum(longest, run)
    return pd.DataFrame({"total %": 100 * (eq[:, -1] - 1), "max DD %": 100 * dd.max(axis=1), "longest under water (days)": longest})


def _paths(rets, idx, combos, cost, band):
    """Resampled columns, plus band-rule portfolios combos = {name: {column: weight}} built inside each path."""
    x = rets.dropna().to_numpy()
    paths = {col: x[idx, j] for j, col in enumerate(rets.columns)}
    for name, weights in (combos or {}).items():
        r = np.stack([paths[k] for k in weights], axis=2)
        paths[name] = rebalance_paths(r, list(weights.values()), "band", band, [(cost or {}).get(k, 0.0) for k in weights])[0]
    return paths


HORIZONS = {"3 months": 63, "6 months": 126, "12 months": 252}


def normal_ranges(rets, horizons=HORIZONS, n_paths=5000, mean_block=20, seed=0, combos=None, show=None, cost=None, band=0.05):
    """Bootstrap ranges per series and horizon; all columns resampled on the same days.
    cost = {column: cost per side}. show = names to report. Returns (table, sims)."""
    rows, sims = {}, {}
    for h_name, h in horizons.items():
        paths = _paths(rets, stationary_bootstrap(len(rets.dropna()), h, n_paths, mean_block, seed), combos, cost, band)
        for col in show or paths:
            s = sims[(col, h_name)] = path_stats(paths[col])
            ret, dd, uw = s["total %"], s["max DD %"], s["longest under water (days)"]
            rows[(col, h_name)] = {"return: 5% %": ret.quantile(0.05), "return: median %": ret.median(), "return: 95% %": ret.quantile(0.95),
                                   "P(loss) %": 100 * (ret < 0).mean(), "max DD: median %": dd.median(),
                                   "max DD: 95% %": dd.quantile(0.95), "max DD: 99% %": dd.quantile(0.99),
                                   "under water: median (days)": uw.median(), "under water: 95% (days)": uw.quantile(0.95)}
    return pd.DataFrame(rows).T.round(1), sims


def fan(rets, horizon, n_paths=5000, mean_block=20, seed=0, q=(0.05, 0.25, 0.5, 0.75, 0.95), combos=None, show=None, cost=None, band=0.05):
    """Percentiles of cumulative return (%) after each day, same paths as `normal_ranges`. Returns {name: DataFrame}."""
    paths = _paths(rets, stationary_bootstrap(len(rets.dropna()), horizon, n_paths, mean_block, seed), combos, cost, band)
    return {col: pd.DataFrame(np.quantile(100 * (np.cumprod(1 + paths[col], axis=1) - 1), q, axis=0).T,
                              index=np.arange(1, horizon + 1), columns=[f"{p:.0%}" for p in q]) for col in show or paths}
