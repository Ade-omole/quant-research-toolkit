import numpy as np
import pandas as pd

from quant_research_toolkit.bootstrap import normal_ranges, stationary_bootstrap
from quant_research_toolkit.portfolio import rebalance


def test_bootstrap_indices_and_block_length():
    idx = stationary_bootstrap(n_obs=500, horizon=200, n_paths=2000, mean_block=20)
    assert idx.shape == (2000, 200) and idx.min() >= 0 and idx.max() < 500
    breaks = (np.diff(idx, axis=1) != 1).mean()                    # new blocks (and wrap-arounds) per day
    assert abs(breaks - 1 / 20) < 0.01


def test_normal_ranges_runs(days, rng):
    rets = pd.DataFrame({"a": rng.normal(0.0005, 0.01, len(days))}, days)
    table, _ = normal_ranges(rets, horizons={"1 month": 21}, n_paths=200)
    assert {"return: 5% %", "max DD: 95% %"} <= set(table.columns)


def test_daily_rebalance_is_weighted_return(days, rng):
    r = pd.DataFrame(rng.normal(0, 0.01, (len(days), 2)), days, columns=["x", "y"])
    out, _, _ = rebalance(r, {"x": 0.6, "y": 0.4}, rule="daily")
    assert np.allclose(out.iloc[1:], (0.6 * r["x"] + 0.4 * r["y"]).iloc[1:])


def test_never_rebalance_is_buy_and_hold(days, rng):
    r = pd.DataFrame(rng.normal(0, 0.01, (len(days), 2)), days, columns=["x", "y"])
    out, _, _ = rebalance(r, {"x": 0.5, "y": 0.5}, rule="never")
    hold = 0.5 * (1 + r["x"]).cumprod() + 0.5 * (1 + r["y"]).cumprod()
    assert np.isclose((1 + out).prod(), hold.iloc[-1])
