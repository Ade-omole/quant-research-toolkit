import numpy as np
import pandas as pd

from quant_research_toolkit.walkforward.ensemble import net_mix
from quant_research_toolkit.walkforward.plateau import make_grid, make_windows, walk_forward
from quant_research_toolkit.walkforward.robust_fit import cost_aware, shrink


def test_windows_do_not_overlap(days):
    for train, test in make_windows(days, 36, 12):
        assert train[-1] < test[0]


def test_walk_forward_runs(days, rng):
    grid = make_grid({"n": [10, 20, 30], "k": [1, 2]})
    R = pd.DataFrame(rng.normal(0.0003, 0.01, (len(days), len(grid))), days, columns=grid.index)
    r, folds = walk_forward(R, grid, prefer={"n": 20, "k": 1})
    assert len(folds) >= 6 and r.index.is_monotonic_increasing


def test_shrink_lambda_in_range(days, rng):
    R = pd.DataFrame(rng.normal(0, 0.01, (len(days), 5)), days)
    score = R.mean() / R.std() * np.sqrt(252)
    shrunk, lam = shrink(score, R, len(R) / 252)
    assert 0 <= lam <= 1 and abs(shrunk.mean() - score.mean()) < 1e-12


def test_cost_aware_stays_flat_without_edge(days, rng):
    G = pd.DataFrame(rng.normal(-0.0005, 0.01, (len(days), 4)), days)   # every setting loses before costs
    K = pd.DataFrame(0.0001, days, G.columns)
    r, folds = cost_aware(G, K)
    assert (folds["settings used"] == 0).all() and (r == 0).all()


def test_net_mix_cancels_opposite_trades():
    t = pd.date_range("2026-01-02 10:00", periods=3, freq="30min")
    prices = pd.DataFrame({"x": [100.0, 101.0, 102.0]}, t)
    long, short = pd.DataFrame({"x": [1.0, 1.0, 0.0]}, t), pd.DataFrame({"x": [-1.0, -1.0, 0.0]}, t)
    out = net_mix([long, short], prices)
    assert out["turnover"].sum() == 0 and out["pnl"].sum() == 0 and out["turnover_avg"].sum() == 2
