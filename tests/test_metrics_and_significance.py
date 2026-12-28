import numpy as np
import pandas as pd

from quant_research_toolkit.metrics import stats
from quant_research_toolkit.significance import luck_tests


def test_stats_constant_return(days):
    r = pd.Series(0.001, days)
    s = stats(r)
    assert np.isclose(s["CAGR %"], 100 * (1.001 ** 252 - 1), atol=0.01)
    assert s["MDD %"] == 0


def test_strong_strategy_is_significant(days, rng):
    r = pd.Series(rng.normal(0.001, 0.01, len(days)), days)      # annual Sharpe about 1.6
    table, checks = luck_tests({"strong": r}, n_trials=2)
    assert table.loc["strong", "verdict"] == "significant"


def test_no_edge_is_not_significant(days, rng):
    r = pd.Series(rng.normal(0.0, 0.01, len(days)), days)
    table, _ = luck_tests({"none": r}, n_trials=10)
    assert table.loc["none", "verdict"] == "not significant"
