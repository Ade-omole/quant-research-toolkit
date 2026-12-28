"""Walk-forward with the plateau rule: pick the setting whose neighbourhood has the best median training Sharpe."""
from itertools import product

import numpy as np
import pandas as pd


def make_grid(values):
    """All combinations of parameter values, e.g. {"n": [10, 14], "k": [1, 2]} -> 4 rows."""
    return pd.DataFrame(product(*values.values()), columns=list(values))


def make_windows(dates, train_months, test_months, expanding=True):
    """Train/test windows: train on the past, test on the next block; test windows never overlap."""
    windows, first = [], dates[0]
    test_start = first + pd.DateOffset(months=train_months)
    while test_start <= dates[-1]:
        test_end = test_start + pd.DateOffset(months=test_months)
        train_start = first if expanding else test_start - pd.DateOffset(months=train_months)
        train = dates[(dates >= train_start) & (dates < test_start)]
        test = dates[(dates >= test_start) & (dates < test_end)]
        assert train[-1] < test[0]
        windows.append((train, test))
        test_start = test_end
    return windows


def sharpe(r, days=252):
    return r.mean() / r.std() * np.sqrt(days)


def select_plateau(train_returns, grid, prefer, same=()):
    """Best median Sharpe over each combination and its one-step neighbours; ties go to the
    combination closest (in grid steps) to `prefer`, then grid order. Neighbours must match
    exactly in the columns listed in `same` (e.g. a direction switch)."""
    steps = grid.apply(lambda col: col.map({v: i for i, v in enumerate(sorted(col.unique()))}))
    home = np.array([sorted(grid[p].unique()).index(prefer[p]) for p in grid.columns])
    score = sharpe(train_returns)
    near = lambda j: (np.abs(steps - steps.loc[j]).sum(axis=1) <= 1) & (grid[list(same)] == grid.loc[j, list(same)]).all(axis=1)
    median = pd.Series({j: score[near(j)].median() for j in grid.index})
    order = pd.DataFrame({"median": median.round(12), "dist": np.abs(steps - home).sum(axis=1)})
    chosen = order.dropna().sort_values(["median", "dist"], ascending=[False, True], kind="stable").index[0]
    return chosen, score, median


def walk_forward(returns, grid, prefer, train_months=36, test_months=12, expanding=True, same=()):
    """returns: daily returns, one column per row of `grid`. Select on each training window only,
    freeze, trade the next window. Returns the joined out-of-sample returns and a per-fold table."""
    returns = returns.set_axis(pd.to_datetime(returns.index))
    rows, parts = [], []
    for fold, (train, test) in enumerate(make_windows(returns.index, train_months, test_months, expanding), 1):
        chosen, score, median = select_plateau(returns.loc[train], grid, prefer, same)
        parts.append(returns.loc[test, chosen])
        rows.append({"fold": fold, "train": f"{train[0]:%Y-%m-%d} – {train[-1]:%Y-%m-%d}",
                     "test": f"{test[0]:%Y-%m-%d} – {test[-1]:%Y-%m-%d}", **grid.loc[chosen].to_dict(),
                     "train Sharpe": score[chosen], "neighbour median": median[chosen],
                     "best train Sharpe": score.max(), "test Sharpe": sharpe(returns.loc[test, chosen])})
    return pd.concat(parts), pd.DataFrame(rows).set_index("fold").round(2)
