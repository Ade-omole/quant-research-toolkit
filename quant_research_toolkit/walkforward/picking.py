"""Walk-forward with several rules for picking parameters (plateau, smoothed score, stay unless clearly better, ensemble,
consistency, shrinkage), to compare how stable each rule is out of sample."""
from itertools import product

import numpy as np
import pandas as pd

from quant_research_toolkit.walkforward.plateau import make_windows, select_plateau, sharpe
from quant_research_toolkit.walkforward.robust_fit import shrink


def smooth_score(score, grid, radius=2):
    """Median score within `radius` grid steps; edges mirrored so every setting has the same number of neighbours."""
    steps = grid.apply(lambda col: col.map({v: i for i, v in enumerate(sorted(col.unique()))})).to_numpy()
    size, where = steps.max(axis=0), {tuple(s): j for j, s in zip(grid.index, steps)}
    vary = [d for d in range(len(size)) if size[d] > 0]                       # parameters with more than one value
    offsets = [o for o in product(range(-radius, radius + 1), repeat=len(vary)) if sum(map(abs, o)) <= radius]
    mirror = lambda i, m: (i % (2 * m)) if (i % (2 * m)) <= m else 2 * m - i % (2 * m)
    def around(s):
        for o in offsets:
            p = list(s)
            for d, step in zip(vary, o):
                p[d] = mirror(s[d] + step, size[d])
            yield score[where[tuple(p)]]
    return pd.Series({j: np.median(list(around(s))) for j, s in zip(grid.index, steps)})


def yearly_median_sharpe(R):
    """Median over calendar years of each setting's Sharpe (rewards steady settings)."""
    return R.groupby(R.index.year).apply(sharpe).median()


def shrink_weights(tr):
    """Weights ∝ positive shrunk training Sharpe (equal if none positive). Returns weights and λ."""
    s, lam = shrink(sharpe(tr), tr, len(tr) / 252)
    w = s.clip(lower=0)
    return (w / w.sum() if w.sum() > 0 else pd.Series(1 / len(w), w.index)), lam


def walk_forward_rule(R, grid, rule, start=None, radius=2, top=5, z=2, train_months=36, test_months=12):
    """Walk-forward with one picking rule: "plateau" (one step), "smooth", "stay" (switch only if the smooth pick beats
    the current setting by z standard errors), "ensemble" (mix of the `top` smooth picks), "consistency",
    "shrink" (all settings, shrink_weights), "plateau shrink" (plateau pick and its 3 best one-step neighbours, shrink_weights).
    start: grid index "stay" begins from (None: first fold's smooth pick). Returns test returns and a per-fold table."""
    R = R.set_axis(pd.to_datetime(R.index))
    steps = grid.apply(lambda col: col.map({v: i for i, v in enumerate(sorted(col.unique()))}))
    current, parts, rows = start, [], []
    for train, test in make_windows(R.index, train_months, test_months):
        tr = R.loc[train]
        score = sharpe(tr)
        if rule in ("plateau", "plateau shrink"):
            picks = [select_plateau(tr, grid, grid.iloc[len(grid) // 2].to_dict())[0]]
            if rule == "plateau shrink":
                picks += list(score[(steps - steps.loc[picks[0]]).abs().sum(axis=1) == 1].nlargest(3).index)
        elif rule == "shrink":
            picks = list(grid.index)
        elif rule == "consistency":
            picks = [smooth_score(yearly_median_sharpe(tr), grid, radius).idxmax()]
        else:
            smooth = smooth_score(score, grid, radius)
            picks = list(smooth.nlargest(top).index) if rule == "ensemble" else [smooth.idxmax()]
            if rule == "stay":
                if current is not None and picks[0] != current:
                    se = np.sqrt(2 * (1 - tr[picks[0]].corr(tr[current])) / (len(tr) / 252))
                    if (score[picks[0]] - score[current]) / se <= z:
                        picks = [current]
                current = picks[0]
        w, lam = shrink_weights(tr[picks]) if rule.endswith("shrink") else (pd.Series(1 / len(picks), picks), None)
        r = R.loc[test, picks] @ w
        parts.append(r)
        rows.append({"test": f"{test[0]:%Y-%m} – {test[-1]:%Y-%m}", "picks": picks, "weights": w.round(3).tolist(), "λ": lam,
                     "test Sharpe": round(sharpe(r), 2)})
    return pd.concat(parts), pd.DataFrame(rows)

