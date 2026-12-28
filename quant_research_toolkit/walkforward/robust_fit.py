"""Robust fitting: walk-forward weights from shrunk gross Sharpes minus known costs. See docs/robust_fit.md."""
import numpy as np
import pandas as pd

from quant_research_toolkit.walkforward.plateau import make_windows, sharpe


def shrink(score, R, years):
    """Pull Sharpes toward their mean by λ (docs/robust_fit.md, Eq. 1–2). R: candidate returns. Returns shrunk Sharpes, λ."""
    C = R.corr().to_numpy()
    rho = (C.sum() - len(C)) / (len(C) * (len(C) - 1))
    lam = min(1, (1 - rho) / years / score.var())
    return score.mean() + (1 - lam) * (score - score.mean()), lam


def robust_walk_forward(G, K, pairs=False, cost_aware=True, limit=1 / 3, train_months=36, test_months=12):
    """Walk-forward weights on gross returns G and cost returns K (columns = settings); docs/robust_fit.md, Eq. 1–10.
    Returns test returns and a per-fold table."""
    G, K = G.set_axis(pd.to_datetime(G.index)), K.set_axis(pd.to_datetime(K.index))
    sides = [1, -1] if pairs else [1]
    parts, rows = [], []
    for train, test in make_windows(G.index, train_months, test_months):
        g, k = G.loc[train], K.loc[train]
        X = pd.concat({s: s * g if cost_aware else s * g - k for s in sides}, axis=1)      # candidate returns
        score, lam = shrink(sharpe(X), X, len(X) / 252)
        if cost_aware:
            cost_sr = pd.concat({s: k.mean() / g.std() * np.sqrt(252) for s in sides})
            score = (score - cost_sr).where(cost_sr <= limit * score, 0)
        w = score.clip(lower=0)
        w = w / w.sum() if w.sum() > 0 else w * 0
        d = sum(s * w[s] for s in sides)                                                  # net weight per setting
        parts.append(G.loc[test] @ d - K.loc[test] @ d.abs())
        rows.append({"test": f"{test[0]:%Y-%m} – {test[-1]:%Y-%m}", "λ": lam, "weight on rules": d.clip(lower=0).sum(),
                     "weight on mirrors": abs(d.clip(upper=0).sum()), "settings used": int((d != 0).sum()),
                     "test Sharpe": round(sharpe(parts[-1]), 2)})
    return pd.concat(parts), pd.DataFrame(rows)


def cost_aware(G, K, limit=1 / 3, train_months=36, test_months=12):
    """Cost-aware weights, direction taken as given."""
    return robust_walk_forward(G, K, False, True, limit, train_months, test_months)


def pairs_cost_aware(G, K, limit=1 / 3, train_months=36, test_months=12):
    """Cost-aware weights on each setting and its mirror: the data picks the direction, or no trade."""
    return robust_walk_forward(G, K, True, True, limit, train_months, test_months)
