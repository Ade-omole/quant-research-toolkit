"""Performance and risk metrics of daily returns. Formulas: docs/definitions.md, section 1."""
import numpy as np
import pandas as pd


def stats(r, capital=100_000, days=252):
    """Performance and risk metrics of daily returns r (0.01 = 1%); PnL in $ for a starting capital."""
    eq = (1 + r).cumprod()
    dd = 1 - eq / eq.cummax()
    years = len(r) / days
    cagr = eq.iloc[-1] ** (1 / years) - 1
    var95 = -r.quantile(0.05)
    downside = np.sqrt((r.clip(upper=0) ** 2).mean())
    traded = r[r != 0]
    return pd.Series({
        "total PnL $": capital * (eq.iloc[-1] - 1),
        "total %": 100 * (eq.iloc[-1] - 1),
        "CAGR %": 100 * cagr,
        "ann. vol %": 100 * r.std() * np.sqrt(days),
        "Sharpe": r.mean() / r.std() * np.sqrt(days),
        "Sortino": r.mean() / downside * np.sqrt(days),
        "Calmar": cagr / dd.max(),
        "MDD %": 100 * dd.max(),
        "hit ratio %": 100 * (traded > 0).mean(),
        "skew": r.skew(),
        "VaR 95% (1d) %": 100 * var95,
        "ES 95% (1d) %": -100 * r[r <= -var95].mean(),
        "worst day %": 100 * r.min(),
        "best day %": 100 * r.max(),
    }).round(2)
