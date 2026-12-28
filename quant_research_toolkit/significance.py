"""Is a Sharpe ratio luck? Significance tests for daily strategy returns.

z-test (p_1, p_N), the 5% bar for the best of N trials, Harvey, Liu and Zhu's (2016) t > 3 (stricter bar for
new strategies), the Probabilistic Sharpe Ratio and the Deflated Sharpe Ratio (Bailey and Lopez de Prado, 2014).
Formulas: docs/definitions.md, section 2.

Inputs you choose:
- N (number of trials): give the trials' annual Sharpe ratios (trial_sharpes, N = their count), or just the count (n_trials).
  With only n_trials, the spread of the trials' Sharpe ratios is set to what pure luck gives (variance 1/T per day).
- T (out-of-sample length): taken from the data. Pass start / end to test only that window (e.g. a holdout).

    from quant_research_toolkit.significance import luck_tests
    table, checks = luck_tests({"strategy": daily_returns}, trial_sharpes=[1.1, 0.9, 1.3, 0.7])
    table, checks = luck_tests({"strategy": daily_returns}, n_trials=2, start="2024-01-01", drop_warmup=False)
"""
import numpy as np
import pandas as pd
from scipy.stats import norm, skew, kurtosis

EULER = 0.5772156649
STRICT = "t > 3 (HLZ, new strategies)"


def one_line(r, n, var_trials, days=252):
    """All tests for one series of daily returns r, with n trials and var_trials = variance of the trials' daily Sharpe ratios."""
    T_days = len(r)
    T = T_days / days                                  # years
    sr_d = r.mean() / r.std()                          # daily Sharpe
    sr = sr_d * np.sqrt(days)                          # annual Sharpe
    z = sr * np.sqrt(T)                                # t-statistic: z = SR * sqrt(T)
    p1 = norm.sf(z)                                    # one test: 1 - Phi(z)
    pN = 1 - norm.cdf(z) ** n                          # best of n tries
    t5 = norm.ppf(0.95 ** (1 / n))                     # t needed for p_N = 0.05
    g3, g4 = skew(r), kurtosis(r, fisher=False)

    def psr(sr_star_d):                                # Probabilistic Sharpe Ratio (daily units)
        return norm.cdf((sr_d - sr_star_d) * np.sqrt(T_days - 1) / np.sqrt(1 - g3 * sr_d + (g4 - 1) / 4 * sr_d ** 2))

    if var_trials is None:                             # only N known: spread of luck, Var(SR_daily) = 1 / T_days
        var_trials = 1 / T_days
    luck_d = np.sqrt(var_trials) * ((1 - EULER) * norm.ppf(1 - 1 / n) + EULER * norm.ppf(1 - 1 / (n * np.e))) if n > 1 else 0.0
    dsr = psr(luck_d)

    checks = {"p_N <= 0.05": pN <= 0.05, "z >= t_5%": z >= t5, STRICT: z > 3, "PSR(0) >= 0.95": psr(0) >= 0.95, "DSR >= 0.95": dsr >= 0.95}
    if all(checks.values()):
        status = "confirmed"
    elif not any(checks.values()):
        status = "unconfirmed: luck not ruled out"
    elif all(ok for k, ok in checks.items() if k != STRICT):
        status = "significant at 5%, not at the strict t > 3"
    else:
        status = "mixed"
    row = {"T years": round(T, 1), "T days": T_days, "N": n, "SR": round(sr, 2), "z = SR*sqrt(T)": round(z, 2),
           "p_1": round(p1, 4), "p_N": round(pN, 4), "t_5%": round(t5, 2), "SR needed 5%": round(t5 / np.sqrt(T), 2),
           "SR needed t>3": round(3 / np.sqrt(T), 2), "skew": round(g3, 2), "kurtosis": round(g4, 1),
           "PSR(0)": round(psr(0), 4), "SR*_luck": round(luck_d * np.sqrt(days), 2), "DSR": round(dsr, 4),
           "verdict": "significant" if dsr >= 0.95 and pN <= 0.05 else "not significant"}
    return row, {**{k: "pass" if ok else "fail" for k, ok in checks.items()}, "status": status}


def luck_tests(lines, trial_sharpes=None, n_trials=None, start=None, end=None, days=252, drop_warmup=True):
    """lines: {name: daily returns}. Returns (table of all tests, pass/fail table); Sharpe ratios annual.
    trial_sharpes: annual Sharpe of every trial on the verdict data (sets N and the spread of the trials).
    n_trials: number of trials, overrides the count of trial_sharpes (spread from trial_sharpes if >= 2 given, else luck).
    start, end: test only this window (the out-of-sample period); T = its number of days.
    drop_warmup: drop the zero days before the first trade (set False for a window such as a holdout)."""
    if trial_sharpes is None and n_trials is None:
        raise ValueError("give trial_sharpes or n_trials: N decides how strict the test is")
    n = n_trials if n_trials is not None else len(trial_sharpes)
    var_trials = np.var(np.array(trial_sharpes) / np.sqrt(days), ddof=1) if trial_sharpes is not None and len(trial_sharpes) > 1 else None
    rows, checks = {}, {}
    for name, r in lines.items():
        r = r.dropna()
        r = r.set_axis(pd.to_datetime(r.index)).loc[start:end]
        if drop_warmup:
            r = r.loc[r.ne(0).idxmax():]
        rows[name], checks[name] = one_line(r, n, var_trials, days)
    return pd.DataFrame(rows).T, pd.DataFrame(checks).T
