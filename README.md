# quant-research-toolkit

[![tests](https://github.com/Ade-omole/quant-research-toolkit/actions/workflows/tests.yml/badge.svg)](https://github.com/Ade-omole/quant-research-toolkit/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.12-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
![last commit](https://img.shields.io/github/last-commit/Ade-omole/quant-research-toolkit)

Python tools for testing systematic trading strategies honestly: performance metrics, significance tests that account for multiple trials, factor models, bootstrap risk ranges, portfolio rebalancing and walk-forward parameter selection.

The tools work on daily return series (pandas), so they fit any strategy: intraday or daily, single asset or portfolio.

## What is inside

| Module | What it does |
|---|---|
| `metrics` | CAGR, volatility, Sharpe, Sortino, Calmar, maximum drawdown, hit ratio, VaR and expected shortfall |
| `significance` | Is a Sharpe ratio luck? t-test, best-of-N p-value, Harvey–Liu–Zhu t > 3, Probabilistic and Deflated Sharpe Ratio |
| `factor_models` | CAPM, Fama–French three-factor and Carhart four-factor regressions with Newey–West t-statistics, VIF and residual diagnostics |
| `bootstrap` | Stationary block bootstrap: normal ranges of return, drawdown and time under water; fan charts |
| `portfolio` | Fixed-weight portfolios with band, daily, monthly or no rebalancing, net of trading costs |
| `walkforward.plateau` | Walk-forward selection of the setting with the best neighbourhood (plateau), not the single best |
| `walkforward.picking` | Several picking rules side by side, to compare their stability out of sample |
| `walkforward.ensemble` | Many parameter settings traded as one netted account |
| `walkforward.robust_fit` | Weights across settings from shrunk Sharpe ratios minus known costs |

Every formula is written out in [`docs/definitions.md`](docs/definitions.md); the walk-forward methods in [`docs/robust_fit.md`](docs/robust_fit.md) and [`docs/ensemble.md`](docs/ensemble.md).

## Install

```bash
git clone https://github.com/Ade-omole/quant-research-toolkit.git
cd quant-research-toolkit
pip install -e .
```

## Examples

```python
import numpy as np
import pandas as pd
from quant_research_toolkit.metrics import stats
from quant_research_toolkit.significance import luck_tests

days = pd.bdate_range("2016-01-01", periods=2520)
r = pd.Series(np.random.default_rng(0).normal(0.0006, 0.01, len(days)), days)   # daily returns

stats(r)                                                   # CAGR, Sharpe, max drawdown, ...
table, checks = luck_tests({"strategy": r}, n_trials=20)
table[["SR", "z = SR*sqrt(T)", "p_N", "DSR", "verdict"]]   # still significant after 20 tries?
```

```python
from quant_research_toolkit.factor_models import load_factors, factor_regressions

factors = load_factors("data/factors")              # Kenneth French daily files (see the module docstring)
coefs, fit, vif, diag = factor_regressions(r, factors)
coefs                                               # annual alpha and loadings, Newey-West t in brackets
```

```python
from quant_research_toolkit.bootstrap import normal_ranges

ranges, _ = normal_ranges(pd.DataFrame({"strategy": r}))
ranges                                              # 5-95% return, drawdown and time under water over 3, 6, 12 months
```

## Principles

- **No look-ahead:** walk-forward tools select on past data only and trade the next block.
- **Costs are part of the test:** portfolios and robust fitting take trading costs explicitly.
- **Count every trial:** the deflated Sharpe ratio raises the bar with the number of versions tried.
- **Prefer robust choices:** neighbourhoods, ensembles and shrinkage over the single best backtest.

## Tests

```bash
pip install pytest
pytest
```

The tests use synthetic data, so they run without any market data.

## References

- Bailey, D. H. & López de Prado, M. (2012). The Sharpe ratio efficient frontier. *Journal of Risk*, 15(2), 3–44.
- Bailey, D. H. & López de Prado, M. (2014). The deflated Sharpe ratio. *Journal of Portfolio Management*, 40(5), 94–107.
- Harvey, C. R., Liu, Y. & Zhu, H. (2016). … and the cross-section of expected returns. *Review of Financial Studies*, 29(1), 5–68.
- Politis, D. N. & Romano, J. P. (1994). The stationary bootstrap. *Journal of the American Statistical Association*, 89(428), 1303–1313.
- Newey, W. K. & West, K. D. (1987). A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix. *Econometrica*, 55(3), 703–708.
- Fama, E. F. & French, K. R. (1993). Common risk factors in the returns on stocks and bonds. *Journal of Financial Economics*, 33(1), 3–56.
- Carhart, M. M. (1997). On persistence in mutual fund performance. *Journal of Finance*, 52(1), 57–82.
- Carver, R. (2015). *Systematic Trading*. Harriman House. The idea behind `robust_fit` comes from Carver on The Algorithmic Advantage podcast; for more details, see this book and his more recent books.

## Licence

MIT, see [LICENSE](LICENSE).
