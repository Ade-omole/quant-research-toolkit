"""Factor models: is a strategy's return explained by known factors?

Runs CAPM, Fama-French three-factor and Carhart four-factor regressions of a strategy's daily excess return,
with Newey-West (HAC) t-statistics, R2 / adjusted R2 / F-test, multicollinearity (VIF) and residual diagnostics
(heteroskedasticity, autocorrelation, normality). Formulas: docs/definitions.md, section 3.

Data: Kenneth French data library (free, https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html),
daily files, saved in data/factors/:
    F-F_Research_Data_Factors_daily_CSV.zip   (Mkt-RF, SMB, HML, RF)
    F-F_Momentum_Factor_daily_CSV.zip         (Mom)

    from quant_research_toolkit.factor_models import load_factors, factor_regressions
    factors = load_factors()
    coefs, fit, vif, diag = factor_regressions(daily_returns, factors)
"""
import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.diagnostic import het_breuschpagan, acorr_ljungbox
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.stattools import durbin_watson, jarque_bera

MODELS = {"CAPM": ["Mkt-RF"], "Three-factor": ["Mkt-RF", "SMB", "HML"], "Four-factor": ["Mkt-RF", "SMB", "HML", "Mom"]}


def read_french(path):
    """One Kenneth French daily file (.zip or .csv): returns in decimals (the files are in %), indexed by date."""
    path = Path(path)
    text = zipfile.ZipFile(path).read(zipfile.ZipFile(path).namelist()[0]).decode("latin-1") if path.suffix == ".zip" else path.read_text("latin-1")
    lines = text.splitlines()
    head = next(i for i, l in enumerate(lines) if l.startswith(",") and any(c.isalpha() for c in l))
    rows = [lines[head]] + [l for l in lines[head + 1:] if l[:8].strip().isdigit() and len(l.split(",")[0].strip()) == 8]
    df = pd.read_csv(io.StringIO("\n".join(rows)), index_col=0)
    df.columns = df.columns.str.strip()
    df.index = pd.to_datetime(df.index.astype(str), format="%Y%m%d")
    return df / 100


def load_factors(folder="data/factors"):
    """Daily Mkt-RF, SMB, HML, RF and Mom in one table."""
    folder = Path(folder)
    ff = read_french(next(folder.glob("F-F_Research_Data_Factors_daily*")))
    mom = read_french(next(folder.glob("F-F_Momentum_Factor_daily*")))
    return ff.join(mom, how="inner")


def factor_regressions(r, factors, models=MODELS, lags=5, days=252):
    """r: daily strategy returns. Regresses r - RF on each model's factors (OLS, Newey-West HAC with `lags`).
    Returns four tables: coefficients (annual alpha %, loadings; * = |HAC t| > 1.96, t in brackets),
    fit (R2, adjusted R2, F-test, n), VIF per factor, residual diagnostics."""
    r = r.set_axis(pd.to_datetime(r.index))
    data = factors.join(r.rename("r"), how="inner").dropna()
    y = data["r"] - data["RF"]
    coefs, fit, vif, diag = {}, {}, {}, {}
    for name, cols in models.items():
        X = sm.add_constant(data[cols])
        ols = sm.OLS(y, X).fit()
        hac = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
        star = lambda c: "*" if abs(hac.tvalues[c]) > 1.96 else ""
        row = {"annual alpha %": f"{100 * days * hac.params['const']:.2f}{star('const')} ({hac.tvalues['const']:.2f})"}
        row |= {c: f"{hac.params[c]:.2f}{star(c)} ({hac.tvalues[c]:.2f})" for c in cols}
        coefs[name] = row
        fit[name] = {"R2": round(ols.rsquared, 3), "adjusted R2": round(ols.rsquared_adj, 3),
                     "F": round(ols.fvalue, 2), "F p-value": round(ols.f_pvalue, 4), "n days": int(ols.nobs)}
        vif[name] = {c: round(variance_inflation_factor(X.values, i), 2) for i, c in enumerate(X.columns) if c != "const"}
        e = ols.resid
        bp = het_breuschpagan(e, X)[1]
        lb = acorr_ljungbox(e, lags=[lags], return_df=True)["lb_pvalue"].iloc[0]
        dw = durbin_watson(e)
        jb = jarque_bera(e)[1]
        diag[name] = {"Breusch-Pagan p": round(bp, 4), "heteroskedasticity": "yes" if bp < 0.05 else "no",
                      f"Ljung-Box p (lag {lags})": round(lb, 4), "Durbin-Watson": round(dw, 2),
                      "autocorrelation": "yes" if lb < 0.05 else "no",
                      "Jarque-Bera p": round(jb, 4), "normal residuals": "yes" if jb >= 0.05 else "no"}
    order = ["annual alpha %"] + list(dict.fromkeys(c for cols in models.values() for c in cols))
    return (pd.DataFrame(coefs).reindex(order).fillna("—"), pd.DataFrame(fit), pd.DataFrame(vif).fillna("—"), pd.DataFrame(diag))
