import numpy as np
import pandas as pd

from quant_research_toolkit.factor_models import factor_regressions


def test_recovers_market_beta(days, rng):
    f = pd.DataFrame(rng.normal(0, 0.01, (len(days), 4)), days, columns=["Mkt-RF", "SMB", "HML", "Mom"]).assign(RF=0.0001)
    r = 0.0001 + f["RF"] + 0.5 * f["Mkt-RF"] + rng.normal(0, 0.002, len(days))
    coefs, fit, vif, diag = factor_regressions(r, f)
    beta = float(coefs.loc["Mkt-RF", "CAPM"].split("*")[0].split(" ")[0])
    assert abs(beta - 0.5) < 0.02 and fit.loc["R2", "CAPM"] > 0.8
