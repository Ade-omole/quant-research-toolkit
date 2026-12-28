import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def days():
    return pd.bdate_range("2015-01-01", periods=2520)


@pytest.fixture
def rng():
    return np.random.default_rng(0)
