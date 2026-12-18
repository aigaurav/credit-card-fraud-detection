"""Shared fixtures. Tests use a small synthetic dataset with the Kaggle schema, so they
run in seconds and need neither the real CSV nor a trained model on disk."""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import pytest

from fraud_detection.config import load_config
from fraud_detection.data import FEATURE_COLUMNS, TARGET


def make_synthetic(n: int = 6000, fraud_rate: float = 0.03, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < fraud_rate).astype(int)
    X = rng.normal(size=(n, 28))
    # frauds are shifted on a few components, like V14/V17/V12 in the real data
    X[y == 1, 13] -= 3.0
    X[y == 1, 16] -= 2.5
    X[y == 1, 11] -= 2.0
    df = pd.DataFrame(X, columns=[f"V{i}" for i in range(1, 29)])
    df.insert(0, "Time", np.sort(rng.uniform(0, 172_800, n)))
    df["Amount"] = np.round(rng.lognormal(3, 1.3, n), 2)
    df[TARGET] = y
    return df[[*FEATURE_COLUMNS, TARGET]]


@pytest.fixture(scope="session")
def synthetic_df() -> pd.DataFrame:
    return make_synthetic()


@pytest.fixture()
def cfg() -> dict:
    c = copy.deepcopy(load_config())
    c["models"]["random_forest"]["n_estimators"] = 30
    c["models"]["hist_gb"]["max_iter"] = 50
    c["models"]["svm"]["max_legit_samples"] = 1500
    c["cv"]["folds"] = 3
    return c


@pytest.fixture(scope="session")
def trained_dir(tmp_path_factory, synthetic_df):
    """Run the whole training pipeline once on synthetic data into a temp project dir."""
    from fraud_detection.train import train_all

    c = copy.deepcopy(load_config())
    c["models"]["random_forest"]["n_estimators"] = 30
    c["models"]["hist_gb"]["max_iter"] = 50
    c["models"]["svm"]["max_legit_samples"] = 1500
    c["cv"]["folds"] = 3
    out = tmp_path_factory.mktemp("run")
    result = train_all(c, df=synthetic_df, out_dir=out)
    return out, result
