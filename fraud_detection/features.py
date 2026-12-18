"""Feature engineering as a scikit-learn transformer, so it ships inside the saved model.

Raw input columns: Time, V1..V28, Amount (the Kaggle schema).

- Time is seconds since the first transaction in the 2-day capture window. Its raw value
  does not generalise to new data, so it is replaced by a cyclical hour-of-day encoding.
- Amount is heavy-tailed (max ~25k, median ~22), so log1p(Amount) is used.
- V1..V28 are PCA components and pass through unchanged.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from .data import FEATURE_COLUMNS, PCA_COLUMNS

SECONDS_PER_DAY = 86_400


class FeatureBuilder(BaseEstimator, TransformerMixin):
    def __init__(self, add_hour: bool = True, log_amount: bool = True):
        self.add_hour = add_hour
        self.log_amount = log_amount

    def fit(self, X, y=None):
        self.feature_names_out_ = self._names()
        self.n_features_in_ = len(FEATURE_COLUMNS)
        return self

    def _names(self) -> list[str]:
        names = list(PCA_COLUMNS)
        names.append("log_amount" if self.log_amount else "Amount")
        if self.add_hour:
            names += ["hour_sin", "hour_cos"]
        return names

    def transform(self, X):
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(np.asarray(X), columns=FEATURE_COLUMNS)
        out = X[PCA_COLUMNS].to_numpy(dtype=np.float64, copy=True)
        amount = X["Amount"].to_numpy(dtype=np.float64)
        amount = np.log1p(np.clip(amount, 0, None)) if self.log_amount else amount
        cols = [out, amount[:, None]]
        if self.add_hour:
            hour = (X["Time"].to_numpy(dtype=np.float64) % SECONDS_PER_DAY) / 3600.0
            angle = 2 * np.pi * hour / 24.0
            cols += [np.sin(angle)[:, None], np.cos(angle)[:, None]]
        return np.hstack(cols)

    def get_feature_names_out(self, input_features=None):
        return np.array(self._names(), dtype=object)
