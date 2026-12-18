import numpy as np
import pandas as pd
import pytest

from fraud_detection.data import FEATURE_COLUMNS, split, validate
from fraud_detection.features import FeatureBuilder


def test_split_is_stratified_and_disjoint(synthetic_df, cfg):
    s = split(synthetic_df, cfg)
    n = len(synthetic_df)
    assert len(s.y_dev) + len(s.y_test) == n
    assert abs(len(s.y_test) / n - cfg["data"]["test_size"]) < 0.01
    assert not set(s.X_dev.index) & set(s.X_test.index)
    rate = synthetic_df["Class"].mean()
    for y in (s.y_dev, s.y_test):
        assert abs(y.mean() - rate) < 0.005


def test_validate_rejects_bad_data(synthetic_df):
    validate(synthetic_df)
    with pytest.raises(ValueError, match="Missing columns"):
        validate(synthetic_df.drop(columns="V3"))
    bad = synthetic_df.copy()
    bad.loc[0, "Amount"] = -1
    with pytest.raises(ValueError, match="Negative"):
        validate(bad)
    bad = synthetic_df.copy()
    bad.loc[0, "V1"] = np.nan
    with pytest.raises(ValueError, match="missing values"):
        validate(bad)


def test_feature_builder_shapes_and_values(synthetic_df):
    fb = FeatureBuilder().fit(synthetic_df[FEATURE_COLUMNS])
    Z = fb.transform(synthetic_df[FEATURE_COLUMNS])
    names = list(fb.get_feature_names_out())
    assert Z.shape == (len(synthetic_df), 31)
    assert names[-3:] == ["log_amount", "hour_sin", "hour_cos"]
    assert "Time" not in names
    np.testing.assert_allclose(Z[:, names.index("log_amount")], np.log1p(synthetic_df["Amount"]))
    # hour encoding lies on the unit circle and is periodic over 24 h
    assert np.allclose(Z[:, -2] ** 2 + Z[:, -1] ** 2, 1)
    a = pd.DataFrame([dict.fromkeys(FEATURE_COLUMNS, 0.0)])
    b = a.copy()
    b["Time"] = 86_400.0
    np.testing.assert_allclose(fb.transform(a), fb.transform(b), atol=1e-9)


def test_feature_builder_accepts_numpy(synthetic_df):
    fb = FeatureBuilder().fit(None)
    Z1 = fb.transform(synthetic_df[FEATURE_COLUMNS])
    Z2 = fb.transform(synthetic_df[FEATURE_COLUMNS].to_numpy())
    np.testing.assert_allclose(Z1, Z2)
