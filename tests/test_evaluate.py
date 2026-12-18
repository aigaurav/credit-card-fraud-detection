import numpy as np

from fraud_detection.evaluate import (
    business_cost,
    metrics_at,
    threshold_for_cost,
    threshold_for_recall,
)
from fraud_detection.monitoring import drift_report, psi


def test_threshold_for_recall_meets_target():
    rng = np.random.default_rng(1)
    y = np.r_[np.ones(100), np.zeros(5000)].astype(int)
    s = np.r_[rng.beta(5, 2, 100), rng.beta(2, 8, 5000)]
    for target in (0.5, 0.8, 0.94, 1.0):
        t = threshold_for_recall(y, s, target)
        assert metrics_at(y, s, t)["recall"] >= target
        # any higher threshold would break the target -> this is the best-precision choice
        above = s[s > t]
        if len(above):
            assert metrics_at(y, s, above.min())["recall"] < target


def test_metrics_at_confusion_counts():
    y = np.array([1, 1, 0, 0, 0])
    s = np.array([0.9, 0.2, 0.8, 0.1, 0.05])
    m = metrics_at(y, s, 0.5)
    assert (m["tp"], m["fn"], m["fp"], m["tn"]) == (1, 1, 1, 2)
    assert m["recall"] == 0.5 and m["precision"] == 0.5


def test_business_cost():
    y = np.array([1, 1, 0, 0])
    s = np.array([0.9, 0.1, 0.8, 0.1])
    amt = np.array([100.0, 50.0, 10.0, 10.0])
    c = business_cost(y, s, amt, 0.5, review_cost=5)
    assert c["fraud_loss"] == 50 and c["review_cost"] == 10
    assert c["cost_without_model"] == 150 and c["savings"] == 90
    t = threshold_for_cost(y, s, amt, review_cost=5)
    assert business_cost(y, s, amt, t, 5)["total_cost"] <= c["total_cost"]


def test_psi_detects_shift():
    rng = np.random.default_rng(0)
    a = rng.normal(size=5000)
    assert psi(a, rng.normal(size=5000)) < 0.05
    assert psi(a, rng.normal(1.0, 1, 5000)) > 0.25
    import pandas as pd

    rep = drift_report(pd.DataFrame({"x": a, "y": a}),
                       pd.DataFrame({"x": a, "y": a + 2}))
    assert rep.iloc[0]["feature"] == "y" and rep.iloc[0]["status"] == "significant"
