import json
import pickle

import numpy as np
import pytest
from imblearn.over_sampling import SMOTE

from fraud_detection.data import split
from fraud_detection.models import build_model, enabled_models, transform_features


@pytest.mark.parametrize("name", ["logreg_baseline", "logreg", "random_forest", "svm", "hist_gb"])
def test_every_model_fits_predicts_and_pickles(name, synthetic_df, cfg):
    s = split(synthetic_df, cfg)
    pipe = build_model(name, cfg).fit(s.X_dev, s.y_dev)
    p = pipe.predict_proba(s.X_test)[:, 1]
    assert p.shape == (len(s.X_test),)
    assert np.all((p >= 0) & (p <= 1))
    from sklearn.metrics import roc_auc_score
    assert roc_auc_score(s.y_test, p) > 0.85  # synthetic frauds are well separated
    clone = pickle.loads(pickle.dumps(pipe))
    np.testing.assert_allclose(clone.predict_proba(s.X_test[:5]), pipe.predict_proba(s.X_test[:5]))


def test_smote_only_touches_training_data(synthetic_df, cfg):
    """SMOTE must change the class balance seen by the classifier during fit,
    but prediction must return exactly one score per input row."""
    s = split(synthetic_df, cfg)
    pipe = build_model("logreg", cfg)
    smote = pipe.named_steps["smote"]
    assert isinstance(smote, SMOTE)
    pipe.fit(s.X_dev, s.y_dev)
    Z = transform_features(pipe, s.X_test)
    assert Z.shape[0] == len(s.X_test)  # no synthetic rows at transform time
    Zr, yr = smote.fit_resample(transform_features(pipe, s.X_dev), s.y_dev)
    assert yr.mean() > s.y_dev.mean()


def test_enabled_models_respects_config(cfg):
    cfg["models"]["svm"]["enabled"] = False
    names = enabled_models(cfg)
    assert "svm" not in names and "logreg_baseline" in names


def test_full_training_run_writes_artifacts(trained_dir):
    out, result = trained_dir
    assert (out / "models" / "fraud_model.joblib").exists()
    card = json.loads((out / "models" / "model_card.json").read_text())
    assert card["model_name"] == result["best"]
    assert 0 < card["threshold"] < 1
    metrics = json.loads((out / "reports" / "metrics.json").read_text())
    assert set(metrics["models"]) == set(result["results"])
    assert "ensemble" in metrics["models"]
    for r in metrics["models"].values():
        assert r["oof"]["recall"] >= 0.94  # alert threshold was chosen for this out-of-fold
        assert r["thresholds"]["high_risk"] >= r["thresholds"]["alert"]
        assert r["cv"]["folds"] == 3
    for f in ("pr_curves.png", "roc_curves.png", "confusion_matrix.png", "threshold_tradeoff.png", "cost_curve.png"):
        assert (out / "reports" / "figures" / f).exists(), f
    assert (out / "reports" / "model_comparison.md").read_text().startswith("# Model comparison")
    assert (out / "data" / "sample" / "demo_transactions.csv").exists()
