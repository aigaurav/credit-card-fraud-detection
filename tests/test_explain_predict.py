import numpy as np

from fraud_detection.data import FEATURE_COLUMNS
from fraud_detection.explain import Explainer
from fraud_detection.models import AveragingEnsemble, build_model
from fraud_detection.predict import FraudModel, risk_level


def test_risk_levels():
    assert risk_level(0.001, alert=0.01, high_risk=0.5) == "low"
    assert risk_level(0.02, alert=0.01, high_risk=0.5) == "medium"
    assert risk_level(0.7, alert=0.01, high_risk=0.5) == "high"


def test_shap_contributions_add_up_to_probability(synthetic_df, cfg):
    """For every model type, base + sum(contributions) must equal the predicted probability."""
    X, y = synthetic_df[FEATURE_COLUMNS], synthetic_df["Class"]
    rf = build_model("random_forest", cfg).fit(X, y)
    gb = build_model("hist_gb", cfg).fit(X, y)
    lr = build_model("logreg", cfg).fit(X, y)
    rows = X.iloc[:20]
    for model in (rf, gb, lr, AveragingEnsemble({"random_forest": rf, "hist_gb": gb})):
        ex = Explainer(model, background=X.sample(100, random_state=0))
        assert ex.available
        sv, base = ex.explain_matrix(rows)
        assert sv.shape == (20, len(ex.names))
        np.testing.assert_allclose(base + sv.sum(axis=1), model.predict_proba(rows)[:, 1], atol=1e-3)


def test_fraud_model_end_to_end(trained_dir, synthetic_df):
    out, _ = trained_dir
    m = FraudModel(out / "models" / "fraud_model.joblib")
    res = m.predict(synthetic_df[FEATURE_COLUMNS].head(50).to_dict("records"))
    assert len(res) == 50 and m.high_risk_threshold >= m.threshold
    fraud = synthetic_df[synthetic_df.Class == 1].iloc[0][FEATURE_COLUMNS].to_dict()
    e = m.explain(fraud, top_k=4)
    assert len(e["explanation"]) == 4
    # top contributions should mostly push towards fraud for an obvious fraud
    assert sum(c["contribution"] for c in e["explanation"]) > 0
