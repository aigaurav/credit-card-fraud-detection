"""Per-transaction explanations with SHAP (why did the model flag this transaction?).

All contributions are reported in **probability space**: for a transaction, the base value
plus the sum of contributions equals the model's fraud probability. Positive values push
towards fraud.

- Random forest: TreeExplainer already works on probabilities.
- Gradient boosting / logistic regression: SHAP works on log-odds; contributions are
  rescaled row by row so they sum to (probability - base probability). This keeps their
  relative sizes and signs and makes them additive in probability.
- Ensemble: the average of its members' probability-space contributions, which is exact
  because the ensemble's probability is the average of the members' probabilities.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from .models import AveragingEnsemble, transform_features

log = logging.getLogger(__name__)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


class _Preprocessor:
    """Every fitted step except samplers (SMOTE) and the classifier."""

    def __init__(self, pipeline):
        self.pipeline = pipeline

    def transform(self, X):
        return transform_features(self.pipeline, X)


def feature_names(pipeline) -> list[str]:
    return list(pipeline.named_steps["features"].get_feature_names_out())


class _PipelineExplainer:
    def __init__(self, pipeline, background: pd.DataFrame | None):
        import shap

        self.pipeline = pipeline
        self.pre = _Preprocessor(pipeline)
        self.clf = pipeline[-1]
        self.explainer, self.space = None, None
        if isinstance(self.clf, RandomForestClassifier):
            self.explainer, self.space = shap.TreeExplainer(self.clf), "probability"
        elif isinstance(self.clf, HistGradientBoostingClassifier):
            self.explainer, self.space = shap.TreeExplainer(self.clf), "log_odds"
        elif isinstance(self.clf, LogisticRegression) and background is not None:
            self.explainer = shap.LinearExplainer(self.clf, self.pre.transform(background))
            self.space = "log_odds"

    @property
    def available(self):
        return self.explainer is not None

    def _raw(self, Z) -> tuple[np.ndarray, float]:
        if isinstance(self.clf, RandomForestClassifier):
            sv = self.explainer.shap_values(Z, check_additivity=False)
        else:
            sv = self.explainer.shap_values(Z)
        if isinstance(sv, list):          # older shap: one array per class
            sv = sv[-1]
        sv = np.asarray(sv)
        if sv.ndim == 3:                  # newer shap: (n, features, classes)
            sv = sv[:, :, -1]
        base = float(np.atleast_1d(self.explainer.expected_value)[-1])
        return sv, base

    def prob_space(self, X) -> tuple[np.ndarray, float]:
        """(n, features) contributions summing to p - base_p, and base_p."""
        Z = self.pre.transform(X)
        sv, base = self._raw(Z)
        if self.space == "probability":
            return sv, base
        p = self.pipeline.predict_proba(X)[:, 1]
        base_p = float(_sigmoid(base))
        logit_delta = sv.sum(axis=1)
        prob_delta = p - base_p
        # scale = d(prob)/d(logit) along the path; fall back to the derivative when the path is ~0
        with np.errstate(divide="ignore", invalid="ignore"):
            scale = np.where(np.abs(logit_delta) > 1e-9, prob_delta / logit_delta, p * (1 - p))
        return sv * scale[:, None], base_p


class Explainer:
    def __init__(self, model, background: pd.DataFrame | None = None):
        self.model = model
        members = model.members.values() if isinstance(model, AveragingEnsemble) else [model]
        self.parts = [_PipelineExplainer(m, background) for m in members]
        first = next(iter(members))
        self.pre = _Preprocessor(first)
        self.names = feature_names(first)
        if not self.available:
            log.info("No fast SHAP explainer for this model; explanations disabled")

    @property
    def available(self) -> bool:
        return all(p.available for p in self.parts)

    def explain_matrix(self, X: pd.DataFrame) -> tuple[np.ndarray, float]:
        if not self.available:
            raise RuntimeError("Explanations are not available for this model type")
        res = [p.prob_space(X) for p in self.parts]
        sv = np.mean([r[0] for r in res], axis=0)
        base = float(np.mean([r[1] for r in res]))
        return sv, base

    def shap_values(self, X: pd.DataFrame) -> np.ndarray:
        return self.explain_matrix(X)[0]

    def base_value(self, X: pd.DataFrame | None = None) -> float:
        if X is None:
            raise ValueError("pass a row to compute the base value")
        return self.explain_matrix(X)[1]

    def explain_row(self, X: pd.DataFrame, top_k: int = 8) -> tuple[list[dict], float]:
        row = X.iloc[[0]]
        Z = self.pre.transform(row)[0]
        sv, base = self.explain_matrix(row)
        sv = sv[0]
        order = np.argsort(-np.abs(sv))[:top_k]
        items = [
            {
                "feature": self.names[i],
                "value": round(float(Z[i]), 4),
                "contribution": round(float(sv[i]), 6),
                "direction": "towards fraud" if sv[i] > 0 else "towards legitimate",
            }
            for i in order
        ]
        return items, base
