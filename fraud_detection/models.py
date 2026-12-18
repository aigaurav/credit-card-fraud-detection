"""Model pipelines. Resampling lives inside an imblearn Pipeline, so SMOTE is applied
only when fitting (to the training fold) and never touches validation or test rows."""
from __future__ import annotations

from functools import partial

import numpy as np
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .features import FeatureBuilder

MODEL_LABELS = {
    "logreg_baseline": "Logistic Regression (no resampling)",
    "logreg": "Logistic Regression + SMOTE",
    "random_forest": "Random Forest + SMOTE",
    "svm": "SVM (RBF) + SMOTE",
    "hist_gb": "Gradient Boosting + SMOTE",
    "ensemble": "Ensemble (RF + Gradient Boosting)",
}


class AveragingEnsemble:
    """Soft-voting ensemble of already fitted pipelines: the fraud probability is the
    mean of the members' probabilities. Members are trained independently, so the
    out-of-fold scores of the ensemble are simply the mean of the members' OOF scores."""

    def __init__(self, members: dict):
        self.members = members
        self.classes_ = np.array([0, 1])

    def predict_proba(self, X):
        return np.mean([m.predict_proba(X) for m in self.members.values()], axis=0)

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

    @property
    def named_steps(self):
        return next(iter(self.members.values())).named_steps


def _cap_majority(y, n_max: int) -> dict:
    """Under-sampling strategy: keep at most n_max legitimate rows, all frauds.
    A module-level function (not a lambda) so the fitted pipeline can be pickled."""
    y = np.asarray(y)
    return {0: int(min(n_max, (y == 0).sum()))}


def _smote_target(y, ratio: float) -> dict:
    """Oversample frauds up to ratio * legit count; never asks SMOTE to shrink the minority
    (which happens if a previous under-sampling step already raised the fraud share)."""
    y = np.asarray(y)
    n_fraud, n_legit = int((y == 1).sum()), int((y == 0).sum())
    return {1: max(n_fraud, int(ratio * n_legit))}


def _smote(cfg: dict) -> SMOTE:
    imb = cfg["imbalance"]
    return SMOTE(
        sampling_strategy=partial(_smote_target, ratio=imb["smote_ratio"]),
        k_neighbors=imb["smote_k_neighbors"],
        random_state=cfg["seed"],
    )


def _features(cfg: dict) -> FeatureBuilder:
    f = cfg["features"]
    return FeatureBuilder(add_hour=f["add_hour"], log_amount=f["log_amount"])


def build_model(name: str, cfg: dict, n_jobs: int = -1) -> Pipeline:
    seed = cfg["seed"]
    p = cfg["models"].get(name, {})

    if name == "logreg_baseline":
        return Pipeline([
            ("features", _features(cfg)),
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(C=cfg["models"]["logreg"]["C"], max_iter=2000)),
        ])
    if name == "logreg":
        return Pipeline([
            ("features", _features(cfg)),
            ("scale", StandardScaler()),
            ("smote", _smote(cfg)),
            ("clf", LogisticRegression(C=p["C"], max_iter=p["max_iter"])),
        ])
    if name == "random_forest":
        return Pipeline([
            ("features", _features(cfg)),
            ("smote", _smote(cfg)),
            ("clf", RandomForestClassifier(
                n_estimators=p["n_estimators"],
                max_depth=p["max_depth"],
                min_samples_leaf=p["min_samples_leaf"],
                max_features=p["max_features"],
                n_jobs=n_jobs,
                random_state=seed,
            )),
        ])
    if name == "svm":
        return Pipeline([
            ("features", _features(cfg)),
            ("scale", StandardScaler()),
            ("undersample", RandomUnderSampler(
                sampling_strategy=partial(_cap_majority, n_max=p["max_legit_samples"]),
                random_state=seed,
            )),
            ("smote", _smote(cfg)),
            ("clf", SVC(C=p["C"], gamma=p["gamma"], probability=True, random_state=seed)),
        ])
    if name == "hist_gb":
        return Pipeline([
            ("features", _features(cfg)),
            ("smote", _smote(cfg)),
            ("clf", HistGradientBoostingClassifier(
                learning_rate=p["learning_rate"],
                max_iter=p["max_iter"],
                max_leaf_nodes=p["max_leaf_nodes"],
                l2_regularization=p["l2_regularization"],
                random_state=seed,
            )),
        ])
    raise ValueError(f"Unknown model: {name}")


def transform_features(pipeline, X):
    """Run X through every fitted step except samplers and the final classifier,
    i.e. exactly what the classifier sees at prediction time."""
    Z = X
    for _, step in pipeline.steps[:-1]:
        if hasattr(step, "fit_resample"):
            continue
        Z = step.transform(Z)
    return Z


def enabled_models(cfg: dict) -> list[str]:
    names = ["logreg_baseline"]
    names += [n for n in ("logreg", "random_forest", "svm", "hist_gb") if cfg["models"].get(n, {}).get("enabled")]
    return names
