"""Load the saved model bundle and score transactions."""
from __future__ import annotations

import json
from functools import cached_property
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .config import load_config, resolve
from .data import FEATURE_COLUMNS


def risk_level(prob: float, alert: float, high_risk: float) -> str:
    """low: pass. medium: alert, goes to the review queue. high: likely fraud, block / call."""
    if prob >= high_risk:
        return "high"
    if prob >= alert:
        return "medium"
    return "low"


SMALL_BATCH = 256


def _single_threaded(model) -> None:
    """Random forests are trained with n_jobs=-1; at serving time requests are small and
    spinning up a thread pool per request costs far more than scoring 300 trees."""
    pipelines = model.members.values() if hasattr(model, "members") else [model]
    for p in pipelines:
        clf = p[-1]
        if hasattr(clf, "n_jobs"):
            clf.n_jobs = 1


class FraudModel:
    def __init__(self, model_path: str | Path | None = None, threshold: float | None = None):
        cfg = load_config()
        path = resolve(model_path or cfg["serving"]["model_path"])
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. Run: python main.py train")
        self.path = path
        self.bundle = joblib.load(path)
        self.pipeline = self.bundle["pipeline"]
        _single_threaded(self.pipeline)
        self.threshold = float(threshold if threshold is not None else self.bundle["threshold"])
        self.high_risk_threshold = float(max(self.bundle.get("high_risk_threshold", 0.5), self.threshold))
        self.name = self.bundle["model_name"]
        self.label = self.bundle["label"]
        card = path.with_name("model_card.json")
        self.card = json.loads(card.read_text()) if card.exists() else {}

    @staticmethod
    def to_frame(rows) -> pd.DataFrame:
        if isinstance(rows, dict):
            rows = [rows]
        df = pd.DataFrame(rows)
        missing = [c for c in FEATURE_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(f"Missing fields: {missing}")
        return df[FEATURE_COLUMNS].astype(np.float64)

    def predict_proba(self, rows) -> np.ndarray:
        X = self.to_frame(rows)
        if len(X) < SMALL_BATCH:
            # OpenMP start-up dominates for a handful of rows (~60 ms vs ~1 ms single-threaded)
            with threadpool_limits(limits=1):
                return self.pipeline.predict_proba(X)[:, 1]
        return self.pipeline.predict_proba(X)[:, 1]

    def predict(self, rows) -> list[dict]:
        probs = self.predict_proba(rows)
        return [
            {
                "fraud_probability": round(float(p), 6),
                "is_fraud": bool(p >= self.threshold),
                "risk_level": risk_level(float(p), self.threshold, self.high_risk_threshold),
                "threshold": round(self.threshold, 6),
                "high_risk_threshold": round(self.high_risk_threshold, 6),
            }
            for p in probs
        ]

    @cached_property
    def explainer(self):
        from .explain import Explainer

        return Explainer(self.pipeline, self.bundle.get("background"))

    def explain(self, row: dict, top_k: int = 8) -> dict:
        ex = self.explainer
        result = self.predict(row)[0]
        if not ex.available:
            return result | {"explanation": None, "note": f"No SHAP explainer for {self.name}"}
        items, base = ex.explain_row(self.to_frame(row), top_k=top_k)
        return result | {"base_value": round(base, 6), "explanation": items}
