"""REST API for real-time fraud scoring.

    uvicorn fraud_detection.api:app --port 8000      (docs at /docs)
"""
from __future__ import annotations

import logging
import os
import time
from collections import Counter
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, create_model

from . import __version__
from .data import PCA_COLUMNS
from .predict import FraudModel

log = logging.getLogger("fraud_api")

_EXAMPLE = {
    "Time": 406.0, "V1": -2.3122, "V2": 1.952, "V3": -1.6099, "V4": 3.9979, "V5": -0.5222,
    "V6": -1.4265, "V7": -2.5374, "V8": 1.3917, "V9": -2.7701, "V10": -2.7723, "V11": 3.202,
    "V12": -2.8999, "V13": -0.5952, "V14": -4.2893, "V15": 0.3897, "V16": -1.1407,
    "V17": -2.8301, "V18": -0.0168, "V19": 0.417, "V20": 0.1269, "V21": 0.5172, "V22": -0.035,
    "V23": -0.4652, "V24": 0.3202, "V25": 0.0445, "V26": 0.1778, "V27": 0.2611, "V28": -0.1433,
    "Amount": 0.0,
}

Transaction = create_model(
    "Transaction",
    __config__=ConfigDict(json_schema_extra={"examples": [_EXAMPLE]}),
    Time=(float, Field(..., ge=0, description="Seconds since the first transaction in the dataset")),
    Amount=(float, Field(..., ge=0, description="Transaction amount")),
    **{c: (float, Field(..., description="Anonymised PCA component")) for c in PCA_COLUMNS},
)


class Prediction(BaseModel):
    fraud_probability: float
    is_fraud: bool
    risk_level: str = Field(..., description="low = pass, medium = review queue, high = likely fraud")
    threshold: float
    high_risk_threshold: float


class BatchRequest(BaseModel):
    transactions: list[Transaction] = Field(..., min_length=1, max_length=10_000)  # type: ignore[valid-type]


class BatchResponse(BaseModel):
    predictions: list[Prediction]
    flagged: int
    total: int


class Contribution(BaseModel):
    feature: str
    value: float
    contribution: float
    direction: str


class Explanation(Prediction):
    base_value: float | None = None
    explanation: list[Contribution] | None = None
    note: str | None = None


STATE: dict = {"model": None, "stats": Counter(), "started": time.time()}


@asynccontextmanager
async def lifespan(app: FastAPI):
    path = os.environ.get("MODEL_PATH")
    try:
        STATE["model"] = FraudModel(path)
        log.info("Loaded %s (threshold %.4f)", STATE["model"].label, STATE["model"].threshold)
    except FileNotFoundError as e:
        log.error("%s", e)
    yield


app = FastAPI(
    title="Credit Card Fraud Detection API",
    version=__version__,
    description="Scores card transactions for fraud risk and explains each decision with SHAP.",
    lifespan=lifespan,
)


@app.middleware("http")
async def timing(request: Request, call_next):
    t0 = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Process-Time-Ms"] = f"{1000 * (time.perf_counter() - t0):.2f}"
    return response


def _model() -> FraudModel:
    if STATE["model"] is None:
        raise HTTPException(503, "Model not loaded. Train it first: python main.py train")
    return STATE["model"]


@app.get("/health")
def health():
    return {"status": "ok" if STATE["model"] else "no_model", "version": __version__}


@app.get("/model")
def model_info():
    m = _model()
    card = m.card or {}
    return {
        "model": m.label,
        "threshold": m.threshold,
        "high_risk_threshold": m.high_risk_threshold,
        "threshold_policy": card.get("threshold_policy"),
        "trained_at": card.get("trained_at"),
        "test_metrics": (card.get("metrics") or {}).get("test_at_alert"),
        "input_features": card.get("input_features"),
    }


@app.post("/predict", response_model=Prediction)
def predict(tx: Transaction):  # type: ignore[valid-type]
    res = _model().predict(tx.model_dump())[0]
    STATE["stats"]["scored"] += 1
    STATE["stats"]["flagged"] += int(res["is_fraud"])
    return res


@app.post("/predict/batch", response_model=BatchResponse)
def predict_batch(req: BatchRequest):
    preds = _model().predict([t.model_dump() for t in req.transactions])
    flagged = sum(p["is_fraud"] for p in preds)
    STATE["stats"]["scored"] += len(preds)
    STATE["stats"]["flagged"] += flagged
    return {"predictions": preds, "flagged": flagged, "total": len(preds)}


@app.post("/explain", response_model=Explanation)
def explain(tx: Transaction, top_k: int = 8):  # type: ignore[valid-type]
    return _model().explain(tx.model_dump(), top_k=top_k)


@app.get("/stats")
def stats():
    s = STATE["stats"]
    return {
        "scored": s["scored"],
        "flagged": s["flagged"],
        "flag_rate": s["flagged"] / s["scored"] if s["scored"] else 0.0,
        "uptime_seconds": round(time.time() - STATE["started"], 1),
    }
