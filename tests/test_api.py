import pytest
from fastapi.testclient import TestClient

from fraud_detection.data import FEATURE_COLUMNS


@pytest.fixture()
def client(trained_dir, monkeypatch):
    out, _ = trained_dir
    monkeypatch.setenv("MODEL_PATH", str(out / "models" / "fraud_model.joblib"))
    from fraud_detection import api

    with TestClient(api.app) as c:
        yield c


def _tx(df, label):
    row = df[df.Class == label].iloc[0]
    return {c: float(row[c]) for c in FEATURE_COLUMNS}


def test_health_and_model(client):
    assert client.get("/health").json()["status"] == "ok"
    info = client.get("/model").json()
    assert 0 < info["threshold"] < 1 and info["input_features"] == FEATURE_COLUMNS


def test_predict_fraud_vs_legit(client, synthetic_df):
    f = client.post("/predict", json=_tx(synthetic_df, 1))
    assert f.status_code == 200 and "X-Process-Time-Ms" in f.headers
    l_ = client.post("/predict", json=_tx(synthetic_df, 0)).json()
    assert f.json()["fraud_probability"] > l_["fraud_probability"]
    assert f.json()["risk_level"] in {"low", "medium", "high"}


def test_validation_errors(client, synthetic_df):
    tx = _tx(synthetic_df, 0)
    tx.pop("V7")
    assert client.post("/predict", json=tx).status_code == 422
    tx = _tx(synthetic_df, 0) | {"Amount": -5}
    assert client.post("/predict", json=tx).status_code == 422
    assert client.post("/predict/batch", json={"transactions": []}).status_code == 422


def test_batch_and_stats(client, synthetic_df):
    txs = [{c: float(r[c]) for c in FEATURE_COLUMNS} for _, r in synthetic_df.head(25).iterrows()]
    body = client.post("/predict/batch", json={"transactions": txs}).json()
    assert body["total"] == 25 and len(body["predictions"]) == 25
    assert body["flagged"] == sum(p["is_fraud"] for p in body["predictions"])
    assert client.get("/stats").json()["scored"] >= 25


def test_explain(client, synthetic_df):
    r = client.post("/explain?top_k=5", json=_tx(synthetic_df, 1)).json()
    if r.get("explanation") is not None:
        assert len(r["explanation"]) == 5
        assert {"feature", "value", "contribution", "direction"} <= set(r["explanation"][0])
    else:
        assert r["note"]
