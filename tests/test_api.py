import pytest
from fastapi.testclient import TestClient

from app.main import app

VALID = {"type": "TRANSFER", "amount": 181.0,
         "oldbalanceOrg": 181.0, "newbalanceOrig": 0.0,
         "oldbalanceDest": 0.0, "newbalanceDest": 0.0}

PAYMENT = {"type": "PAYMENT", "amount": 9839.64,
           "oldbalanceOrg": 170136.0, "newbalanceOrig": 160296.36,
           "oldbalanceDest": 0.0, "newbalanceDest": 0.0}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:          # `with` runs the startup (model loading)
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert 0.0 < body["threshold"] < 1.0


def test_predict_returns_valid_structure(client):
    r = client.post("/predict", json=VALID)
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {"fraud_probability", "is_fraud", "threshold", "model"}
    assert 0.0 <= body["fraud_probability"] <= 1.0
    assert body["is_fraud"] == (body["fraud_probability"] >= body["threshold"])


def test_payment_is_not_flagged(client):
    # PAYMENT transactions never contain fraud in the training data
    r = client.post("/predict", json=PAYMENT)
    assert r.status_code == 200
    assert r.json()["is_fraud"] is False


def test_invalid_type_rejected(client):
    r = client.post("/predict", json={**VALID, "type": "BITCOIN"})
    assert r.status_code == 422


def test_negative_amount_rejected(client):
    r = client.post("/predict", json={**VALID, "amount": -5})
    assert r.status_code == 422


def test_missing_field_rejected(client):
    bad = {k: v for k, v in VALID.items() if k != "amount"}
    assert client.post("/predict", json=bad).status_code == 422


def test_batch(client):
    r = client.post("/predict/batch", json={"transactions": [VALID, PAYMENT]})
    assert r.status_code == 200
    assert len(r.json()) == 2


def test_empty_batch_rejected(client):
    assert client.post("/predict/batch", json={"transactions": []}).status_code == 422
