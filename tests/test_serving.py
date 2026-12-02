"""Unit & integration test untuk FastAPI Serving (Fase 4)."""
from __future__ import annotations

import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.serving import app as app_module
from src.serving.model_loader import ModelBundle


class DummyModel:
    """Model tiruan: memprediksi probabilitas tinggi jika log_amt >= log1p(500)."""

    def predict_proba(self, df):
        probs = np.where(df["log_amt"].to_numpy() >= np.log1p(500.0), 0.92, 0.05)
        return np.column_stack([1.0 - probs, probs])


SAMPLE_VALID_TXN = {
    "trans_date_trans_time": "2020-12-15 23:14:05",
    "cc_num": "4532110099887766",
    "amt": 892.50,
    "category": "shopping_net",
    "gender": "F",
    "city_pop": 45200,
    "lat": 34.0522,
    "long": -118.2437,
    "merch_lat": 35.1200,
    "merch_long": -117.5000,
    "dob": "1988-04-12",
}


@pytest.fixture()
def client(tmp_path, monkeypatch):
    log_file = tmp_path / "predictions.jsonl"
    monkeypatch.setenv("PREDICTION_LOG_PATH", str(log_file))

    dummy_bundle = ModelBundle(
        model=DummyModel(),
        registered_model="fraud-detector",
        alias="production",
        version="1",
        run_id="test-run-123",
        model_label="xgboost-class_weight",
        threshold=0.75,
    )
    monkeypatch.setattr(app_module.ModelRegistryLoader, "load", lambda self: dummy_bundle)

    with TestClient(app_module.app) as c:
        yield c, log_file


def test_health_endpoint(client):
    c, _ = client
    resp = c.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["model_version"] == "1"
    assert body["threshold"] == 0.75


def test_predict_fraud_and_write_log(client):
    c, log_file = client
    resp = c.post("/predict", json=SAMPLE_VALID_TXN)
    assert resp.status_code == 200
    body = resp.json()
    assert body["is_fraud"] == 1
    assert 0.0 <= body["fraud_probability"] <= 1.0
    assert body["threshold_used"] == 0.75

    # Pastikan log prediksi untuk Fase 5 tertulis
    lines = log_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    logged = json.loads(lines[0])
    assert logged["is_fraud"] == 1
    assert len(logged["features"]) == 13


def test_predict_batch(client):
    c, log_file = client
    normal_txn = dict(SAMPLE_VALID_TXN, amt=25.0, trans_date_trans_time="2020-12-15 23:20:00")
    resp = c.post("/predict/batch", json={"transactions": [SAMPLE_VALID_TXN, normal_txn]})
    assert resp.status_code == 200
    body = resp.json()
    assert body["count"] == 2
    assert body["fraud_count"] == 1
    assert len(log_file.read_text(encoding="utf-8").strip().splitlines()) == 2


def test_invalid_payload_rejected_422(client):
    c, _ = client
    bad_txn = dict(SAMPLE_VALID_TXN, amt=-10.0, lat=120.0)
    resp = c.post("/predict", json=bad_txn)
    assert resp.status_code == 422


def test_reload_endpoint(client):
    c, _ = client
    resp = c.post("/reload")
    assert resp.status_code == 200
    assert resp.json()["status"] == "reloaded"