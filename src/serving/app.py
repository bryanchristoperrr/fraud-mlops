"""FastAPI Fraud Detection Serving Service (Fase 4)."""
from __future__ import annotations

import json
import os
import threading
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone

from fastapi import FastAPI, HTTPException

from src.serving.model_loader import ModelBundle, ModelRegistryLoader
from src.serving.schemas import (
    BatchPredictionOutput,
    BatchTransactionInput,
    FeatureBuilder,
    HealthResponse,
    PredictionOutput,
    ReloadResponse,
    TransactionInput,
)


class PredictionLogger:
    """Mencatat fitur + hasil inferensi ke JSONL untuk pemantauan drift Fase 5."""

    def __init__(self, log_path: str) -> None:
        self.log_path = log_path
        self._lock = threading.Lock()

    def write(self, records: list[dict]) -> None:
        if not records:
            return
        parent = os.path.dirname(self.log_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with self._lock:
            with open(self.log_path, "a", encoding="utf-8") as f:
                for rec in records:
                    f.write(json.dumps(rec, default=str) + "\n")


class ServingState:
    def __init__(self) -> None:
        self.loader = ModelRegistryLoader()
        meta_path = os.path.join(self.loader.artifacts_dir, "feature_meta.json")
        self.feature_builder = FeatureBuilder(meta_path)
        self.logger = PredictionLogger(
            os.environ.get("PREDICTION_LOG_PATH", "logs/predictions.jsonl")
        )
        self.bundle: ModelBundle | None = None
        self._bundle_lock = threading.RLock()

    def load_model(self) -> ModelBundle:
        bundle = self.loader.load()
        with self._bundle_lock:
            self.bundle = bundle
        return bundle

    def get_bundle(self) -> ModelBundle:
        with self._bundle_lock:
            if self.bundle is None:
                raise HTTPException(status_code=503, detail="Model belum dimuat.")
            return self.bundle


state: ServingState | None = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global state
    state = ServingState()
    if os.environ.get("SKIP_MODEL_LOAD", "0") != "1":
        state.load_model()
    yield


app = FastAPI(
    title="Credit Card Fraud Detection API",
    description="MLOps Serving API yang memuat model ber-alias production dari MLflow Registry.",
    version="1.0.0",
    lifespan=lifespan,
)


def _get_state() -> ServingState:
    if state is None:
        raise HTTPException(status_code=503, detail="Service belum siap.")
    return state


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health() -> HealthResponse:
    srv = _get_state()
    bundle = srv.bundle
    return HealthResponse(
        status="ok" if bundle is not None else "degraded",
        model_loaded=bundle is not None,
        registered_model=srv.loader.model_name,
        alias=srv.loader.alias,
        model_version=bundle.version if bundle else None,
        model_label=bundle.model_label if bundle else None,
        threshold=bundle.threshold if bundle else None,
    )


@app.post("/reload", response_model=ReloadResponse, tags=["System"])
def reload_model() -> ReloadResponse:
    srv = _get_state()
    try:
        bundle = srv.load_model()
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"Gagal memuat ulang model: {exc}") from exc
    return ReloadResponse(
        status="reloaded",
        model_version=bundle.version,
        model_label=bundle.model_label,
        threshold=bundle.threshold,
    )


@app.post("/predict", response_model=PredictionOutput, tags=["Inference"])
def predict(txn: TransactionInput) -> PredictionOutput:
    srv = _get_state()
    bundle = srv.get_bundle()

    t0 = time.perf_counter()
    df = srv.feature_builder.build_dataframe([txn])
    proba = float(bundle.model.predict_proba(df)[:, 1][0])
    is_fraud = int(proba >= bundle.threshold)
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    req_id = str(uuid.uuid4())

    srv.logger.write([
        {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "request_id": req_id,
            "features": df.iloc[0].to_dict(),
            "fraud_probability": proba,
            "is_fraud": is_fraud,
            "threshold_used": bundle.threshold,
            "model_version": bundle.version,
            "model_label": bundle.model_label,
            "latency_ms": latency_ms,
        }
    ])

    return PredictionOutput(
        request_id=req_id,
        is_fraud=is_fraud,
        fraud_probability=proba,
        threshold_used=bundle.threshold,
        model_version=bundle.version,
        model_label=bundle.model_label,
        latency_ms=latency_ms,
    )


@app.post("/predict/batch", response_model=BatchPredictionOutput, tags=["Inference"])
def predict_batch(payload: BatchTransactionInput) -> BatchPredictionOutput:
    srv = _get_state()
    bundle = srv.get_bundle()

    t0 = time.perf_counter()
    df = srv.feature_builder.build_dataframe(payload.transactions)
    probas = bundle.model.predict_proba(df)[:, 1]
    total_latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    per_item_latency = round(total_latency_ms / len(payload.transactions), 3)
    ts_now = datetime.now(timezone.utc).isoformat()

    predictions: list[PredictionOutput] = []
    log_records: list[dict] = []
    for idx, p in enumerate(probas):
        proba = float(p)
        is_fraud = int(proba >= bundle.threshold)
        req_id = str(uuid.uuid4())
        predictions.append(
            PredictionOutput(
                request_id=req_id,
                is_fraud=is_fraud,
                fraud_probability=proba,
                threshold_used=bundle.threshold,
                model_version=bundle.version,
                model_label=bundle.model_label,
                latency_ms=per_item_latency,
            )
        )
        log_records.append(
            {
                "timestamp_utc": ts_now,
                "request_id": req_id,
                "features": df.iloc[idx].to_dict(),
                "fraud_probability": proba,
                "is_fraud": is_fraud,
                "threshold_used": bundle.threshold,
                "model_version": bundle.version,
                "model_label": bundle.model_label,
                "latency_ms": per_item_latency,
            }
        )

    srv.logger.write(log_records)
    return BatchPredictionOutput(
        count=len(predictions),
        fraud_count=sum(p.is_fraud for p in predictions),
        model_version=bundle.version,
        model_label=bundle.model_label,
        threshold_used=bundle.threshold,
        total_latency_ms=total_latency_ms,
        predictions=predictions,
    )