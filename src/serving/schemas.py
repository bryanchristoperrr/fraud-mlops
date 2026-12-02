"""Skema Pydantic & rekayasa fitur real-time untuk API Serving (Fase 4)."""
from __future__ import annotations

import json
import math
import os
import threading
from collections import defaultdict, deque
from datetime import datetime, timedelta
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, field_validator

DEFAULT_NUMERIC_FEATURES = [
    "log_amt",
    "log_city_pop",
    "distance_km",
    "age",
    "hour",
    "day_of_week",
    "is_weekend",
    "is_night",
    "card_txn_count_1h",
    "card_txn_count_24h",
    "log_secs_since_last_txn",
]
DEFAULT_CATEGORICAL_FEATURES = ["category", "gender"]
DEFAULT_FIRST_TXN_GAP_SECS = 30.0 * 24.0 * 3600.0  # 30 hari (selaras dengan Fase 2)


class TransactionInput(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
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
        }
    )

    trans_date_trans_time: str = Field(..., description="Waktu transaksi (YYYY-MM-DD HH:MM:SS)")
    cc_num: str = Field(..., min_length=1, description="Nomor/ID kartu nasabah")
    amt: float = Field(..., ge=0.0, le=1_000_000.0, description="Nominal transaksi")
    category: str = Field(..., min_length=1, description="Kategori merchant")
    gender: Literal["M", "F", "UNKNOWN"] = Field(default="UNKNOWN", description="Gender nasabah")
    city_pop: float = Field(..., ge=0.0, description="Populasi kota nasabah")
    lat: float = Field(..., ge=-90.0, le=90.0, description="Lintang nasabah")
    long: float = Field(..., ge=-180.0, le=180.0, description="Bujur nasabah")
    merch_lat: float = Field(..., ge=-90.0, le=90.0, description="Lintang merchant")
    merch_long: float = Field(..., ge=-180.0, le=180.0, description="Bujur merchant")
    dob: str = Field(..., description="Tanggal lahir nasabah (YYYY-MM-DD)")

    # Opsional: diisi jika sistem hulu / feature store sudah menghitung velocity
    card_txn_count_1h: float | None = Field(default=None, ge=0.0)
    card_txn_count_24h: float | None = Field(default=None, ge=0.0)
    log_secs_since_last_txn: float | None = Field(default=None, ge=0.0)

    @field_validator("cc_num", mode="before")
    @classmethod
    def _coerce_cc_num(cls, v) -> str:
        return str(v).strip()

    @field_validator("gender", mode="before")
    @classmethod
    def _normalize_gender(cls, v) -> str:
        if v is None or str(v).strip() == "":
            return "UNKNOWN"
        return str(v).strip().upper()

    @field_validator("trans_date_trans_time")
    @classmethod
    def _validate_trans_time(cls, v: str) -> str:
        try:
            datetime.strptime(v, "%Y-%m-%d %H:%M:%S")
        except ValueError as exc:
            raise ValueError("Format trans_date_trans_time harus 'YYYY-MM-DD HH:MM:SS'") from exc
        return v

    @field_validator("dob")
    @classmethod
    def _validate_dob(cls, v: str) -> str:
        try:
            datetime.strptime(v, "%Y-%m-%d")
        except ValueError as exc:
            raise ValueError("Format dob harus 'YYYY-MM-DD'") from exc
        return v


class BatchTransactionInput(BaseModel):
    transactions: list[TransactionInput] = Field(..., min_length=1, max_length=5000)


class PredictionOutput(BaseModel):
    request_id: str
    is_fraud: int
    fraud_probability: float
    threshold_used: float
    model_version: str
    model_label: str
    latency_ms: float


class BatchPredictionOutput(BaseModel):
    count: int
    fraud_count: int
    model_version: str
    model_label: str
    threshold_used: float
    total_latency_ms: float
    predictions: list[PredictionOutput]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    registered_model: str
    alias: str
    model_version: str | None = None
    model_label: str | None = None
    threshold: float | None = None


class ReloadResponse(BaseModel):
    status: str
    model_version: str
    model_label: str
    threshold: float


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Hitung jarak permukaan bumi (km) identik dengan Fase 2."""
    r = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2
    return float(2.0 * r * math.asin(min(1.0, math.sqrt(a))))


class FeatureBuilder:
    """Mengubah TransactionInput menjadi DataFrame fitur siap-inferensi tanpa training-serving skew."""

    def __init__(self, feature_meta_path: str | None = "artifacts/feature_meta.json") -> None:
        self.numeric_features = list(DEFAULT_NUMERIC_FEATURES)
        self.categorical_features = list(DEFAULT_CATEGORICAL_FEATURES)
        if feature_meta_path and os.path.exists(feature_meta_path):
            with open(feature_meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            self.numeric_features = list(meta.get("numeric_features", self.numeric_features))
            self.categorical_features = list(meta.get("categorical_features", self.categorical_features))

        self._history: dict[str, deque[datetime]] = defaultdict(deque)
        self._lock = threading.Lock()

    def _compute_velocity(self, txn: TransactionInput, ts: datetime) -> tuple[float, float, float]:
        with self._lock:
            dq = self._history[txn.cc_num]
            cutoff_24h = ts - timedelta(hours=24)
            while dq and dq[0] < cutoff_24h:
                dq.popleft()

            prev_ts = dq[-1] if dq else None
            dq.append(ts)

            cutoff_1h = ts - timedelta(hours=1)
            cnt_1h = float(sum(1 for t in dq if t >= cutoff_1h))
            cnt_24h = float(len(dq))
            if prev_ts is None:
                gap_secs = DEFAULT_FIRST_TXN_GAP_SECS
            else:
                gap_secs = max(0.0, (ts - prev_ts).total_seconds())
            log_gap = float(np.log1p(gap_secs))

        return (
            float(txn.card_txn_count_1h) if txn.card_txn_count_1h is not None else cnt_1h,
            float(txn.card_txn_count_24h) if txn.card_txn_count_24h is not None else cnt_24h,
            float(txn.log_secs_since_last_txn) if txn.log_secs_since_last_txn is not None else log_gap,
        )

    def build_row(self, txn: TransactionInput) -> dict[str, float | str]:
        ts = datetime.strptime(txn.trans_date_trans_time, "%Y-%m-%d %H:%M:%S")
        dob = datetime.strptime(txn.dob, "%Y-%m-%d")

        hour = float(ts.hour)
        dow = float(ts.weekday())
        cnt_1h, cnt_24h, log_gap = self._compute_velocity(txn, ts)

        return {
            "log_amt": float(np.log1p(txn.amt)),
            "log_city_pop": float(np.log1p(txn.city_pop)),
            "distance_km": haversine_km(txn.lat, txn.long, txn.merch_lat, txn.merch_long),
            "age": max(0.0, (ts - dob).total_seconds() / (365.25 * 86400.0)),
            "hour": hour,
            "day_of_week": dow,
            "is_weekend": 1.0 if ts.weekday() >= 5 else 0.0,
            "is_night": 1.0 if (ts.hour >= 22 or ts.hour < 6) else 0.0,
            "card_txn_count_1h": cnt_1h,
            "card_txn_count_24h": cnt_24h,
            "log_secs_since_last_txn": log_gap,
            "category": str(txn.category).strip() or "UNKNOWN",
            "gender": str(txn.gender).strip() or "UNKNOWN",
        }

    def build_dataframe(self, transactions: list[TransactionInput]) -> pd.DataFrame:
        rows = [self.build_row(t) for t in transactions]
        cols = self.numeric_features + self.categorical_features
        df = pd.DataFrame(rows, columns=cols)
        for col in self.numeric_features:
            df[col] = df[col].astype(float)
        for col in self.categorical_features:
            df[col] = df[col].fillna("UNKNOWN").astype(str)
        return df