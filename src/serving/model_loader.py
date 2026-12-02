
"""Loader model ber-alias production dan threshold dari MLflow Model Registry (Fase 4)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import mlflow
from mlflow.sklearn import load_model
import yaml
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient


def load_config(path: str = "configs/config.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


@dataclass(frozen=True)
class ModelBundle:
    model: Any
    registered_model: str
    alias: str
    version: str
    run_id: str
    model_label: str
    threshold: float


class ModelRegistryLoader:
    def __init__(self, config_path: str | None = None) -> None:
        cfg_path = config_path or os.environ.get("CONFIG_PATH", "configs/config.yaml")
        cfg = load_config(cfg_path)
        proj = cfg["project"]
        self.tracking_uri = os.environ.get("MLFLOW_TRACKING_URI") or cfg["mlflow"]["tracking_uri"]
        self.model_name = os.environ.get("MODEL_NAME") or proj["registered_model_name"]
        self.alias = os.environ.get("MODEL_ALIAS") or proj["production_alias"]
        self.artifacts_dir = cfg.get("preprocess", {}).get("artifacts_dir", "artifacts")

    def load(self) -> ModelBundle:
        mlflow.set_tracking_uri(self.tracking_uri)
        mlflow.set_registry_uri(self.tracking_uri)
        client = MlflowClient()

        try:
            mv = client.get_model_version_by_alias(self.model_name, self.alias)
        except MlflowException as exc:
            msg = str(exc)
            if "401" in msg or "403" in msg:
                raise RuntimeError(
                    "Autentikasi MLflow DagsHub ditolak (401/403). "
                    "Pastikan MLFLOW_TRACKING_USERNAME & MLFLOW_TRACKING_PASSWORD sudah di-set."
                ) from exc
            raise RuntimeError(
                f"Model '{self.model_name}@{self.alias}' tidak ditemukan di Registry ({self.tracking_uri}). "
                "Pastikan promote.py sudah dijalankan."
            ) from exc

        tags = mv.tags or {}
        threshold = float(tags.get("threshold", 0.5))
        model_type = tags.get("model_type", "unknown")
        treatment = tags.get("treatment", "unknown")
        model_label = f"{model_type}-{treatment}"

        model_uri = f"models:/{self.model_name}@{self.alias}"
        model = load_model(model_uri)

        return ModelBundle(
            model=model,
            registered_model=self.model_name,
            alias=self.alias,
            version=str(mv.version),
            run_id=str(mv.run_id),
            model_label=model_label,
            threshold=threshold,
        )