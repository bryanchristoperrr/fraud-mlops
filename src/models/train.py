"""Training & eksperimen imbalance (Fase 3).

Menjalankan 6 kombinasi: {XGBoost, Logistic Regression} x {baseline, class_weight, SMOTE}.
Setiap kombinasi dicatat sebagai nested run di MLflow (DagsHub) dengan:
- threshold optimal (F1 maksimum pada kurva Precision-Recall data validasi)
- AUPRC, ROC-AUC, F1, Precision, Recall (validasi & test), waktu latih, seed=42
- model siap-saji: sklearn Pipeline [preprocessor (RobustScaler+OHE) -> model]
    sehingga serving cukup mengirim fitur hasil build_features().

Ringkasan kandidat ditulis ke artifacts/last_training.json untuk dibaca promote.py.

Env yang dibutuhkan (DagsHub):
  MLFLOW_TRACKING_USERNAME, MLFLOW_TRACKING_PASSWORD (token DagsHub)
  MLFLOW_TRACKING_URI (opsional, default dari configs/config.yaml)
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from datetime import datetime, timezone
from importlib import metadata

import joblib
import mlflow
from mlflow.exceptions import MlflowException
import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline


def load_config(path: str = "configs/config.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def load_frame(processed_dir: str, name: str) -> pd.DataFrame:
    pq = os.path.join(processed_dir, f"{name}.parquet")
    if os.path.exists(pq):
        return pd.read_parquet(pq)
    return pd.read_csv(os.path.join(processed_dir, f"{name}.csv"))


def setup_mlflow(cfg: dict) -> str:
    uri = os.environ.get("MLFLOW_TRACKING_URI") or cfg["mlflow"]["tracking_uri"]
    mlflow.set_tracking_uri(uri)
    try:
        mlflow.set_experiment(cfg["mlflow"]["experiment_name"])
    except MlflowException as exc:
        msg = str(exc)
        if "401" in msg or "403" in msg:
            raise SystemExit(
                f"[MLFLOW DITOLAK] Tidak punya izin menulis ke {uri}.\n"
                "  - Pastikan MLFLOW_TRACKING_USERNAME & MLFLOW_TRACKING_PASSWORD (token DagsHub) sudah di-set.\n"
                "  - Akun DagsHub Anda harus collaborator (Writer) di repo tersebut."
            ) from exc
        raise
    return uri


# ---------------------------------------------------------------------------
# Model & perlakuan imbalance
# ---------------------------------------------------------------------------
def build_estimator(model_name: str, treatment: str, y_train: pd.Series, cfg: dict, seed: int):
    tcfg = cfg["training"]
    n_pos = int(y_train.sum())
    n_neg = int(len(y_train) - n_pos)

    if model_name == "xgboost":
        from xgboost import XGBClassifier

        params = dict(tcfg.get("xgboost", {}))
        params.setdefault("random_state", seed)
        params.setdefault("n_jobs", -1)
        params.setdefault("eval_metric", "aucpr")
        if treatment == "class_weight":
            params["scale_pos_weight"] = n_neg / max(n_pos, 1)
        clf = XGBClassifier(**params)
    elif model_name == "logreg":
        lcfg = tcfg.get("logreg", {})
        clf = LogisticRegression(
            max_iter=int(lcfg.get("max_iter", 2000)),
            C=float(lcfg.get("C", 1.0)),
            class_weight="balanced" if treatment == "class_weight" else None,
            random_state=seed,
        )
    else:
        raise ValueError(f"Model tidak dikenal: {model_name}")

    if treatment == "smote":
        # SMOTE di dalam imblearn Pipeline: oversampling hanya terjadi saat fit
        # (data latih), tidak pernah menyentuh data validasi/test -> tanpa leakage.
        from imblearn.over_sampling import SMOTE
        from imblearn.pipeline import Pipeline as ImbPipeline

        scfg = tcfg.get("smote", {})
        strategy = float(scfg.get("sampling_strategy", 0.1))
        if n_pos / max(n_neg, 1) >= strategy:
            strategy = 1.0
        smote = SMOTE(sampling_strategy=strategy,
                      k_neighbors=min(int(scfg.get("k_neighbors", 5)), max(n_pos - 1, 1)),
                      random_state=seed)
        return ImbPipeline([("smote", smote), ("model", clf)]), clf
    if treatment not in ("baseline", "class_weight"):
        raise ValueError(f"Perlakuan tidak dikenal: {treatment}")
    return clf, clf


# ---------------------------------------------------------------------------
# Metrik
# ---------------------------------------------------------------------------
def best_f1_threshold(y_true, proba) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    p, r = precision[:-1], recall[:-1]
    f1 = np.divide(2 * p * r, p + r, out=np.zeros_like(p), where=(p + r) > 0)
    if len(f1) == 0 or float(np.max(f1)) == 0.0:
        return 0.5
    return float(thresholds[int(np.argmax(f1))])


def evaluate(y_true, proba, threshold: float) -> dict:
    pred = (proba >= threshold).astype(int)
    return {
        "auprc": float(average_precision_score(y_true, proba)),
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
    }


def log_pr_curve(y_true, proba, threshold: float, title: str) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        precision, recall, thr = precision_recall_curve(y_true, proba)
        idx = int(np.argmin(np.abs(thr - threshold)))
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.plot(recall, precision, lw=1.5)
        ax.scatter([recall[idx]], [precision[idx]], color="red", zorder=3,
                   label=f"threshold={threshold:.3f}")
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_title(title)
        ax.legend()
        fig.tight_layout()
        mlflow.log_figure(fig, "pr_curve_val.png")
        plt.close(fig)
    except Exception as exc:  # noqa: BLE001 - grafik bersifat opsional
        print(f"  (lewati grafik PR: {exc})")


def pip_requirements(model_name: str) -> list[str]:
    pkgs = ["mlflow", "scikit-learn", "pandas", "numpy", "joblib"]
    if model_name == "xgboost":
        pkgs.append("xgboost")
    reqs = []
    for p in pkgs:
        try:
            reqs.append(f"{p}=={metadata.version(p)}")
        except metadata.PackageNotFoundError:
            reqs.append(p)
    return reqs


# Tipe non-sklearn yang aman dimuat ulang. MLflow 3.x menyimpan model sklearn dengan
# format "skops" yang menolak tipe di luar sklearn kecuali diizinkan eksplisit.
TRUSTED_TYPES = {
    "xgboost": ["xgboost.core.Booster", "xgboost.sklearn.XGBClassifier"],
    "logreg": [],
}


def _untrusted_from_error(msg: str) -> list[str]:
    match = re.search(r"Untrusted types found in the file: \[(.*?)\]", msg)
    return re.findall(r"'([^']+)'", match.group(1)) if match else []


def log_serving_model(serving_model, input_example: pd.DataFrame, model_name: str):
    kwargs = dict(sk_model=serving_model, input_example=input_example,
                  pip_requirements=pip_requirements(model_name))
    trusted = list(TRUSTED_TYPES.get(model_name, []))

    def _log(extra: dict):
        # Gunakan artifact_path="model" agar kompatibel penuh dengan MLflow server DagsHub
        try:
            return mlflow.sklearn.log_model(artifact_path="model", **kwargs, **extra)
        except TypeError:
            return mlflow.sklearn.log_model(artifact_path="model", **kwargs)

    for _ in range(10):
        try:
            return _log({"skops_trusted_types": trusted} if trusted else {})
        except MlflowException as exc:
            extra_types = [t for t in _untrusted_from_error(str(exc)) if t not in trusted]
            if not extra_types:
                raise
            print(f"  (izinkan tipe tambahan untuk skops: {extra_types})")
            trusted += extra_types
    raise RuntimeError("Gagal menyimpan model: tipe skops tidak tepercaya terus bertambah.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def run(cfg: dict) -> dict:
    seed = int(cfg["project"]["seed"])
    set_seed(seed)
    pcfg, tcfg = cfg["preprocess"], cfg["training"]

    with open(os.path.join(pcfg["artifacts_dir"], "feature_meta.json"), encoding="utf-8") as f:
        meta = json.load(f)
    preprocessor = joblib.load(os.path.join(pcfg["artifacts_dir"], "preprocessor.joblib"))
    feats = meta["numeric_features"] + meta["categorical_features"]
    target = meta["target"]

    train = load_frame(pcfg["processed_dir"], "train")
    val = load_frame(pcfg["processed_dir"], "val")
    test = load_frame(pcfg["processed_dir"], "test")
    X_tr_raw, y_tr = train[feats], train[target].astype(int)
    X_va_raw, y_va = val[feats], val[target].astype(int)
    X_te_raw, y_te = test[feats], test[target].astype(int)

    # Scaler sudah di-fit HANYA pada train di preprocess.py; di sini hanya transform.
    X_tr = preprocessor.transform(X_tr_raw)
    X_va = preprocessor.transform(X_va_raw)
    X_te = preprocessor.transform(X_te_raw)

    tracking_uri = setup_mlflow(cfg)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    candidates = []

    with mlflow.start_run(run_name=f"training-{stamp}") as parent:
        mlflow.set_tags({
            "pipeline_stage": "training",
            "dataset": meta["dataset"],
            "git_sha": os.environ.get("GITHUB_SHA", "local"),
            "trigger": os.environ.get("GITHUB_EVENT_NAME", "manual"),
        })
        mlflow.log_params({
            "seed": seed,
            "n_train": len(train), "n_val": len(val), "n_test": len(test),
            "fraud_rate_train": round(float(y_tr.mean()), 6),
            "split_method": meta["split"]["method"],
            "test_periods": ",".join(meta["split"].get("test_periods", [])) or "-",
            "n_batches": len(meta["sources"]),
        })
        mlflow.log_dict(meta, "feature_meta.json")

        for model_name in tcfg["models"]:
            for treatment in tcfg["treatments"]:
                label = f"{model_name}-{treatment}"
                print(f"\n=== {label} ===")
                with mlflow.start_run(run_name=label, nested=True) as child:
                    try:
                        est, clf = build_estimator(model_name, treatment, y_tr, cfg, seed)
                        t0 = time.perf_counter()
                        est.fit(X_tr, y_tr)
                        train_time = time.perf_counter() - t0

                        p_va = clf.predict_proba(X_va)[:, 1]
                        thr = best_f1_threshold(y_va, p_va)
                        m_va = evaluate(y_va, p_va, thr)
                        p_te = clf.predict_proba(X_te)[:, 1]
                        m_te = evaluate(y_te, p_te, thr)

                        mlflow.set_tags({"model_type": model_name, "treatment": treatment,
                                         "parent_run_id": parent.info.run_id})
                        mlflow.log_params({"model_type": model_name, "treatment": treatment,
                                           "seed": seed, **{f"clf_{k}": v for k, v in
                                                            clf.get_params().items()
                                                            if isinstance(v, (int, float, str, bool))}})
                        if treatment == "smote":
                            mlflow.log_params({
                                "smote_sampling_strategy": est.named_steps["smote"].sampling_strategy,
                                "smote_k_neighbors": est.named_steps["smote"].k_neighbors})
                        mlflow.log_metrics({
                            "threshold": thr,
                            "train_time_sec": train_time,
                            **{f"val_{k}": v for k, v in m_va.items()},
                            **{f"test_{k}": v for k, v in m_te.items()},
                        })
                        log_pr_curve(y_va, p_va, thr, label)

                        # Model siap-saji: preprocessor (fit di train) + classifier.
                        # SMOTE tidak ikut karena hanya relevan saat training.
                        serving = Pipeline([("preprocessor", preprocessor), ("model", clf)])
                        info = log_serving_model(serving, X_va_raw.head(5), model_name)

                        cand = {"status": "ok", "label": label, "model_type": model_name,
                                "treatment": treatment, "run_id": child.info.run_id,
                                "model_uri": getattr(info, "model_uri", None)
                                or f"runs:/{child.info.run_id}/model",
                                "threshold": thr, "train_time_sec": train_time,
                                **{f"val_{k}": v for k, v in m_va.items()},
                                **{f"test_{k}": v for k, v in m_te.items()}}
                        print(f"  val AUPRC={m_va['auprc']:.4f} F1={m_va['f1']:.4f} "
                              f"| test AUPRC={m_te['auprc']:.4f} | thr={thr:.4f} "
                              f"| {train_time:.1f}s")
                    except Exception as exc:  # noqa: BLE001 - lanjutkan kombinasi lain
                        mlflow.set_tag("status", "failed")
                        mlflow.set_tag("error", repr(exc)[:500])
                        cand = {"status": "failed", "label": label, "model_type": model_name,
                                "treatment": treatment, "run_id": child.info.run_id,
                                "error": repr(exc)}
                        print(f"  GAGAL: {exc!r}")
                    candidates.append(cand)

        ok = [c for c in candidates if c["status"] == "ok"]
        if ok:
            best = max(ok, key=lambda c: c["val_auprc"])
            mlflow.set_tags({"best_child_run_id": best["run_id"], "best_label": best["label"]})
            mlflow.log_metric("best_val_auprc", best["val_auprc"])

    summary = {
        "timestamp_utc": stamp,
        "tracking_uri": tracking_uri,
        "experiment_name": cfg["mlflow"]["experiment_name"],
        "parent_run_id": parent.info.run_id,
        "selection_metric": "val_auprc",
        "candidates": candidates,
    }
    os.makedirs(os.path.dirname(tcfg["summary_path"]) or ".", exist_ok=True)
    with open(tcfg["summary_path"], "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\nRingkasan (urut val AUPRC):")
    for c in sorted(ok, key=lambda c: -c["val_auprc"]):
        print(f"  {c['label']:22s} val_auprc={c['val_auprc']:.4f} test_auprc={c['test_auprc']:.4f} "
              f"f1={c['val_f1']:.4f} P={c['val_precision']:.4f} R={c['val_recall']:.4f}")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Training 6 kombinasi eksperimen")
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args(argv)
    summary = run(load_config(args.config))
    if not any(c["status"] == "ok" for c in summary["candidates"]):
        print("[TRAINING GAGAL] Tidak ada model yang berhasil dilatih.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())