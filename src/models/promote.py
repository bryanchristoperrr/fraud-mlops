"""Gerbang promosi Champion vs Challenger (Fase 3).

1. Challenger = kandidat dengan val AUPRC tertinggi dari training terakhir
   (artifacts/last_training.json yang ditulis train.py).
2. Champion   = versi model yang memegang alias `production` di MLflow Model Registry.
3. Aturan:
   - belum ada champion                       -> challenger langsung dipromosikan
   - AUPRC challenger - AUPRC champion >= 0.01 -> alias `production` dipindah ke challenger
   - selain itu                               -> champion dipertahankan
   Perbandingan dilakukan pada test set (bulan terbaru) yang SAMA: champion dievaluasi
   ulang pada data itu (compare_mode=reevaluate). Jika gagal (mis. fitur berubah),
   dipakai metrik yang tercatat di run champion.

Keluar dengan kode 0 baik dipromosikan maupun tidak; kode 1 hanya jika terjadi error.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone

import mlflow
from mlflow.sklearn import load_model
import pandas as pd

import yaml
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient
from sklearn.metrics import average_precision_score


def load_config(path: str = "configs/config.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_frame(processed_dir: str, name: str) -> pd.DataFrame:
    pq = os.path.join(processed_dir, f"{name}.parquet")
    if os.path.exists(pq):
        return pd.read_parquet(pq)
    return pd.read_csv(os.path.join(processed_dir, f"{name}.csv"))


def get_champion(client: MlflowClient, model_name: str, alias: str):
    try:
        return client.get_model_version_by_alias(model_name, alias)
    except MlflowException as exc:
        msg = str(exc)
        if "401" in msg or "403" in msg:
            raise SystemExit(
                "[MLFLOW DITOLAK] Gagal mengakses Model Registry DagsHub.\n"
                "  - Pastikan MLFLOW_TRACKING_USERNAME & MLFLOW_TRACKING_PASSWORD sudah di-set."
            ) from exc
        return None  # registered model / alias belum ada


def champion_score(client, champion, model_name, alias, mode, X_test, y_test, metric):
    """Kembalikan (skor, sumber_skor)."""
    if mode == "reevaluate":
        try:
            model = load_model(f"models:/{model_name}@{alias}")
            if model is None:
                raise RuntimeError("Champion model could not be loaded.")
            proba = model.predict_proba(X_test)[:, 1]
            return float(average_precision_score(y_test, proba)), "reevaluated_on_current_test"
        except Exception as exc:  # noqa: BLE001
            print(f"[PERINGATAN] Champion tidak bisa dievaluasi ulang ({exc!r}); "
                  "memakai metrik tersimpan.")
    run = client.get_run(champion.run_id)
    for key in (f"test_{metric}", f"val_{metric}"):
        if key in run.data.metrics:
            return float(run.data.metrics[key]), f"stored_{key}"
    tag_val = champion.tags.get(f"test_{metric}") if champion.tags else None
    if tag_val is not None:
        return float(tag_val), f"version_tag_test_{metric}"
    raise RuntimeError("Metrik champion tidak ditemukan.")


def write_step_summary(report: dict) -> None:
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if not path:
        return
    c = report["challenger"]
    lines = [
        "## Gerbang Promosi Model",
        "",
        "| | Model | AUPRC (test) |",
        "|---|---|---|",
        f"| Challenger | {c['label']} | {c['score']:.4f} |",
    ]
    if report.get("champion"):
        ch = report["champion"]
        lines.append(f"| Champion | v{ch['version']} | {ch['score']:.4f} ({ch['score_source']}) |")
    lines += ["", f"**Keputusan:** {report['decision']} — {report['reason']}"]
    with open(path, "a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def run(cfg: dict, dry_run: bool = False) -> dict:
    proj, pcfg, prom = cfg["project"], cfg["preprocess"], cfg["promotion"]
    model_name = proj["registered_model_name"]
    alias = proj["production_alias"]
    margin = float(proj["promotion_margin"])
    metric = prom.get("metric", "auprc")

    uri = os.environ.get("MLFLOW_TRACKING_URI") or cfg["mlflow"]["tracking_uri"]
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    client = MlflowClient()

    summary_path = cfg["training"]["summary_path"]
    if not os.path.exists(summary_path):
        raise SystemExit(f"[PROMOSI DIBATALKAN] {summary_path} tidak ditemukan. "
                         "Jalankan src/models/train.py sampai selesai terlebih dahulu.")
    with open(summary_path, encoding="utf-8") as f:
        summary = json.load(f)
    ok = [c for c in summary["candidates"] if c.get("status") == "ok"]
    if not ok:
        raise RuntimeError("Tidak ada kandidat model yang berhasil dilatih.")
    challenger = max(ok, key=lambda c: c[f"val_{metric}"])
    chal_score = float(challenger[f"test_{metric}"])
    print(f"Challenger : {challenger['label']} (run {challenger['run_id']}) "
          f"val_{metric}={challenger[f'val_{metric}']:.4f} test_{metric}={chal_score:.4f}")

    with open(os.path.join(pcfg["artifacts_dir"], "feature_meta.json"), encoding="utf-8") as f:
        meta = json.load(f)
    test = load_frame(pcfg["processed_dir"], "test")
    X_test = test[meta["numeric_features"] + meta["categorical_features"]]
    y_test = test[meta["target"]].astype(int)

    champion = get_champion(client, model_name, alias)
    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "registered_model": model_name,
        "alias": alias,
        "margin": margin,
        "metric": metric,
        "challenger": {"label": challenger["label"], "run_id": challenger["run_id"],
                       "model_uri": challenger["model_uri"], "score": chal_score},
        "champion": None,
    }

    already_registered = False
    if champion is None:
        promote = True
        reason = f"belum ada model dengan alias '{alias}'"
        print(f"Champion   : (tidak ada) -> {reason}")
    elif champion.run_id == challenger["run_id"]:
        promote = False
        already_registered = True
        reason = f"run {challenger['run_id']} sudah aktif sebagai champion v{champion.version}"
        report["champion"] = {"version": champion.version, "run_id": champion.run_id,
                              "score": chal_score, "score_source": "same_run_id"}
        report["delta"] = 0.0
        print(f"Champion   : v{champion.version} (run yang sama dengan challenger)")
    else:
        ch_score, source = champion_score(client, champion, model_name, alias,
                                          prom.get("compare_mode", "reevaluate"),
                                          X_test, y_test, metric)
        delta = chal_score - ch_score
        promote = delta >= margin - 1e-12
        reason = (f"selisih {metric} {delta:+.4f} "
                  f"{'>=' if promote else '<'} margin {margin}")
        report["champion"] = {"version": champion.version, "run_id": champion.run_id,
                              "score": ch_score, "score_source": source}
        report["delta"] = delta
        print(f"Champion   : v{champion.version} {metric}={ch_score:.4f} [{source}]")

    report["decision"] = "PROMOTED" if promote else "REJECTED"
    report["reason"] = reason
    print(f"Keputusan  : {report['decision']} ({reason})")

    if not dry_run and not already_registered and (promote or prom.get("register_rejected", True)):
        mv = mlflow.register_model(challenger["model_uri"], model_name)
        tags = {
            "model_type": challenger["model_type"],
            "treatment": challenger["treatment"],
            "threshold": f"{challenger['threshold']:.6f}",
            f"val_{metric}": f"{challenger[f'val_{metric}']:.6f}",
            f"test_{metric}": f"{chal_score:.6f}",
            "test_periods": ",".join(meta["split"].get("test_periods", [])),
            "promotion_decision": report["decision"],
            "promotion_reason": reason,
            "git_sha": os.environ.get("GITHUB_SHA", "local"),
        }
        if report["champion"]:
            tags["compared_with_version"] = str(report["champion"]["version"])
            tags[f"champion_{metric}"] = f"{report['champion']['score']:.6f}"
        for k, v in tags.items():
            client.set_model_version_tag(model_name, mv.version, k, v)
        report["registered_version"] = mv.version
        print(f"Terdaftar  : {model_name} v{mv.version}")

        if promote:
            client.set_registered_model_alias(model_name, alias, mv.version)
            print(f"Alias '{alias}' -> v{mv.version}")

    report_path = prom.get("report_path")
    if report_path:
        os.makedirs(os.path.dirname(report_path) or ".", exist_ok=True)
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, default=str)
    write_step_summary(report)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Gerbang promosi champion vs challenger")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--dry-run", action="store_true",
                        help="Hitung keputusan tanpa mendaftarkan model / memindah alias")
    args = parser.parse_args(argv)
    run(load_config(args.config), dry_run=args.dry_run)
    return 0


if __name__ == "__main__":
    sys.exit(main())