"""Gerbang validasi data (Fase 2).

Memvalidasi setiap batch CSV di data/batches/ terhadap aturan di
configs/schema_sparkov.yaml memakai Pandera. Jika ada satu saja batch yang
gagal, skrip keluar dengan exit code 1 sehingga GitHub Actions menghentikan
pipeline sebelum preprocessing/training.

Contoh:
    python src/data/validate.py                       # semua batch
    python src/data/validate.py --files data/batches/sparkov_2019-04.csv
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from datetime import datetime, timezone

import pandas as pd
from pandera.errors import SchemaError, SchemaErrors

import yaml

try:  # Pandera >= 0.24 merekomendasikan namespace pandera.pandas
    import pandera.pandas as pa
except ImportError:  # pragma: no cover - versi Pandera lama
    import pandera as pa


# ---------------------------------------------------------------------------
# Utilitas
# ---------------------------------------------------------------------------
def load_yaml(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _safe(fn, fallback):
    """Bungkus fungsi cek agar error tipe data (mis. teks di kolom angka)
    dilaporkan sebagai kegagalan, bukan crash."""

    def wrapped(s: pd.Series):
        try:
            return fn(s)
        except Exception:  # noqa: BLE001
            return fallback(s)

    return wrapped


def _all_false(s: pd.Series) -> pd.Series:
    return pd.Series(False, index=s.index)


# ---------------------------------------------------------------------------
# Fungsi cek per kolom
# ---------------------------------------------------------------------------
def _is_kind(kind: str):
    def fn(s: pd.Series) -> bool:
        if kind == "numeric":
            return pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)
        if kind == "integer":
            if pd.api.types.is_integer_dtype(s):
                return True
            # Kolom integer yang punya NaN akan dibaca pandas sebagai float
            if pd.api.types.is_float_dtype(s):
                non_null = s.dropna()
                return bool((non_null % 1 == 0).all())
            return False
        if kind == "string":
            if pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
                return False
            non_null = s.dropna()
            return bool(non_null.map(lambda v: isinstance(v, str)).all())
        raise ValueError(f"kind tidak dikenal: {kind}")

    return _safe(fn, lambda s: False)


def build_schema(schema_cfg: dict) -> "pa.DataFrameSchema":
    default_null = float(schema_cfg.get("default_max_null_frac", 0.0))
    columns = {}

    for col, rules in schema_cfg["columns"].items():
        checks = []
        kind = rules.get("kind")
        if kind:
            checks.append(
                pa.Check(_is_kind(kind), name=f"dtype_{kind}",
                         error=f"tipe data kolom '{col}' harus {kind}")
            )

        tol = float(rules.get("max_null_frac", default_null))
        checks.append(
            pa.Check(
                _safe(lambda s, tol=tol: float(s.isna().mean()) <= tol, lambda s: False),
                name="max_null_frac",
                error=f"proporsi NaN kolom '{col}' melebihi {tol}",
            )
        )

        if "min" in rules:
            mn = rules["min"]
            checks.append(
                pa.Check(
                    _safe(lambda s, mn=mn: s.isna() | (pd.to_numeric(s, errors="coerce") >= mn),
                          _all_false),
                    name="min_value",
                    error=f"nilai '{col}' harus >= {mn}",
                )
            )
        if "max" in rules:
            mx = rules["max"]
            checks.append(
                pa.Check(
                    _safe(lambda s, mx=mx: s.isna() | (pd.to_numeric(s, errors="coerce") <= mx),
                          _all_false),
                    name="max_value",
                    error=f"nilai '{col}' harus <= {mx}",
                )
            )
        if "allowed" in rules:
            allowed = list(rules["allowed"])
            checks.append(
                pa.Check(
                    _safe(lambda s, allowed=allowed: s.isna() | s.isin(allowed), _all_false),
                    name="allowed_values",
                    error=f"nilai '{col}' harus salah satu dari {allowed}",
                )
            )
        if "datetime_format" in rules:
            fmt = rules["datetime_format"]
            checks.append(
                pa.Check(
                    _safe(
                        lambda s, fmt=fmt: s.isna()
                        | pd.to_datetime(s, format=fmt, errors="coerce").notna(),
                        _all_false,
                    ),
                    name="datetime_format",
                    error=f"format tanggal '{col}' harus {fmt}",
                )
            )

        # nullable=True: toleransi NaN dikendalikan oleh cek max_null_frac di atas
        columns[col] = pa.Column(dtype=None, checks=checks, nullable=True, required=True)

    min_rows = int(schema_cfg.get("min_rows", 1))
    return pa.DataFrameSchema(
        columns=columns,
        checks=[pa.Check(lambda df: len(df) >= min_rows, name="min_rows",
                         error=f"batch harus memiliki minimal {min_rows} baris")],
        strict=False,
        name=schema_cfg.get("dataset", "dataset"),
    )


# ---------------------------------------------------------------------------
# Validasi file
# ---------------------------------------------------------------------------
def _summarize_failures(failure_cases: pd.DataFrame, max_examples: int = 5) -> list[dict]:
    summary = []
    fc = failure_cases.copy()
    for key in ("column", "check"):
        if key not in fc.columns:
            fc[key] = None
    fc["column"] = fc["column"].astype(str)
    fc["check"] = fc["check"].astype(str)
    # Untuk kolom yang hilang, Pandera mengisi 'column' dengan nama schema;
    # nama kolom yang hilang ada di failure_case.
    if "failure_case" in fc.columns:
        missing = fc["check"].str.contains("column_in_dataframe")
        fc.loc[missing, "column"] = fc.loc[missing, "failure_case"].astype(str)
    for (column, check), grp in fc.groupby(["column", "check"], sort=False, dropna=False):
        summary.append({
            "column": column,
            "check": check,
            "n_failures": int(len(grp)),
            "examples": [str(v) for v in grp["failure_case"].head(max_examples).tolist()]
            if "failure_case" in grp.columns else [],
        })
    return summary


def validate_file(path: str, schema: "pa.DataFrameSchema") -> dict:
    result = {"file": path, "status": "passed", "n_rows": 0, "errors": []}
    try:
        df = pd.read_csv(path, low_memory=False)
    except pd.errors.EmptyDataError:
        result.update(status="failed", errors=[{"column": "-", "check": "read_csv",
                                                "n_failures": 1, "examples": ["file kosong"]}])
        return result
    except Exception as exc:  # noqa: BLE001 - CSV rusak
        result.update(status="failed", errors=[{"column": "-", "check": "read_csv",
                                                "n_failures": 1, "examples": [repr(exc)]}])
        return result

    result["n_rows"] = int(len(df))
    try:
        schema.validate(df, lazy=True)
    except SchemaErrors as err:
        result["status"] = "failed"
        result["errors"] = _summarize_failures(err.failure_cases)
    except SchemaError as err:  # pragma: no cover - jika lazy dimatikan
        result["status"] = "failed"
        result["errors"] = [{"column": "-", "check": "schema", "n_failures": 1,
                             "examples": [str(err)]}]
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Gerbang validasi Pandera")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--files", nargs="*", help="CSV tertentu; default semua batch")
    args = parser.parse_args(argv)

    cfg = load_yaml(args.config)
    val_cfg = cfg["validation"]
    schema = build_schema(load_yaml(val_cfg["schema_path"]))

    if args.files:
        files = args.files
    else:
        batches_dir = cfg["datasets"][cfg["active_dataset"]]["batches_dir"]
        files = sorted(glob.glob(os.path.join(batches_dir, val_cfg["batch_glob"])))

    if not files:
        print("[VALIDASI GAGAL] Tidak ada file batch yang ditemukan. Sudah `dvc pull`?")
        return 1

    results = [validate_file(f, schema) for f in files]

    n_fail = 0
    for r in results:
        if r["status"] == "passed":
            print(f"[LOLOS] {r['file']} ({r['n_rows']:,} baris)")
            continue
        n_fail += 1
        print(f"[GAGAL] {r['file']} ({r['n_rows']:,} baris)")
        for e in r["errors"]:
            print(f"    - kolom={e['column']} cek={e['check']} "
                  f"jumlah={e['n_failures']} contoh={e['examples'][:3]}")

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "n_files": len(results),
        "n_failed": n_fail,
        "results": results,
    }
    report_path = val_cfg.get("report_path")
    if report_path:
        os.makedirs(os.path.dirname(report_path) or ".", exist_ok=True)
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)

    if n_fail:
        print(f"\n[VALIDASI GAGAL] {n_fail}/{len(results)} batch tidak lolos. Pipeline dihentikan.")
        return 1
    print(f"\n[VALIDASI LOLOS] Semua {len(results)} batch valid.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
