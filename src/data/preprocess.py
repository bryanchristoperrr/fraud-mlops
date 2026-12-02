"""Wrangling & Feature Engineering (Fase 2).

Alur:
  1. Gabung semua batch yang tersedia (data/batches/sparkov_YYYY-MM.csv)
  2. Hapus duplikat (baris identik + trans_num ganda)
  3. Bangun fitur: umur, jarak Haversine, jam/hari, log1p(amt), frekuensi per kartu
  4. Temporal split (default: bulan terakhir = test, bulan sebelumnya = validasi)
  5. Fit RobustScaler (+ OneHotEncoder untuk kategori) HANYA pada data latih

Keluaran:
  data/processed/{train,val,test}.parquet   fitur mentah (belum di-scale) + label
  artifacts/preprocessor.joblib             ColumnTransformer yang sudah di-fit
  artifacts/feature_meta.json               daftar fitur & ringkasan split

`build_features()` dipakai ulang oleh serving (Fase 4) agar preprocessing identik.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from typing import Any

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, RobustScaler

# ---------------------------------------------------------------------------
# Definisi fitur
# ---------------------------------------------------------------------------
SPARKOV_NUMERIC = [
    "log_amt",
    "age",
    "distance_km",
    "hour",
    "day_of_week",
    "is_weekend",
    "is_night",
    "log_city_pop",
    "card_txn_count_1h",
    "card_txn_count_24h",
    "log_secs_since_last_txn",
]
SPARKOV_CATEGORICAL = ["category", "gender"]

ULB_NUMERIC = [f"V{i}" for i in range(1, 29)] + ["log_amt", "hour"]
ULB_CATEGORICAL: list[str] = []

SECS_CAP = 30 * 24 * 3600  # transaksi pertama sebuah kartu -> dianggap 30 hari


def load_config(path: str = "configs/config.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def feature_columns(dataset: str) -> tuple[list[str], list[str]]:
    if dataset == "sparkov":
        return list(SPARKOV_NUMERIC), list(SPARKOV_CATEGORICAL)
    if dataset == "ulb":
        return list(ULB_NUMERIC), list(ULB_CATEGORICAL)
    raise ValueError(f"dataset tidak dikenal: {dataset}")


# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------
def haversine_km(lat1, lon1, lat2, lon2) -> np.ndarray:
    lat1, lon1, lat2, lon2 = (np.radians(np.asarray(x, dtype=float)) for x in (lat1, lon1, lat2, lon2))
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def _card_frequency(df: pd.DataFrame, ts_col: str, card_col: str = "cc_num") -> pd.DataFrame:
    """Frekuensi transaksi per kartu yang hanya melihat ke BELAKANG (tanpa leakage):
    jumlah transaksi kartu yang sama dalam 1 jam & 24 jam terakhir (termasuk transaksi ini)
    dan jarak waktu dari transaksi sebelumnya."""
    work = df[[card_col, ts_col]].copy()
    work["_one"] = 1.0
    work["_pos"] = np.arange(len(work))
    work = work.sort_values([card_col, ts_col, "_pos"], kind="mergesort")

    out = pd.DataFrame(index=work.index)
    for window, name in (("1h", "card_txn_count_1h"), ("24h", "card_txn_count_24h")):
        rolled = (
            work.groupby(card_col, sort=False)
            .rolling(window, on=ts_col)["_one"]
            .sum()
        )
        out[name] = rolled.to_numpy()

    secs = work.groupby(card_col, sort=False)[ts_col].diff().dt.total_seconds()
    secs = secs.fillna(SECS_CAP).clip(lower=0, upper=SECS_CAP)
    out["log_secs_since_last_txn"] = np.log1p(secs.to_numpy())
    return out.loc[df.index]


def build_features(df: pd.DataFrame, dataset: str = "sparkov",
                   ts_col: str = "trans_date_trans_time") -> pd.DataFrame:
    """Ubah data mentah menjadi fitur. Bisa dipanggil untuk 1 transaksi (serving):
    fitur frekuensi kartu otomatis bernilai 1 transaksi / jeda 30 hari jika riwayat
    kartu tidak tersedia."""
    df = df.copy()
    if dataset == "ulb":
        df["log_amt"] = np.log1p(df["Amount"].astype(float).clip(lower=0))
        df["hour"] = (df["Time"].astype(float) // 3600) % 24
        return df

    ts = pd.to_datetime(df[ts_col], format="%Y-%m-%d %H:%M:%S", errors="coerce")
    dob = pd.to_datetime(df["dob"], format="%Y-%m-%d", errors="coerce")
    df[ts_col] = ts

    df["log_amt"] = np.log1p(df["amt"].astype(float).clip(lower=0))
    df["age"] = (ts - dob).dt.days / 365.25
    df["distance_km"] = haversine_km(df["lat"], df["long"], df["merch_lat"], df["merch_long"])
    # Semua fitur numerik bertipe float agar schema model MLflow konsisten
    df["hour"] = ts.dt.hour.astype(float)
    df["day_of_week"] = ts.dt.day_of_week.astype(float)
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(float)
    df["is_night"] = ((df["hour"] >= 22) | (df["hour"] < 6)).astype(float)
    df["log_city_pop"] = np.log1p(df["city_pop"].astype(float).clip(lower=0))

    freq = _card_frequency(df, ts_col)
    for col in freq.columns:
        df[col] = freq[col].to_numpy()

    # Kategori bertipe string biasa (konsisten antara training & serving)
    for col in SPARKOV_CATEGORICAL:
        df[col] = df[col].astype("object")
    return df


# ---------------------------------------------------------------------------
# Wrangling
# ---------------------------------------------------------------------------
def load_batches(batches_dir: str, pattern: str) -> tuple[pd.DataFrame, list[str]]:
    files = sorted(glob.glob(os.path.join(batches_dir, pattern)))
    if not files:
        raise FileNotFoundError(f"Tidak ada batch '{pattern}' di {batches_dir}. Sudah `dvc pull`?")
    frames = [pd.read_csv(f, low_memory=False) for f in files]
    df = pd.concat(frames, ignore_index=True)
    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])
    return df, [os.path.basename(f) for f in files]


def remove_duplicates(df: pd.DataFrame, id_col: str | None) -> tuple[pd.DataFrame, dict]:
    n0 = len(df)
    df = df.drop_duplicates()
    n_exact = n0 - len(df)
    n_id = 0
    if id_col and id_col in df.columns:
        n1 = len(df)
        df = df.drop_duplicates(subset=[id_col], keep="first")
        n_id = n1 - len(df)
    print(f"Duplikat dihapus: {n_exact:,} baris identik, {n_id:,} {id_col or 'id'} ganda")
    return df.reset_index(drop=True), {"exact_duplicates": int(n_exact), "id_duplicates": int(n_id)}


def temporal_split(df: pd.DataFrame, ts_col: str, split_cfg: dict, dataset: str):
    df = df.sort_values(ts_col, kind="mergesort").reset_index(drop=True)
    method = split_cfg.get("method", "month")

    if method == "month" and dataset == "sparkov":
        periods = df[ts_col].dt.to_period("M").astype(str)
        uniq = sorted(periods.unique())
        n_val, n_test = int(split_cfg.get("val_months", 1)), int(split_cfg.get("test_months", 1))
        if len(uniq) >= n_val + n_test + 1:
            test_p = uniq[-n_test:]
            val_p = uniq[-(n_test + n_val):-n_test]
            train_p = uniq[: -(n_test + n_val)]
            parts = (df[periods.isin(train_p)], df[periods.isin(val_p)], df[periods.isin(test_p)])
            info = {"method": "month", "train_periods": train_p,
                    "val_periods": val_p, "test_periods": test_p}
            return parts, info
        print(f"[PERINGATAN] Hanya {len(uniq)} bulan tersedia; beralih ke split fraksi waktu.")

    n = len(df)
    n_test = int(round(n * float(split_cfg.get("test_frac", 0.15))))
    n_val = int(round(n * float(split_cfg.get("val_frac", 0.15))))
    i_val, i_test = n - n_test - n_val, n - n_test
    parts = (df.iloc[:i_val], df.iloc[i_val:i_test], df.iloc[i_test:])
    return parts, {"method": "fraction", "val_frac": split_cfg.get("val_frac"),
                   "test_frac": split_cfg.get("test_frac")}


def make_preprocessor(numeric: list[str], categorical: list[str]) -> ColumnTransformer:
    transformers: list[tuple[str, Any, list[str]]] = [("num", RobustScaler(), numeric)]
    if categorical:
        transformers.append(
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical)
        )
    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)


def save_frame(df: pd.DataFrame, path_no_ext: str) -> str:
    try:
        path = path_no_ext + ".parquet"
        df.to_parquet(path, index=False)
    except ImportError:  # pyarrow tidak terpasang -> CSV
        path = path_no_ext + ".csv"
        df.to_csv(path, index=False)
    return path


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def run(cfg: dict) -> dict:
    dataset = cfg["active_dataset"]
    dcfg = cfg["datasets"][dataset]
    pcfg = cfg["preprocess"]
    ts_col, target = dcfg["timestamp_col"], dcfg["target_col"]

    if dataset == "sparkov":
        raw, sources = load_batches(dcfg["batches_dir"], cfg["validation"]["batch_glob"])
        id_col = "trans_num"
    else:
        raw, sources = pd.read_csv(dcfg["raw_file"]), [os.path.basename(dcfg["raw_file"])]
        id_col = None
    print(f"Memuat {len(raw):,} baris dari {len(sources)} sumber")

    raw, dup_info = remove_duplicates(raw, id_col)
    feats = build_features(raw, dataset=dataset, ts_col=ts_col)

    numeric, categorical = feature_columns(dataset)
    n_before = len(feats)
    feats = feats.dropna(subset=numeric + [target])
    if len(feats) < n_before:
        print(f"Baris dengan fitur NaN dibuang: {n_before - len(feats):,}")
    feats[target] = feats[target].astype(int)

    (train, val, test), split_info = temporal_split(feats, ts_col, pcfg["split"], dataset)
    for name, part in (("train", train), ("val", val), ("test", test)):
        if len(part) == 0 or part[target].nunique() < 2:
            raise ValueError(f"Split '{name}' kosong atau hanya berisi satu kelas.")

    preprocessor = make_preprocessor(numeric, categorical)
    preprocessor.fit(train[numeric + categorical])  # HANYA data latih

    keep = numeric + categorical + [target, ts_col]
    os.makedirs(pcfg["processed_dir"], exist_ok=True)
    os.makedirs(pcfg["artifacts_dir"], exist_ok=True)
    paths = {name: save_frame(part[keep], os.path.join(pcfg["processed_dir"], name))
             for name, part in (("train", train), ("val", val), ("test", test))}
    joblib.dump(preprocessor, os.path.join(pcfg["artifacts_dir"], "preprocessor.joblib"))

    def stats(part):
        return {"rows": int(len(part)), "fraud": int(part[target].sum()),
                "fraud_rate": float(part[target].mean()),
                "start": str(part[ts_col].min()), "end": str(part[ts_col].max())}

    meta = {
        "dataset": dataset,
        "target": target,
        "timestamp_col": ts_col,
        "numeric_features": numeric,
        "categorical_features": categorical,
        "transformed_features": list(preprocessor.get_feature_names_out()),
        "sources": sources,
        "duplicates": dup_info,
        "split": split_info,
        "paths": paths,
        "stats": {"train": stats(train), "val": stats(val), "test": stats(test)},
    }
    with open(os.path.join(pcfg["artifacts_dir"], "feature_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    for name in ("train", "val", "test"):
        s = meta["stats"][name]
        print(f"{name:5s}: {s['rows']:>9,} baris | fraud {s['fraud']:>6,} "
              f"({s['fraud_rate']*100:.3f}%) | {s['start']} -> {s['end']}")
    return meta


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Preprocessing & feature engineering")
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args(argv)
    run(load_config(args.config))
    return 0


if __name__ == "__main__":
    sys.exit(main())
