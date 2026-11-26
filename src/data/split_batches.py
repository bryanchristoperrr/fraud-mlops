import os
import yaml
import pandas as pd


def load_config(config_path: str = "configs/config.yaml") -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def split_sparkov_monthly(config: dict) -> None:
    sparkov_cfg = config["datasets"]["sparkov"]
    train_path = sparkov_cfg["train_raw"]
    test_path = sparkov_cfg["test_raw"]
    batches_dir = sparkov_cfg["batches_dir"]
    ts_col = sparkov_cfg["timestamp_col"]
    target_col = sparkov_cfg["target_col"]

    if not (os.path.exists(train_path) and os.path.exists(test_path)):
        raise FileNotFoundError(
            f"Pastikan {train_path} dan {test_path} sudah diletakkan di data/raw/."
        )

    print("Membaca dan menggabungkan fraudTrain.csv serta fraudTest.csv...")
    df_train = pd.read_csv(train_path)
    df_test = pd.read_csv(test_path)
    df_full = pd.concat([df_train, df_test], ignore_index=True)

    # Hapus kolom index bawaan jika ada
    if "Unnamed: 0" in df_full.columns:
        df_full = df_full.drop(columns=["Unnamed: 0"])

    # Hitung statistik EDA global
    total_rows = len(df_full)
    fraud_count = df_full[target_col].sum()
    fraud_ratio = (fraud_count / total_rows) * 100
    print(f"Total transaksi : {total_rows:,}")
    print(f"Total fraud     : {fraud_count:,} ({fraud_ratio:.3f}%)")

    # Ekstrak periode bulanan YYYY-MM
    df_full[ts_col] = pd.to_datetime(df_full[ts_col])
    df_full["year_month"] = df_full[ts_col].dt.to_period("M").astype(str)

    os.makedirs(batches_dir, exist_ok=True)
    periods = sorted(df_full["year_month"].unique())

    for period in periods:
        batch_df = df_full[df_full["year_month"] == period].drop(columns=["year_month"])
        output_file = os.path.join(batches_dir, f"sparkov_{period}.csv")
        batch_df.to_csv(output_file, index=False)
        print(f"Tersimpan: {output_file} ({len(batch_df):,} baris)")


if __name__ == "__main__":
    cfg = load_config()
    split_sparkov_monthly(cfg)