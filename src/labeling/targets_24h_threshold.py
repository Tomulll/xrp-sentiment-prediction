from __future__ import annotations
import pandas as pd, yaml
from pathlib import Path
from src.common.utils import save_parquet

CFG = Path("configs/data.yaml")

def main():
    with open(CFG, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    processed = Path(cfg["paths"]["processed"])

    # load features (advanced)
    df = pd.read_parquet(processed / "features_advanced.parquet")

    horizon = 24   # 24h do przodu
    threshold = 0.01  # ±1% zmiany

    # przyszła cena
    df["future_price"] = df["price"].shift(-horizon)

    # procentowa zmiana
    df["return_24h"] = (df["future_price"] - df["price"]) / df["price"]

    # target z progiem
    def classify_change(r):
        if r > threshold:
            return 1   # wzrost
        elif r < -threshold:
            return 0   # spadek
        else:
            return -1  # neutral

    df["target"] = df["return_24h"].apply(classify_change)

    # usuń neutralne (target = -1)
    df = df[df["target"] != -1]

    # drop NaNy z końca
    df = df.dropna(subset=["future_price"]).reset_index(drop=True)

    out = processed / "dataset_24h_thresh.parquet"
    save_parquet(df, out)
    print(f"✅ Threshold dataset zapisany → {out} (rows={len(df)})")

if __name__ == "__main__":
    main()
