from __future__ import annotations
import pandas as pd, yaml
from pathlib import Path
from src.common.utils import save_parquet

CFG = Path("configs/data.yaml")

def main():
    with open(CFG, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    processed = Path(cfg["paths"]["processed"])

    # load advanced features
    df = pd.read_parquet(processed / "features_advanced.parquet")

    horizon = 6  # 6h do przodu

    # target = wzrost/spadek ceny w ciągu 6h
    df["future_price"] = df["price"].shift(-horizon)
    df["target"] = (df["future_price"] > df["price"]).astype(int)

    # usuń NaNy z końca
    df = df.dropna(subset=["future_price"]).reset_index(drop=True)

    out = processed / "dataset_6h_advanced.parquet"
    save_parquet(df, out)
    print(f"✅ Advanced dataset zapisany → {out} (rows={len(df)})")

if __name__ == "__main__":
    main()
