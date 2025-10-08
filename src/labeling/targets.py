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

    horizon = 24  # ⏳ przewidywanie 24h do przodu

    # target = wzrost/spadek ceny w ciągu 24h
    df["future_price"] = df["price"].shift(-horizon)
    df["target"] = (df["future_price"] > df["price"]).astype(int)

    # usuń NaNy z końca
    df = df.dropna(subset=["future_price"]).reset_index(drop=True)

    out = processed / "dataset_24h.parquet"
    save_parquet(df, out)
    print(f"✅ Dataset zapisany → {out} (rows={len(df)})")

if __name__ == "__main__":
    main()
