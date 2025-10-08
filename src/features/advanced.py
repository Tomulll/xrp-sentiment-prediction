from __future__ import annotations
import pandas as pd, yaml
from pathlib import Path
from src.common.utils import save_parquet

CFG = Path("configs/data.yaml")

def add_lagged_features(df: pd.DataFrame, cols: list[str], lags: list[int]) -> pd.DataFrame:
    for col in cols:
        if col in df.columns:   # ✅ sprawdzamy czy istnieje
            for lag in lags:
                df[f"{col}_lag{lag}"] = df[col].shift(lag)
    return df

def add_rolling_features(df: pd.DataFrame, cols: list[str], windows: list[int]) -> pd.DataFrame:
    for col in cols:
        if col in df.columns:   # ✅ sprawdzamy czy istnieje
            for w in windows:
                df[f"{col}_roll{w}_mean"] = df[col].rolling(window=w).mean()
                df[f"{col}_roll{w}_std"] = df[col].rolling(window=w).std()
    return df

def main():
    with open(CFG, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    processed = Path(cfg["paths"]["processed"])
    df = pd.read_parquet(processed / "features.parquet")

    # --- Lag features ---
    df = add_lagged_features(df, ["price", "rsi", "compound"], lags=[1, 3, 6, 12])

    # --- Rolling windows ---
    df = add_rolling_features(df, ["price", "rsi", "compound"], windows=[6, 12, 24])

    df = df.dropna().reset_index(drop=True)

    out = processed / "features_advanced.parquet"
    save_parquet(df, out)
    print(f"✅ Advanced features zapisane → {out} (rows={len(df)})")

if __name__ == "__main__":
    main()
