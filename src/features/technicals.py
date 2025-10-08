from __future__ import annotations
import pandas as pd, yaml
import numpy as np
from pathlib import Path
from src.common.utils import save_parquet

CFG = Path("configs/data.yaml")

def compute_technicals(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # log return
    df["log_return"] = (df["price"] / df["price"].shift(1)).apply(lambda x: pd.NA if x <= 0 else np.log(x))

    # SMA (simple moving average)
    df["sma_10"] = df["price"].rolling(10).mean()
    df["sma_24"] = df["price"].rolling(24).mean()
    df["sma_72"] = df["price"].rolling(72).mean()

    # EMA (exponential moving average)
    df["ema_10"] = df["price"].ewm(span=10, adjust=False).mean()
    df["ema_24"] = df["price"].ewm(span=24, adjust=False).mean()

    # Volatility (rolling std dev)
    df["volatility_24h"] = df["log_return"].rolling(24).std()

    # RSI (Relative Strength Index)
    delta = df["price"].diff()
    gain = (delta.where(delta > 0, 0)).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    rs = gain / loss
    df["rsi_14"] = 100 - (100 / (1 + rs))

    # MACD (12 EMA - 26 EMA, plus 9 EMA signal line)
    ema12 = df["price"].ewm(span=12, adjust=False).mean()
    ema26 = df["price"].ewm(span=26, adjust=False).mean()
    df["macd"] = ema12 - ema26
    df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()

    return df

def main():
    with open(CFG, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    interim = Path(cfg["paths"]["interim"])
    processed = Path(cfg["paths"]["processed"])

    # load aligned data
    df = pd.read_parquet(interim / "aligned.parquet")

    # compute features
    df_feat = compute_technicals(df)

    # save
    out = processed / "technicals.parquet"
    save_parquet(df_feat, out)
    print(f"✅ Technicals zapisane → {out} (rows={len(df_feat)})")

if __name__ == "__main__":
    main()
