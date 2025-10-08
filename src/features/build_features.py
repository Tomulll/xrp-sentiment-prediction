from __future__ import annotations
import pandas as pd, yaml
from pathlib import Path
from src.common.utils import save_parquet

CFG = Path("configs/data.yaml")

def main():
    with open(CFG, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    processed = Path(cfg["paths"]["processed"])

    # load technicals + reddit sentiment
    df_tech = pd.read_parquet(processed / "technicals.parquet")
    df_sent = pd.read_parquet(processed / "reddit_sentiment.parquet")

    # merge on timestamp
    df = pd.merge_asof(
        df_tech.sort_values("timestamp"),
        df_sent.sort_values("timestamp"),
        on="timestamp",
        direction="nearest",
        tolerance=pd.Timedelta(cfg["time"]["resample_rule"])
    )

    # fill missing sentiment with 0
    for col in ["compound", "pos", "neu", "neg"]:
        if col in df.columns:
            df[col] = df[col].fillna(0)

    out = processed / "features.parquet"
    save_parquet(df, out)
    print(f"✅ Features zapisane → {out} (rows={len(df)})")

if __name__ == "__main__":
    main()
