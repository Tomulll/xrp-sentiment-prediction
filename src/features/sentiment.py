from __future__ import annotations
import pandas as pd, yaml
from pathlib import Path
from nltk.sentiment.vader import SentimentIntensityAnalyzer
import nltk
from src.common.utils import save_parquet

CFG = Path("configs/data.yaml")

def main():
    with open(CFG, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    raw = Path(cfg["paths"]["raw"])
    processed = Path(cfg["paths"]["processed"])

    # ensure vader lexicon is available
    try:
        nltk.data.find("sentiment/vader_lexicon.zip")
    except LookupError:
        nltk.download("vader_lexicon")

    sia = SentimentIntensityAnalyzer()

    # load reddit data
    df = pd.read_parquet(raw / "reddit.parquet")
    df["timestamp"] = pd.to_datetime(df["created_utc"], utc=True)

    # compute sentiment for each post title + selftext
    def analyze_text(row):
        text = str(row.get("title", "")) + " " + str(row.get("selftext", ""))
        return sia.polarity_scores(text)

    sentiment_scores = df.apply(analyze_text, axis=1, result_type="expand")
    df = pd.concat([df, sentiment_scores], axis=1)

    # aggregate to hourly
    rule = cfg["time"]["resample_rule"]
    df_hourly = (
        df.set_index("timestamp")
          .resample(rule)
          .agg({
              "compound": "mean",
              "pos": "mean",
              "neu": "mean",
              "neg": "mean"
          })
          .reset_index()
    )

    out = processed / "reddit_sentiment.parquet"
    save_parquet(df_hourly, out)
    print(f"✅ Reddit sentiment zapisane → {out} (rows={len(df_hourly)})")

if __name__ == "__main__":
    main()
