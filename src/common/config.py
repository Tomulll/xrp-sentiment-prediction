from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

class AppSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")
    COINGECKO_API_KEY: str | None = None
    REDDIT_CLIENT_ID: str | None = None
    REDDIT_CLIENT_SECRET: str | None = None
    REDDIT_USER_AGENT: str = "xrp-sentiment-prediction/0.1"

    RAW_DIR: Path = Path("data/raw")
    INTERIM_DIR: Path = Path("data/interim")
    PROCESSED_DIR: Path = Path("data/processed")

settings = AppSettings()