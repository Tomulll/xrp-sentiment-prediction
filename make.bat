@echo off
REM Simple Windows replacement for Makefile

IF "%1"=="setup" (
    python -m venv .venv
    call .venv\Scripts\activate
    python -m pip install --upgrade pip
    pip install -r requirements.txt
    echo ✅ Environment ready. Activate with: call .venv\Scripts\activate
) ELSE IF "%1"=="data" (
    python -m src.data.yahoo
    python -m src.data.reddit
    python -m src.data.align
) ELSE IF "%1"=="features" (
    python -m src.features.technicals
    python -m src.features.sentiment
) ELSE IF "%1"=="train" (
    python -m src.labeling.targets
    python -m src.models.train_cls
    python -m src.models.train_reg
    python -m src.models.evaluate
) ELSE IF "%1"=="backtest" (
    python -m src.backtest.simple_strategy
) ELSE IF "%1"=="app" (
    streamlit run app\streamlit_app.py
) ELSE (
    echo Usage: make ^<setup^|data^|features^|train^|backtest^|app^>
)