import pandas as pd
import joblib
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from sklearn.preprocessing import StandardScaler

def main():
    # Ścieżki
    data_path = Path("data/processed/dataset_6h_advanced.parquet")
    model_path = Path("models/xgboost.pkl")

    reports_dir = Path("reports")
    reports_dir.mkdir(exist_ok=True)

    print("📊 Backtest strategii inwestycyjnej")

    # Wczytaj dane i model
    df = pd.read_parquet(data_path)
    model = joblib.load(model_path)

    # Przygotowanie danych
    y = df["target"]
    X = df.drop(columns=["target", "future_price", "return_24h", "timestamp"], errors="ignore")
    X = X.select_dtypes(include=["number"])
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Predykcje modelu
    y_pred = model.predict(X_scaled)
    df["prediction"] = y_pred

    # Symulacja prostego tradingu
    df["return"] = df["price"].pct_change()
    df["strategy_return"] = df["return"] * df["prediction"].shift(1)
    df["cum_strategy"] = (1 + df["strategy_return"]).cumprod()
    df["cum_buy_hold"] = (1 + df["return"]).cumprod()

    # Sharpe ratio (dla ciekawości)
    sharpe = (df["strategy_return"].mean() / df["strategy_return"].std()) * np.sqrt(365 * 4)  # 4 interwały 6h/dzień

    # Wykres
    plt.figure(figsize=(10,6))
    plt.plot(df["cum_strategy"], label="Strategia ML")
    plt.plot(df["cum_buy_hold"], label="Buy & Hold", alpha=0.7)
    plt.legend()
    plt.title(f"Wyniki strategii ML vs Buy & Hold\nSharpe ratio: {sharpe:.2f}")
    plt.tight_layout()
    out_path = reports_dir / "backtest_results.png"
    plt.savefig(out_path)
    plt.close()

    # Wynik końcowy
    final_ml = df["cum_strategy"].iloc[-1]
    final_hold = df["cum_buy_hold"].iloc[-1]

    print(f"✅ Backtest zapisany → {out_path}")
    print(f"📈 Końcowa wartość portfela ML: {final_ml:.2f}x")
    print(f"📉 Buy & Hold: {final_hold:.2f}x")
    print(f"💡 Sharpe ratio: {sharpe:.2f}")

if __name__ == "__main__":
    main()
