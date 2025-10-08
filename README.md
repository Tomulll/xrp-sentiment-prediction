# 🪙 XRP Sentiment Prediction — Machine Learning Trading Strategy

This project combines **machine learning, financial data analysis, and sentiment analysis** to predict XRP (Ripple) price movements based on market and Reddit data.  
It demonstrates the full **end-to-end ML pipeline** — from raw data collection to backtesting an investment strategy.

---

## 🚀 Project Overview

The goal of this project is to predict whether the XRP price will increase or decrease in the next time window using:
- **Technical indicators** (RSI, MACD, moving averages, etc.)
- **Reddit sentiment analysis**
- **Machine learning models** (Logistic Regression, Random Forest, XGBoost)

The final model (XGBoost) is evaluated through a **backtesting simulation**, comparing a machine-learning-based trading strategy against a simple **Buy & Hold** approach.

---

## 🧩 Project Structure
xrp-sentiment-prediction/
│
├── data/
│ ├── raw/ # Raw Yahoo Finance & Reddit data
│ ├── processed/ # Cleaned & feature-engineered datasets
│
├── src/
│ ├── data/ # Data fetching & alignment
│ │ ├── yahoo.py
│ │ ├── reddit.py
│ │ └── align.py
│ │
│ ├── features/ # Feature engineering (technical & sentiment)
│ │ ├── technicals.py
│ │ └── advanced.py
│ │
│ ├── labeling/ # Target creation for prediction horizon
│ │ └── targets_6h.py
│ │
│ ├── models/ # Model training and explainability
│ │ ├── train_cls.py
│ │ ├── train_xgb.py
│ │ └── explain.py
│ │
│ └── evaluation/ # Performance analysis and backtesting
│ └── backtest.py
│
├── reports/ # Model explainability and backtest plots
├── models/ # Saved ML models (.pkl)
├── .env # API keys (Reddit, Yahoo)
└── README.md

---

## ⚙️ Technologies & Tools

| Category | Tools / Libraries |
|-----------|------------------|
| **Language** | Python 3.12 |
| **Data** | Yahoo Finance API, Reddit API (PRAW) |
| **Data Processing** | pandas, numpy, scikit-learn |
| **Visualization** | matplotlib, seaborn |
| **Modeling** | XGBoost, Random Forest, Logistic Regression |
| **Explainability** | SHAP, feature importance |
| **Backtesting** | Custom simulation using historical price data |

---

## 📈 Model Performance

| Model | Accuracy | ROC AUC | Notes |
|--------|-----------|----------|-------|
| Logistic Regression | ~0.51 | 0.53 | Baseline |
| Random Forest | ~0.52 | 0.54 | Slightly improved |
| **XGBoost (tuned)** | **~0.52** | **0.54** | Best generalization & interpretability |

---

## 💰 Backtest Results

| Strategy | Portfolio Growth | Sharpe Ratio |
|-----------|------------------|---------------|
| **ML-based Strategy** | **10.53×** | **0.77** |
| Buy & Hold | 5.96× | 0.43 |

✅ The machine learning strategy outperformed Buy & Hold both in total returns and in risk-adjusted performance (Sharpe ratio).

---

## 🔍 Explainability

Feature importance and SHAP analysis revealed that:
- **RSI**, **price momentum**, and **sentiment polarity** were key predictors.
- Market sentiment features improved model stability compared to purely technical ones.

![Feature Importance](reports/feature_importance_xgboost.png)

---

## 🧠 Key Learnings

- Building a complete ML trading pipeline from scratch — including data engineering, feature extraction, and modeling.
- Integrating financial data with NLP-based sentiment features.
- Applying SHAP explainability to interpret model behavior.
- Designing and evaluating an algorithmic trading strategy through backtesting.

---

## 🔮 Future Improvements

- Integrate **real-time inference** for live predictions.
- Add **hyperparameter optimization** with Optuna.
- Explore **deep learning** models (LSTM / Transformer) for time series.
- Expand sentiment sources (Twitter, news APIs).

---

## 👨‍💻 Author

**Tomasz Mulka**  
Implementation Consultant | Aspiring AI Engineer  
📍 Wrocław, Poland  
🔗 [LinkedIn](https://www.linkedin.com/in/tomasz-mulka/) • [GitHub](https://github.com/)  

---
# Clone the repository
git clone https://github.com/<your_username>/xrp-sentiment-prediction.git
cd xrp-sentiment-prediction

# Create virtual environment
python -m venv .venv
.venv\Scripts\activate    # (Windows)

# Install dependencies
pip install -r requirements.txt

# Example workflow
python -m src.data.yahoo
python -m src.data.reddit
python -m src.data.align
python -m src.features.technicals
python -m src.features.advanced
python -m src.labeling.targets_6h
python -m src.models.train_xgb
python -m src.evaluation.backtest


⭐ *If you find this project interesting, feel free to fork, star, or reach out for collaboration!*
