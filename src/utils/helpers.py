import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

def setup_plotting():
    """Konfiguracja wykresów"""
    plt.style.use('default')
    sns.set_palette("husl")
    plt.rcParams['figure.figsize'] = (15, 10)
    plt.rcParams['font.size'] = 12

def print_data_info(df, title="Dataset Info"):
    """Wyświetl informacje o datasecie"""
    print(f"\n{'='*50}")
    print(f"📊 {title}")
    print(f"{'='*50}")
    print(f"Shape: {df.shape}")
    print(f"Memory usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
    print(f"\nMissing values:")
    missing = df.isnull().sum()
    if missing.sum() > 0:
        print(missing[missing > 0])
    else:
        print("No missing values ✅")
    
    print(f"\nData types:")
    print(df.dtypes)
    
    if len(df) > 0:
        print(f"\nFirst few rows:")
        print(df.head(3))

def plot_price_and_sentiment(price_df, sentiment_df=None, days_to_plot=30):
    """Wykres cen XRP i sentiment z Reddit"""
    setup_plotting()
    
    # Filtruj do ostatnich X dni
    end_date = price_df['timestamp'].max()
    start_date = end_date - pd.Timedelta(days=days_to_plot)
    price_recent = price_df[price_df['timestamp'] >= start_date].copy()
    
    if sentiment_df is not None:
        sentiment_recent = sentiment_df[sentiment_df['timestamp'] >= start_date].copy()
    
    # Utwórz subplot
    fig, axes = plt.subplots(3, 1, figsize=(15, 12), sharex=True)
    
    # 1. Cena XRP
    axes[0].plot(price_recent['timestamp'], price_recent['close'], 
                 label='XRP Price (USD)', linewidth=2, color='#1f77b4')
    axes[0].set_title(f"XRP Price - Last {days_to_plot} Days", fontsize=16, fontweight='bold')
    axes[0].set_ylabel('Price (USD)', fontsize=12)
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # 2. Volume
    axes[1].fill_between(price_recent['timestamp'], price_recent['volume'], 
                        alpha=0.7, color='orange', label='Volume')
    axes[1].set_title("Trading Volume", fontsize=16, fontweight='bold')
    axes[1].set_ylabel('Volume', fontsize=12)
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    # 3. Reddit Sentiment (jeśli dostępny)
    if sentiment_df is not None and len(sentiment_recent) > 0:
        axes[2].plot(sentiment_recent['timestamp'], sentiment_recent['title_vader_compound_mean'], 
                    label='Reddit Sentiment (VADER)', linewidth=2, color='green')
        axes[2].axhline(y=0, color='black', linestyle='--', alpha=0.5)
        axes[2].fill_between(sentiment_recent['timestamp'], 
                           sentiment_recent['title_vader_compound_mean'],
                           0, alpha=0.3, color='green')
        axes[2].set_title("Reddit Sentiment Analysis", fontsize=16, fontweight='bold')
        axes[2].set_ylabel('Sentiment Score', fontsize=12)
        axes[2].set_ylim(-1, 1)
        axes[2].legend()
        axes[2].grid(True, alpha=0.3)
    else:
        axes[2].text(0.5, 0.5, 'No sentiment data available', 
                    transform=axes[2].transAxes, ha='center', va='center',
                    fontsize=14, style='italic')
        axes[2].set_title("Reddit Sentiment Analysis", fontsize=16, fontweight='bold')
    
    axes[2].set_xlabel('Date', fontsize=12)
    plt.tight_layout()
    plt.show()

def analyze_reddit_sentiment_stats(reddit_df):
    """Analizuj statystyki sentiment z Reddit"""
    if reddit_df is None or len(reddit_df) == 0:
        print("❌ Brak danych Reddit do analizy")
        return
    
    print(f"\n📱 REDDIT SENTIMENT ANALYSIS")
    print(f"={'='*50}")
    print(f"Total posts analyzed: {len(reddit_df):,}")
    print(f"Date range: {reddit_df['timestamp'].min()} to {reddit_df['timestamp'].max()}")
    
    # Sentiment statistics
    print(f"\n📊 Sentiment Statistics:")
    print(f"Average title sentiment (VADER): {reddit_df['title_vader_compound'].mean():.3f}")
    print(f"Average content sentiment (VADER): {reddit_df['content_vader_compound'].mean():.3f}")
    print(f"Average title sentiment (TextBlob): {reddit_df['title_textblob_polarity'].mean():.3f}")
    
    # Positive/Negative breakdown
    positive_posts = (reddit_df['title_vader_compound'] > 0.05).sum()
    negative_posts = (reddit_df['title_vader_compound'] < -0.05).sum()
    neutral_posts = len(reddit_df) - positive_posts - negative_posts
    
    print(f"\n📈 Sentiment Breakdown:")
    print(f"Positive posts: {positive_posts} ({positive_posts/len(reddit_df)*100:.1f}%)")
    print(f"Negative posts: {negative_posts} ({negative_posts/len(reddit_df)*100:.1f}%)")
    print(f"Neutral posts: {neutral_posts} ({neutral_posts/len(reddit_df)*100:.1f}%)")
    
    # Engagement stats
    print(f"\n💬 Engagement Statistics:")
    print(f"Average score: {reddit_df['score'].mean():.1f}")
    print(f"Average comments: {reddit_df['num_comments'].mean():.1f}")
    print(f"Average upvote ratio: {reddit_df['upvote_ratio'].mean():.3f}")
    
    # Top posts by sentiment
    print(f"\n🔝 Most Positive Posts:")
    top_positive = reddit_df.nlargest(3, 'title_vader_compound')[['title', 'title_vader_compound', 'score']]
    for i, row in top_positive.iterrows():
        print(f"   {row['title_vader_compound']:.3f} | Score: {row['score']} | {row['title'][:60]}...")
    
    print(f"\n🔻 Most Negative Posts:")
    top_negative = reddit_df.nsmallest(3, 'title_vader_compound')[['title', 'title_vader_compound', 'score']]
    for i, row in top_negative.iterrows():
        print(f"   {row['title_vader_compound']:.3f} | Score: {row['score']} | {row['title'][:60]}...")