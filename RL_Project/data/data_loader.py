import yfinance as yf
import pandas as pd
from utils.indicators import add_indicators

def load_data(stock_symbol):
    
    df_raw = yf.download(stock_symbol, start="2010-01-01", end="2024-01-01")
    df_raw = add_indicators(df_raw)

    df_features = df_raw[['Open', 'High', 'Low', 'Close', 'Volume', 'SMA12', 'RSI3', 'OBV1']].copy()

    # Split first, normalize using train stats only
    split_idx = int(len(df_features) * 0.8)
    train_df = df_features.iloc[:split_idx]
    eval_df = df_features.iloc[split_idx:]

    train_min = train_df.min()
    train_max = train_df.max()

    def normalize(df):
        return (df - train_min) / (train_max - train_min + 1e-9)

    train_df = normalize(train_df)
    eval_df = normalize(eval_df)

    return train_df, eval_df
