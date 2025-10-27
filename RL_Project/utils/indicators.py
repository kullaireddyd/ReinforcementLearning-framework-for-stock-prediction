import numpy as np
import pandas as pd

def add_indicators(df):
    """
    Adds SMA12, RSI3 and OBV1 indicators (vectorized, robust to NaNs/zeros).
    """
    df = df.copy()

    # Treat zero Close as missing price, forward/back fill to avoid spurious zeros
    df['Close'] = df['Close'].replace(0, np.nan).ffill().bfill()
    # Ensure Volume has numeric values
    df['Volume'] = df['Volume'].fillna(0)

    # SMA12
    df['SMA12'] = df['Close'].rolling(window=12, min_periods=1).mean()

    # RSI3 (using simple rolling averages of gains/losses)
    delta = df['Close'].diff()
    gain = delta.clip(lower=0).rolling(window=3, min_periods=1).mean()
    loss = -delta.clip(upper=0).rolling(window=3, min_periods=1).mean()
    rs = gain / (loss + 1e-8)
    df['RSI3'] = 100 - (100 / (1 + rs))

    # OBV1 (vectorized): add volume when price up, subtract when down
    price_diff_sign = np.sign(df['Close'].diff()).fillna(0)  # 1, -1, or 0
    df['OBV1'] = (price_diff_sign * df['Volume']).cumsum().astype(int)

    return df
