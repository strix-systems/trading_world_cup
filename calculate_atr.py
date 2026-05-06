import numpy as np
import pandas as pd


def calculate_atr(ohlc: pd.DataFrame, period: int = 200) -> pd.Series:
    """Calculate ATR using SMA smoothing"""
    
    tr = calculate_true_range(ohlc)
    atr = tr.rolling(window=period, min_periods=period).mean()
    
    return atr


def calculate_true_range(data: pd.DataFrame) -> pd.Series:
    high = data['high'].values
    low = data['low'].values
    close = data['close'].values
    
    # Calculate components
    high_low = high - low
    high_close = np.abs(high[1:] - close[:-1])
    low_close = np.abs(low[1:] - close[:-1])
    
    # Pad first element (no previous close for first bar)
    high_close = np.concatenate([[high_low[0]], high_close])
    low_close = np.concatenate([[high_low[0]], low_close])
    
    # True range is max of the three
    true_range = np.maximum(high_low, np.maximum(high_close, low_close))
    
    return pd.Series(true_range, index=data.index, name='true_range')
