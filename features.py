"""Technical indicators and feature/target construction (pure pandas)."""
import numpy as np
import pandas as pd

# Scale-free features only (ratios/oscillators), so the model is not fed raw price levels.
FEATURE_COLS = [
    "Return", "Volume_Change", "SMA_Ratio", "Close_SMA20", "RSI",
    "MACD_Hist_Pct", "BB_Pos", "BB_Width", "Return_5d", "Volatility_10d",
]


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Add indicators. Every value at row t uses data up to and including day t only."""
    out = df.copy()
    close = out["Close"]

    out["Return"] = close.pct_change()
    out["Volume_Change"] = out["Volume"].pct_change().replace([np.inf, -np.inf], np.nan)

    # Simple moving averages
    out["SMA_20"] = close.rolling(20).mean()
    out["SMA_50"] = close.rolling(50).mean()

    # RSI(14) with Wilder's smoothing
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    rsi = 100 - 100 / (1 + gain / loss.replace(0, np.nan))
    out["RSI"] = rsi.where(~((loss == 0) & gain.notna()), 100.0)  # no losses -> RSI 100

    # MACD (12, 26, 9)
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    out["MACD"] = ema12 - ema26
    out["MACD_Signal"] = out["MACD"].ewm(span=9, adjust=False).mean()
    out["MACD_Hist"] = out["MACD"] - out["MACD_Signal"]

    # Bollinger Bands (20, 2 std)
    std20 = close.rolling(20).std()
    out["BB_Mid"] = out["SMA_20"]
    out["BB_Upper"] = out["SMA_20"] + 2 * std20
    out["BB_Lower"] = out["SMA_20"] - 2 * std20

    # Scale-free model features
    out["SMA_Ratio"] = out["SMA_20"] / out["SMA_50"] - 1
    out["Close_SMA20"] = close / out["SMA_20"] - 1
    out["MACD_Hist_Pct"] = out["MACD_Hist"] / close
    band = (out["BB_Upper"] - out["BB_Lower"]).replace(0, np.nan)
    out["BB_Pos"] = (close - out["BB_Lower"]) / band
    out["BB_Width"] = band / out["SMA_20"]
    out["Return_5d"] = close.pct_change(5)
    out["Volatility_10d"] = out["Return"].rolling(10).std()
    return out


def add_target(df: pd.DataFrame) -> pd.DataFrame:
    """Label each day t with whether close(t+1) > close(t). The final row stays NaN (unknown)."""
    out = df.copy()
    out["Next_Return"] = out["Close"].pct_change().shift(-1)
    out["Target"] = (out["Next_Return"] > 0).astype(float).where(out["Next_Return"].notna())
    return out


def build_dataset(raw: pd.DataFrame) -> pd.DataFrame:
    """Indicators + target, with warm-up rows (NaN features) removed."""
    return add_target(add_indicators(raw)).dropna(subset=FEATURE_COLS)
