"""Data loading helpers (yfinance)."""
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import yfinance as yf

# Display name -> Yahoo Finance symbol, per market
PRESET_TICKERS_BY_MARKET = {
    "IN": {
        "Nifty 50 (^NSEI)": "^NSEI",
        "Bank Nifty (^NSEBANK)": "^NSEBANK",
        "Sensex (^BSESN)": "^BSESN",
        "Reliance (RELIANCE.NS)": "RELIANCE.NS",
        "TCS (TCS.NS)": "TCS.NS",
        "HDFC Bank (HDFCBANK.NS)": "HDFCBANK.NS",
        "Infosys (INFY.NS)": "INFY.NS",
        "ICICI Bank (ICICIBANK.NS)": "ICICIBANK.NS",
        "SBI (SBIN.NS)": "SBIN.NS",
        "ITC (ITC.NS)": "ITC.NS",
        "Custom...": None,
    },
    "US": {
        "S&P 500 (^GSPC)": "^GSPC",
        "Nasdaq Composite (^IXIC)": "^IXIC",
        "SPY (S&P 500 ETF)": "SPY",
        "Apple (AAPL)": "AAPL",
        "Microsoft (MSFT)": "MSFT",
        "NVIDIA (NVDA)": "NVDA",
        "Tesla (TSLA)": "TSLA",
        "Custom...": None,
    },
}

TIMEFRAMES = {"10 Years": "10y", "15 Years": "15y"}


def _recent_sessions(symbol: str) -> pd.DataFrame | None:
    """Daily OHLCV rebuilt from the last few days of 5-minute bars, plus a `complete` flag per session.

    Yahoo's daily endpoint can lag a day for some exchanges while intraday data is current, so this is the
    ground truth for the newest sessions. A session is complete only when it is in the past, or it is today,
    the last bar is in the closing hours and nothing has traded for >10 minutes.
    """
    try:
        h = yf.Ticker(symbol).history(period="5d", interval="5m", auto_adjust=False)
    except Exception:
        return None
    if h is None or h.empty:
        return None
    tz = h.index.tz
    h.index = h.index.tz_localize(None) if tz is None else h.index.tz_convert(tz).tz_localize(None)
    now_local = datetime.now(tz).replace(tzinfo=None) if tz is not None else datetime.now()
    rows = {}
    for day, g in h.groupby(h.index.normalize()):
        last_end = g.index[-1] + timedelta(minutes=5)
        complete = day.date() < now_local.date() or (last_end.hour >= 15 and (now_local - last_end) > timedelta(minutes=10))
        rows[day] = {"Open": g["Open"].iloc[0], "High": g["High"].max(), "Low": g["Low"].min(), "Close": g["Close"].iloc[-1],
                     "Volume": g["Volume"].sum(), "complete": complete}
    return pd.DataFrame.from_dict(rows, orient="index")


def finalize_daily(df: pd.DataFrame, symbol: str, col: str | None = None) -> pd.DataFrame:
    """Append completed sessions Yahoo's daily feed has not published yet; drop sessions still in progress.

    `col` set -> `df` is a wide frame of closes and only that column is touched.
    """
    sess = _recent_sessions(symbol)
    if sess is None or sess.empty:
        return df
    df = df.copy()
    for day, r in sess.iterrows():
        if r["complete"] and (day not in df.index or (col is not None and pd.isna(df.loc[day, col]))):
            if col is None:
                df.loc[day, ["Open", "High", "Low", "Close", "Volume"]] = [r["Open"], r["High"], r["Low"], r["Close"], r["Volume"]]
            else:
                df.loc[day, col] = r["Close"]
        elif not r["complete"] and day in df.index:
            if col is None:
                df = df.drop(index=day)
            else:
                df.loc[day, col] = np.nan
    return df.sort_index()


def fetch_cues(symbols: list[str]) -> pd.DataFrame:
    """Daily closes of the cross-market series used as model inputs (one column per symbol), up to date."""
    df = yf.download(symbols, period="max", interval="1d", auto_adjust=True, progress=False)
    close = df["Close"] if isinstance(df.columns, pd.MultiIndex) else df
    close.index = pd.to_datetime(close.index).tz_localize(None)
    for sym in close.columns:
        close = finalize_daily(close, sym, col=sym)
    return close


def normalize_ticker(raw: str, market: str = "IN") -> str:
    """Upper-case the symbol; plain NSE names default to the .NS suffix (India only)."""
    t = raw.strip().upper()
    if market == "IN" and t and not t.startswith("^") and "." not in t:
        t += ".NS"
    return t


def fetch_history(ticker: str, period: str) -> pd.DataFrame:
    """Download daily OHLCV data. Raises ValueError if nothing usable is returned."""
    df = yf.download(
        ticker, period=period, interval="1d", auto_adjust=True, progress=False
    )
    if df is None or df.empty:
        raise ValueError(f"No data returned for '{ticker}'. Check the symbol.")

    # Newer yfinance versions return MultiIndex columns even for one ticker.
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"])
    df.index = pd.to_datetime(df.index).tz_localize(None)
    return finalize_daily(df, ticker)
