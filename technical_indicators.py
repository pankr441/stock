"""Indicator calculations (pure pandas/numpy, causal: row t only uses data up to t)."""
import numpy as np
import pandas as pd

from config import IndicatorConfig


def _has_volume(df: pd.DataFrame) -> bool:
    vol = df["Volume"].fillna(0)
    return bool(vol.sum() > 0 and (vol > 0).mean() > 0.5)


def ema(s: pd.Series, period: int) -> pd.Series:
    return s.ewm(span=period, adjust=False, min_periods=period).mean()


def rsi(close: pd.Series, period: int) -> pd.Series:
    """Wilder's RSI."""
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    out = 100 - 100 / (1 + gain / loss.replace(0, np.nan))
    return out.where(~((loss == 0) & gain.notna()), 100.0)


def atr(df: pd.DataFrame, period: int) -> pd.Series:
    prev = df["Close"].shift(1)
    tr = pd.concat([df["High"] - df["Low"], (df["High"] - prev).abs(), (df["Low"] - prev).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()


def vwap(df: pd.DataFrame, has_volume: bool) -> pd.Series:
    """Session-anchored VWAP. Without volume it degrades to the session average typical price."""
    tp = (df["High"] + df["Low"] + df["Close"]) / 3
    w = df["Volume"].fillna(0) if has_volume else pd.Series(1.0, index=df.index)
    day = df.index.normalize()
    cum_pv = (tp * w).groupby(day).cumsum()
    cum_v = w.groupby(day).cumsum()
    return cum_pv / cum_v.replace(0, np.nan)


def compute_indicators(df: pd.DataFrame, cfg: IndicatorConfig) -> pd.DataFrame:
    """Return a copy of df with indicator columns. `df.attrs` records whether volume was real."""
    out = df.copy()
    close = out["Close"]
    has_vol = _has_volume(out)
    out.attrs["has_volume"] = has_vol

    for p in cfg.ema_periods:
        out[f"ema_{p}"] = ema(close, p)
    out["rsi"] = rsi(close, cfg.rsi_period)
    out["atr"] = atr(out, cfg.atr_period)
    out["vwap"] = vwap(out, has_vol)

    macd = ema(close, cfg.macd_fast) - ema(close, cfg.macd_slow)
    out["macd"] = macd
    out["macd_signal"] = macd.ewm(span=cfg.macd_signal, adjust=False, min_periods=cfg.macd_signal).mean()
    out["macd_hist"] = out["macd"] - out["macd_signal"]

    mid = close.rolling(cfg.bb_period).mean()
    std = close.rolling(cfg.bb_period).std()
    out["bb_mid"], out["bb_upper"], out["bb_lower"] = mid, mid + cfg.bb_std * std, mid - cfg.bb_std * std
    band = (out["bb_upper"] - out["bb_lower"]).replace(0, np.nan)
    out["bb_pct"] = (close - out["bb_lower"]) / band
    out["bb_width"] = band / mid

    if has_vol:
        out["vol_ma"] = out["Volume"].rolling(cfg.volume_ma_period).mean()
        out["rel_vol"] = out["Volume"] / out["vol_ma"].replace(0, np.nan)
    else:
        out["vol_ma"] = np.nan
        out["rel_vol"] = np.nan
    return out


def indicator_summary(df: pd.DataFrame, cfg: IndicatorConfig, rsi_ob: float = 75, rsi_os: float = 25) -> pd.DataFrame:
    """Latest value and bullish/bearish reading for each indicator (table for the dashboard)."""
    r = df.iloc[-1]
    prev = df.iloc[-2] if len(df) > 1 else r
    p = cfg.ema_periods
    rows = []

    def add(name, value, bias, note):
        rows.append({"Indicator": name, "Value": value, "Signal": bias, "Reading": note})

    def side(cond_bull, cond_bear):
        return "Bullish" if cond_bull else "Bearish" if cond_bear else "Neutral"

    if len(p) >= 2:
        a, b = r[f"ema_{p[0]}"], r[f"ema_{p[1]}"]
        add(f"EMA {p[0]} / {p[1]}", f"{a:,.1f} / {b:,.1f}", side(a > b, a < b),
            f"EMA{p[0]} {'above' if a > b else 'below'} EMA{p[1]}")
    if len(p) >= 3:
        b, c = r[f"ema_{p[1]}"], r[f"ema_{p[2]}"]
        add(f"EMA {p[1]} / {p[2]}", f"{b:,.1f} / {c:,.1f}", side(b > c, b < c),
            "Medium-term trend " + ("up" if b > c else "down"))
    v = r["rsi"]
    add(f"RSI ({cfg.rsi_period})", f"{v:.1f}", side(50 < v < rsi_ob, rsi_os < v < 50),
        "Overbought - upside may be exhausted" if v >= rsi_ob else
        "Oversold - downside may be exhausted" if v <= rsi_os else "Momentum " + ("up" if v > 50 else "down"))
    proxy = not df.attrs.get("has_volume", False)
    add("VWAP" + (" (price-only proxy)" if proxy else ""), f"{r['vwap']:,.1f}",
        side(r["Close"] > r["vwap"], r["Close"] < r["vwap"]),
        f"Price {'above' if r['Close'] > r['vwap'] else 'below'} session VWAP")
    h, hp = r["macd_hist"], prev["macd_hist"]
    add("MACD", f"{r['macd']:.2f} / {r['macd_signal']:.2f}", side(h > 0, h < 0),
        f"Histogram {h:+.2f} ({'rising' if h > hp else 'falling'})")
    pct = r["bb_pct"]
    add("Bollinger Bands", f"{r['bb_lower']:,.0f} - {r['bb_upper']:,.0f}",
        side(pct > 0.55 and pct < 1, pct < 0.45 and pct > 0),
        "Above upper band (stretched)" if pct >= 1 else "Below lower band (stretched)" if pct <= 0
        else f"Price at {pct * 100:.0f}% of band; width {r['bb_width'] * 100:.2f}%")
    add(f"ATR ({cfg.atr_period})", f"{r['atr']:.1f} pts", "Neutral", "Typical candle range; used for stops/targets")
    if df.attrs.get("has_volume"):
        rv = r["rel_vol"]
        add("Volume", f"{r['Volume']:,.0f} ({rv:.2f}x avg)",
            side(rv >= 1.2 and r["Close"] > r["Open"], rv >= 1.2 and r["Close"] < r["Open"]),
            "Above-average volume" if rv >= 1.2 else "Average/low volume")
    else:
        add("Volume", "n/a", "Neutral", "No traded volume for this instrument (indices have none); volume factor excluded.")
    return pd.DataFrame(rows)
