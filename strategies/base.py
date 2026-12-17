"""Strategy framework: standardized signal schema, shared config and the mirrored long/short `View`.

Every strategy is written ONCE as a long setup on a `View`. The framework runs it a second time on a
mirrored view (prices negated, highs/lows swapped) to get the short side, so BUY and SELL logic can
never drift apart. All maths is vectorised and causal: the value on bar t only uses bars <= t, and
a signal on bar t is a signal on the CLOSE of that candle (entry_price = that close).
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

BUY, SELL, NONE = "BUY", "SELL", "NONE"


@dataclass(frozen=True)
class StrategyConfig:
    tz: str = "Asia/Kolkata"
    session_open: tuple = (9, 15)          # daily indicators reset here
    or_minutes: int = 15                   # opening range 09:15-09:30
    # risk model: every signal carries a stop and a target of at least `rr` x the risk
    rr: float = 2.0
    min_stop_atr: float = 0.6              # stop distance is clamped to [min, max] ATR so risk is never degenerate
    max_stop_atr: float = 3.0
    cooldown_bars: int = 6                 # same strategy, same side: suppress repeats for this many bars
    # shared thresholds
    adx_trend: float = 22.0
    adx_range: float = 20.0
    rvol_breakout: float = 1.3
    rvol_spike: float = 1.8
    gap_go_pct: float = 1.5
    gap_fill_min_pct: float = 0.3
    swing_left: int = 3
    swing_right: int = 3                   # a pivot is only usable `swing_right` bars after it formed (no lookahead)
    profile_bin_pct: float = 0.0005        # volume-profile bin = this fraction of price
    profile_value_area: float = 0.70
    # engine / consensus
    hold_bars: int = 2                     # a strategy signal counts toward consensus for this many bars
    agree_n: float = 3.0                   # net confidence needed for a full (+/-100) consensus score


@dataclass
class SignalOutput:
    timestamp: pd.Timestamp
    symbol: str
    strategy_name: str
    category: str
    signal: str                            # BUY | SELL | NONE
    entry_price: float
    stop_loss: float
    take_profit: float
    confidence: float                      # 0..1
    metadata: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {"timestamp": self.timestamp, "symbol": self.symbol, "strategy_name": self.strategy_name, "category": self.category,
                "signal": self.signal, "entry_price": self.entry_price, "stop_loss": self.stop_loss, "take_profit": self.take_profit,
                "confidence": self.confidence, "metadata": self.metadata}


@dataclass
class Setup:
    """Long setup in view space. `stop`/`target` are view prices; `target` is optional (an extra objective beyond the R-multiple)."""
    mask: pd.Series
    stop: pd.Series
    conf: pd.Series | float = 0.5
    target: pd.Series | None = None
    meta: dict = field(default_factory=dict)


class View:
    """The frame seen from the long side (sgn=+1) or mirrored for shorts (sgn=-1)."""

    def __init__(self, df: pd.DataFrame, sgn: int, cfg: StrategyConfig):
        self.df, self.sgn, self.cfg = df, sgn, cfg
        self.open = sgn * df["open"]
        self.close = sgn * df["close"]
        self.high = df["high"] if sgn > 0 else -df["low"]
        self.low = df["low"] if sgn > 0 else -df["high"]
        self.atr = df["atr"]
        self.adx = df["adx"]
        self.rvol = df["rvol"]
        self.rsi = 50 + sgn * (df["rsi"] - 50)
        self.macd = sgn * df["macd"]
        self.macd_hist = sgn * df["macd_hist"]
        self.st_dir = sgn * df["st_dir"]
        self.has_volume = bool(df.attrs.get("has_volume"))
        self._rej: pd.Series | None = None

    # ---- column access in view space
    def p(self, col: str) -> pd.Series:
        return self.sgn * self.df[col]

    def up(self, hi: str, lo: str, price: bool = True) -> pd.Series:
        """Upper-side column in view space (e.g. resistance / swing high). `price=False` for positions and counts."""
        s = self.df[hi] if self.sgn > 0 else self.df[lo]
        return s if not price or self.sgn > 0 else -s

    def dn(self, hi: str, lo: str, price: bool = True) -> pd.Series:
        s = self.df[lo] if self.sgn > 0 else self.df[hi]
        return s if not price or self.sgn > 0 else -s

    def real(self, s: pd.Series) -> pd.Series:
        return self.sgn * s

    # ---- candle helpers (computed on view prices)
    @property
    def rng(self) -> pd.Series:
        return (self.high - self.low).replace(0, np.nan)

    @property
    def lower_wick(self) -> pd.Series:
        return (np.minimum(self.open, self.close) - self.low) / self.rng

    @property
    def bull(self) -> pd.Series:
        return self.close > self.open

    @property
    def rej(self) -> pd.Series:
        """Bullish rejection candle: hammer-like (long lower wick, close in the upper part) or bullish engulfing."""
        if self._rej is None:
            hammer = (self.lower_wick >= 0.5) & ((self.close - self.low) / self.rng >= 0.6)
            engulf = (self.close.shift(1) < self.open.shift(1)) & (self.close > self.open.shift(1)) & (self.open <= self.close.shift(1)) & self.bull
            self._rej = (hammer | engulf).fillna(False)
        return self._rej

    def vol_ok(self, mult: float) -> pd.Series:
        """Volume confirmation. Instruments without volume (indices) pass, so price-only logic still works."""
        if not self.has_volume:
            return pd.Series(True, index=self.df.index)
        return (self.rvol >= mult).fillna(False)

    def conf(self, *conds, base: float = 0.5, step: float = 0.1) -> pd.Series:
        n = sum(c.fillna(False).astype(int) if isinstance(c, pd.Series) else int(bool(c)) for c in conds)
        return (base + step * n).clip(0, 1)


def cooldown(mask: np.ndarray, bars: int) -> np.ndarray:
    """Keep the first True of each run and drop repeats for `bars` bars."""
    out = np.zeros(len(mask), dtype=bool)
    last = -10**9
    for i in np.flatnonzero(mask):
        if i - last > bars:
            out[i] = True
            last = i
    return out


def first_in_session(mask: pd.Series, session: pd.Series) -> pd.Series:
    """True only on the first bar of each session where `mask` holds."""
    m = mask.fillna(False).astype(bool)
    return m & (m.groupby(session).cumsum() == 1)


def values_at(series: pd.Series, pos: pd.Series) -> pd.Series:
    """series[pos] where `pos` holds bar positions (NaN where unknown); used to read an indicator at a past pivot bar."""
    arr, p = series.to_numpy(float), pos.to_numpy(float)
    out = np.full(len(arr), np.nan)
    ok = np.isfinite(p)
    out[ok] = arr[p[ok].astype(int)]
    return pd.Series(out, index=series.index)


class BaseStrategy(ABC):
    name: str = ""
    category: str = ""

    def __init__(self, cfg: StrategyConfig | None = None):
        self.cfg = cfg or StrategyConfig()

    @abstractmethod
    def setup(self, v: View) -> Setup:
        """Long-side entry logic on the view; mirrored automatically for shorts."""

    def evaluate(self, df: pd.DataFrame) -> pd.DataFrame:
        """Per-bar result: side (+1/-1/0), entry, stop, target, risk, conf. `df` must be indicator-enriched."""
        n = len(df)
        c = self.cfg
        atr = df["atr"].to_numpy(float)
        close = df["close"].to_numpy(float)
        side = np.zeros(n, dtype=int)
        stop = np.full(n, np.nan)
        target = np.full(n, np.nan)
        conf = np.zeros(n)
        meta: dict[str, np.ndarray] = {}
        for sgn in (1, -1):
            v = View(df, sgn, c)
            st = self.setup(v)
            mask = st.mask.reindex(df.index).fillna(False).to_numpy(bool) & np.isfinite(atr)
            stop_v = st.stop.reindex(df.index).to_numpy(float)
            risk = np.clip(sgn * close - stop_v, c.min_stop_atr * atr, c.max_stop_atr * atr)   # view-space risk, clamped
            risk = np.where(np.isfinite(stop_v), risk, c.min_stop_atr * atr)
            mask &= np.isfinite(risk) & (risk > 0)
            mask = cooldown(mask, c.cooldown_bars)
            mask &= side == 0                                   # if the long side already fired on this bar, the short is skipped
            tp_dist = c.rr * risk
            if st.target is not None:
                t_dist = st.target.reindex(df.index).to_numpy(float) - sgn * close
                tp_dist = np.where(np.isfinite(t_dist), np.maximum(tp_dist, t_dist), tp_dist)
            cf = st.conf.reindex(df.index).to_numpy(float) if isinstance(st.conf, pd.Series) else np.full(n, float(st.conf))
            side[mask] = sgn
            stop[mask] = close[mask] - sgn * risk[mask]
            target[mask] = close[mask] + sgn * tp_dist[mask]
            conf[mask] = np.clip(cf[mask], 0, 1)
            for k, s in st.meta.items():
                arr = meta.setdefault(k, np.full(n, None, dtype=object))
                vals = s.reindex(df.index).to_numpy(dtype=object) if isinstance(s, pd.Series) else np.full(n, s, dtype=object)
                arr[mask] = vals[mask]
        out = pd.DataFrame({"side": side, "entry": np.where(side != 0, close, np.nan), "stop": stop, "target": target,
                            "risk": np.abs(close - stop), "conf": conf}, index=df.index)
        for k, arr in meta.items():
            out[f"m_{k}"] = arr
        return out
