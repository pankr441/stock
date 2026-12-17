"""Trend & pullback strategies (1-5). Written as long setups; shorts come from the mirrored view."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .base import BaseStrategy, Setup, View

CATEGORY = "Trend & Pullback"


class FibonacciPullback(BaseStrategy):
    """Pullback into the 50-61.8% golden zone of the last confirmed impulse leg, with a rejection candle or VWAP reclaim."""
    name, category = "Fibonacci Retracement", CATEGORY

    def setup(self, v: View) -> Setup:
        sh, sl = v.up("sw_hi", "sw_lo"), v.dn("sw_hi", "sw_lo")
        sh_pos, sl_pos = v.up("sw_hi_pos", "sw_lo_pos", price=False), v.dn("sw_hi_pos", "sw_lo_pos", price=False)
        leg = sh - sl
        top, bottom, deep = sh - 0.5 * leg, sh - 0.618 * leg, sh - 0.786 * leg
        trend = v.p("ema_50") > v.p("ema_200")
        impulse = (sl_pos < sh_pos) & (leg >= 1.5 * v.atr)                 # low first, then the high: an up-leg
        in_zone = (v.low <= top) & (v.close >= bottom) & (v.low >= deep) & (v.close < sh)
        confirm = v.rej | ((v.close > v.p("vwap")) & v.bull)
        mask = trend & impulse & in_zone & confirm
        return Setup(mask, deep - 0.1 * v.atr, v.conf(v.rej, v.close > v.p("vwap"), v.vol_ok(1.0) & v.has_volume, v.macd_hist > 0),
                     meta={"fib_top": v.real(top), "fib_bottom": v.real(bottom)})


class VWAPPullback(BaseStrategy):
    """Trend bias (EMA21 > EMA50, price above EMA50), a dip to the daily VWAP, and a volume-backed rejection candle."""
    name, category = "VWAP Pullback & Bounce", CATEGORY

    def setup(self, v: View) -> Setup:
        vwap = v.p("vwap")
        bias = (v.p("ema_21") > v.p("ema_50")) & (v.close > v.p("ema_50"))
        touch = (v.low <= vwap + 0.1 * v.atr) & (v.close > vwap) & (v.close.shift(2) > vwap.shift(2))
        reject = v.rej | (v.bull & (v.lower_wick >= 0.35))
        mask = bias & touch & reject & v.vol_ok(1.0)
        return Setup(mask, np.minimum(v.low, vwap) - 0.3 * v.atr, v.conf(v.rej, v.vol_ok(1.3) & v.has_volume, v.rsi > 50, v.macd_hist > 0))


class EMACrossRibbon(BaseStrategy):
    """9/21 EMA cross, or a 21 EMA bounce inside a full 9>21>50>200 ribbon, aligned with the 50/200 trend."""
    name, category = "EMA Crossover + Ribbon Pullback", CATEGORY

    def setup(self, v: View) -> Setup:
        e9, e21, e50, e200 = (v.p(f"ema_{p}") for p in (9, 21, 50, 200))
        aligned = (e50 > e200) & (v.close > e50)
        cross = (e9 > e21) & (e9.shift(1) <= e21.shift(1)) & aligned
        ribbon = (e9 > e21) & (e21 > e50) & (e50 > e200)
        bounce = ribbon & (v.low <= e21) & (v.close > e21) & v.bull
        stop = v.low.rolling(3).min() - 0.2 * v.atr
        return Setup(cross | bounce, stop, v.conf(ribbon, v.adx > 20, v.rsi > 50, v.vol_ok(1.0) & v.has_volume), meta={"trigger": pd.Series(np.where(cross, "cross", "bounce"), index=v.df.index)})


class SupertrendADX(BaseStrategy):
    """Supertrend flip taken only when ADX(14) shows a real trend."""
    name, category = "Supertrend + ADX Filter", CATEGORY

    def setup(self, v: View) -> Setup:
        flip = (v.st_dir == 1) & (v.st_dir.shift(1) == -1)
        mask = flip & (v.adx > self.cfg.adx_trend)
        return Setup(mask, v.p("st_line"), v.conf(v.adx > 30, v.macd_hist > 0, v.rsi > 55, v.close > v.p("vwap")))


class StructureContinuation(BaseStrategy):
    """Higher-high / higher-low structure, a close through the last swing high (break of structure), then the first retest of that level."""
    name, category = "HH/HL Structure Continuation", CATEGORY
    max_bars_after_bos = 20

    def setup(self, v: View) -> Setup:
        sh, sh2 = v.up("sw_hi", "sw_lo"), v.up("sw_hi_prev", "sw_lo_prev")
        sl, sl2 = v.dn("sw_hi", "sw_lo"), v.dn("sw_hi_prev", "sw_lo_prev")
        structure = (sh > sh2) & (sl > sl2)
        level = sh.shift(1)
        bos = structure.shift(1, fill_value=False) & (v.close > level) & (v.close.shift(1) <= level)
        seg = bos.cumsum()
        bos_level = level.where(bos).ffill()
        since = bos.groupby(seg).cumcount()
        retest = (v.low <= bos_level + 0.25 * v.atr) & (v.close > bos_level) & v.bull & (since > 0) & (since <= self.max_bars_after_bos) & (seg > 0)
        first = retest & (retest.groupby(seg).cumsum() == 1)
        return Setup(first, np.minimum(v.low, bos_level) - 0.5 * v.atr, v.conf(v.close > v.p("vwap"), v.rsi > 50, v.macd_hist > 0, v.p("ema_21") > v.p("ema_50")))
