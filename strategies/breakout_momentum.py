"""Breakout & momentum strategies (6-10)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .base import BaseStrategy, Setup, View, first_in_session

CATEGORY = "Breakout & Momentum"


class OpeningRangeBreakout(BaseStrategy):
    """First close beyond the 09:15-09:30 opening range, on a volume spike. One trade per side per day."""
    name, category = "Opening Range Breakout", CATEGORY

    def setup(self, v: View) -> Setup:
        hi, lo = v.up("or_high", "or_low"), v.dn("or_high", "or_low")
        brk = v.df["or_formed"] & (v.close > hi) & v.bull & v.vol_ok(self.cfg.rvol_breakout)
        mask = first_in_session(brk, v.df["session"])
        return Setup(mask, (hi + lo) / 2 - 0.1 * v.atr, v.conf(v.vol_ok(self.cfg.rvol_spike) & v.has_volume, v.close > v.p("vwap"), v.macd_hist > 0, v.adx > 20),
                     meta={"or_high": v.df["or_high"], "or_low": v.df["or_low"]})


class PDHPDLBreakout(BaseStrategy):
    """Candle closes beyond the previous day's high (low) with volume."""
    name, category = "PDH/PDL Breakout", CATEGORY

    def setup(self, v: View) -> Setup:
        lvl = v.up("pdh", "pdl")
        mask = (v.close > lvl) & (v.close.shift(1) <= lvl) & v.bull & v.vol_ok(self.cfg.rvol_breakout)
        return Setup(mask, lvl - 0.5 * v.atr, v.conf(v.vol_ok(self.cfg.rvol_spike) & v.has_volume, v.close > v.p("vwap"), v.macd_hist > 0, v.adx > 20),
                     meta={"level": v.real(lvl)})


class BBKCSqueeze(BaseStrategy):
    """Bollinger Bands inside Keltner Channels (compression), then a close outside the band with volume."""
    name, category = "BB + Keltner Squeeze", CATEGORY
    min_squeeze_bars = 6

    def setup(self, v: View) -> Setup:
        squeezed = v.df["squeeze"].rolling(8).sum().shift(1) >= self.min_squeeze_bars
        band = v.up("bb_up", "bb_lo")
        mask = squeezed & (v.close > band) & v.bull & v.vol_ok(self.cfg.rvol_breakout)
        return Setup(mask, v.p("bb_mid"), v.conf(v.vol_ok(self.cfg.rvol_spike) & v.has_volume, v.macd_hist > 0, v.rsi > 55, v.adx > 18))


class InsideBarNR7(BaseStrategy):
    """Inside bar or narrowest-of-7 range candle, then a close through its high (low)."""
    name, category = "Inside Bar / NR7 Breakout", CATEGORY

    def setup(self, v: View) -> Setup:
        rng = v.high - v.low
        inside = (v.high < v.high.shift(1)) & (v.low > v.low.shift(1))
        nr7 = rng <= rng.rolling(7).min()
        coil = (inside | nr7).shift(1, fill_value=False)
        mask = coil & (v.close > v.high.shift(1)) & v.bull & v.vol_ok(1.0)
        return Setup(mask, v.low.shift(1) - 0.1 * v.atr, v.conf(inside.shift(1, fill_value=False) & nr7.shift(1, fill_value=False), v.close > v.p("ema_21"),
                                                                 v.close > v.p("vwap"), v.vol_ok(self.cfg.rvol_breakout) & v.has_volume))


class GapAndGo(BaseStrategy):
    """Gap of more than 1.5% with strong average volume; enter the break of the first-10-minute consolidation in the gap's direction."""
    name, category = "Gap-and-Go Momentum", CATEGORY
    consolidation_minutes = 10
    window_minutes = 120

    def setup(self, v: View) -> Setup:
        sess, so = v.df["session"], v.df["since_open"]
        gap = v.sgn * v.df["gap_pct"]
        avg_rvol = v.rvol.fillna(0).groupby(sess).cumsum() / (v.df["sess_bar"] + 1)
        hot = (avg_rvol >= 1.5) if v.has_volume else pd.Series(True, index=v.df.index)
        cons = so < self.consolidation_minutes
        c_hi = v.high.where(cons).groupby(sess).transform("max")
        c_lo = v.low.where(cons).groupby(sess).transform("min")
        brk = (gap >= self.cfg.gap_go_pct) & hot & (so >= self.consolidation_minutes) & (so <= self.window_minutes) \
            & (v.close > c_hi) & (v.close > v.p("vwap")) & v.bull
        mask = first_in_session(brk, sess)
        return Setup(mask, c_lo - 0.1 * v.atr, v.conf(gap >= 2.5, avg_rvol >= 2.5, v.macd_hist > 0, v.adx > 20), meta={"gap_pct": v.df["gap_pct"]})
