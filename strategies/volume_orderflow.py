"""Volume & order-flow strategies (16-18)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .base import BaseStrategy, Setup, View

CATEGORY = "Volume & Order Flow"


class RVOLSpikeBreakout(BaseStrategy):
    """Relative volume above 1.8x its 20-bar average with a strong directional close. Needs real volume."""
    name, category = "RVOL Spike Breakout", CATEGORY

    def setup(self, v: View) -> Setup:
        if not v.has_volume:
            return Setup(pd.Series(False, index=v.df.index), v.low)
        body = (v.close - v.open) / v.rng
        mask = (v.rvol >= self.cfg.rvol_spike) & v.bull & (body >= 0.6) & ((v.close - v.low) / v.rng >= 0.7)
        return Setup(mask, v.low - 0.1 * v.atr, v.conf(v.rvol >= 2.5, v.close > v.p("vwap"), v.macd_hist > 0, v.adx > 20))


class AnchoredVWAP(BaseStrategy):
    """Bounce off (or rejection at) VWAP anchored from the session's running low (or high)."""
    name, category = "Anchored VWAP (Key Events)", CATEGORY
    min_age = 6

    def setup(self, v: View) -> Setup:
        av = v.dn("avwap_high", "avwap_low")
        age = v.dn("avwap_high_age", "avwap_low_age", price=False)
        touch = (v.low <= av + 0.1 * v.atr) & (v.close > av) & (v.close.shift(1) > av.shift(1))
        confirm = v.rej | (v.bull & (v.lower_wick >= 0.3))
        mask = (age >= self.min_age) & touch & confirm & v.vol_ok(1.0)
        return Setup(mask, np.minimum(v.low, av) - 0.3 * v.atr,
                     v.conf(v.rej, (av - v.p("vwap")).abs() < 0.3 * v.atr, v.vol_ok(self.cfg.rvol_breakout) & v.has_volume, v.rsi > 45), meta={"anchor_vwap": v.real(av)})


class VolumeProfileBounce(BaseStrategy):
    """Bounce at the developing value-area low or POC (rejection at the value-area high / POC for shorts)."""
    name, category = "Volume Profile (POC/VAH/VAL) Bounce", CATEGORY
    min_bars = 12

    def setup(self, v: View) -> Setup:
        val, poc = v.dn("vah", "val"), v.p("poc")
        tol = 0.15 * v.atr
        confirm = v.rej | (v.bull & (v.lower_wick >= 0.3))
        enough = v.df["sess_bar"] >= self.min_bars
        at_val = (v.low <= val + tol) & (v.close > val) & confirm
        at_poc = (v.low <= poc + tol) & (v.close > poc) & (v.close.shift(2) > poc.shift(2)) & confirm
        mask = enough & (at_val | at_poc) & v.vol_ok(1.0)
        level = pd.Series(np.where(at_val, val, poc), index=v.df.index)
        return Setup(mask, np.minimum(v.low, level) - 0.3 * v.atr, v.conf(v.rej, at_val & at_poc, v.vol_ok(self.cfg.rvol_breakout) & v.has_volume, v.rsi > 45),
                     meta={"level": pd.Series(np.where(at_val, "VAL/VAH", "POC"), index=v.df.index)})
