"""Reversal & mean-reversion strategies (11-15)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .base import BaseStrategy, Setup, View, first_in_session, values_at

CATEGORY = "Reversal & Mean Reversion"


class LiquiditySweep(BaseStrategy):
    """Wick pierces a confirmed swing low (or the previous day's low) and the candle closes back above it."""
    name, category = "Liquidity Sweep / Stop-Hunt", CATEGORY

    def setup(self, v: View) -> Setup:
        swing, pd_lvl = v.dn("sw_hi", "sw_lo"), v.dn("pdh", "pdl")
        sweep_swing = (v.low < swing) & (v.close > swing)
        sweep_pd = (v.low < pd_lvl) & (v.close > pd_lvl)
        mask = (sweep_swing | sweep_pd) & (v.lower_wick >= 0.4)
        return Setup(mask, v.low - 0.2 * v.atr, v.conf(sweep_swing & sweep_pd, v.bull, v.vol_ok(self.cfg.rvol_breakout) & v.has_volume, v.rsi < 40))


class Divergence(BaseStrategy):
    """Price makes a lower low at a swing low while RSI or MACD makes a higher low (mirrored for tops). Fires when the pivot is confirmed."""
    name, category = "RSI / MACD Divergence", CATEGORY

    def setup(self, v: View) -> Setup:
        new = v.dn("sw_hi_new", "sw_lo_new", price=False).astype(bool)
        lvl, prev = v.dn("sw_hi", "sw_lo"), v.dn("sw_hi_prev", "sw_lo_prev")
        pos, ppos = v.dn("sw_hi_pos", "sw_lo_pos", price=False), v.dn("sw_hi_prev_pos", "sw_lo_prev_pos", price=False)
        rsi_now, rsi_old = values_at(v.rsi, pos), values_at(v.rsi, ppos)
        macd_now, macd_old = values_at(v.macd, pos), values_at(v.macd, ppos)
        div_rsi, div_macd = rsi_now > rsi_old, macd_now > macd_old
        mask = new & (lvl < prev) & (div_rsi | div_macd) & (rsi_now < 45)
        return Setup(mask, lvl - 0.2 * v.atr, v.conf(div_rsi & div_macd, v.close > v.open, rsi_now < 35, v.vol_ok(1.0) & v.has_volume))


class BBMeanReversion(BaseStrategy):
    """Low-ADX range: close outside the 2 SD band, then a snap-back close inside it."""
    name, category = "Bollinger Band Mean Reversion", CATEGORY

    def setup(self, v: View) -> Setup:
        lo = v.dn("bb_up", "bb_lo")
        mask = (v.adx < self.cfg.adx_range) & (v.close.shift(1) < lo.shift(1)) & (v.close > lo) & v.bull
        stop = np.minimum(v.low, v.low.shift(1)) - 0.2 * v.atr
        return Setup(mask, stop, v.conf(v.rsi.shift(1) < 35, v.lower_wick >= 0.3, v.adx < 15), target=v.p("bb_mid"))


class GapFill(BaseStrategy):
    """Moderate opening gap on light volume: fade it back toward the previous close once price turns."""
    name, category = "Gap Fill", CATEGORY
    window_minutes = 120

    def setup(self, v: View) -> Setup:
        sess, so = v.df["session"], v.df["since_open"]
        gap = v.sgn * v.df["gap_pct"]                      # negative in view = a gap against the long side, which a long fades
        avg_rvol = v.rvol.fillna(0).groupby(sess).cumsum() / (v.df["sess_bar"] + 1)
        light = (avg_rvol < 1.0) if v.has_volume else pd.Series(True, index=v.df.index)
        pdc = v.p("pdc")
        turn = (v.close > v.p("ema_9")) & (v.close.shift(1) <= v.p("ema_9").shift(1)) & v.bull
        ok = (gap <= -self.cfg.gap_fill_min_pct) & (gap > -self.cfg.gap_go_pct) & light & (so >= 5) & (so <= self.window_minutes) & (v.close < pdc) & turn
        mask = first_in_session(ok, sess)
        return Setup(mask, v.dn("sess_hi", "sess_lo") - 0.1 * v.atr, v.conf(gap > -1.0, v.close > v.p("vwap"), v.rsi > 45), target=pdc, meta={"prev_close": v.df["pdc"]})


class PivotCPRRejection(BaseStrategy):
    """Rejection candle at S1/S2, the CPR edge or the central pivot (and R1/R2 for shorts)."""
    name, category = "Pivot Point / CPR Rejection", CATEGORY

    def setup(self, v: View) -> Setup:
        up = v.sgn > 0
        levels = [(("S1" if up else "R1"), v.dn("r1", "s1")), (("S2" if up else "R2"), v.dn("r2", "s2")),
                  ("CPR", v.dn("cpr_top", "cpr_bot")), ("PP", v.p("pp"))]
        confirm = v.rej | (v.bull & (v.lower_wick >= 0.4))
        mask = pd.Series(False, index=v.df.index)
        level = pd.Series(np.nan, index=v.df.index)
        name = pd.Series("", index=v.df.index, dtype=object)
        for nm, lvl in levels:
            hit = (v.low <= lvl + 0.1 * v.atr) & (v.low >= lvl - 1.0 * v.atr) & (v.close > lvl) & confirm & ~mask
            level, name, mask = level.where(~hit, lvl), name.where(~hit, nm), mask | hit
        return Setup(mask, np.minimum(v.low, level) - 0.2 * v.atr, v.conf(v.rej, v.vol_ok(1.0) & v.has_volume, v.rsi < 55, v.close > v.p("vwap")),
                     meta={"level_name": name, "level": v.real(level)})
