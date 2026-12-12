"""Support/resistance detection and false-breakout-aware breakout tracking.

No look-ahead: a swing pivot at bar i needs `pivot_window` bars on each side, so it only becomes a
usable level at bar i + pivot_window. Levels used to judge bar t are built from information
available before bar t closes.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from config import SRConfig


@dataclass(frozen=True)
class Level:
    price: float
    touches: int
    kind: str   # "support" | "resistance" (relative to the latest close)
    source: str  # "pivot" | "prev-day"


def pivot_flags(df: pd.DataFrame, window: int) -> tuple[pd.Series, pd.Series]:
    """Swing highs/lows. The last `window` bars can never be pivots yet (not confirmed)."""
    size = 2 * window + 1
    ph = df["High"].rolling(size, center=True, min_periods=size).max() == df["High"]
    pl = df["Low"].rolling(size, center=True, min_periods=size).min() == df["Low"]
    return ph.fillna(False), pl.fillna(False)


def _cluster(prices: list[float], extra: list[float], tol_pct: float, min_touches: int) -> list[tuple[float, int, str]]:
    """Merge nearby prices into levels. Prior-day levels count as pre-qualified (touches >= min)."""
    pts = sorted([(p, 1, "pivot") for p in prices] + [(p, min_touches, "prev-day") for p in extra])
    out: list[tuple[float, int, str]] = []
    group: list[tuple[float, int, str]] = []

    def flush():
        if group:
            price = float(np.mean([g[0] for g in group]))
            touches = sum(g[1] for g in group)
            src = "prev-day" if any(g[2] == "prev-day" for g in group) else "pivot"
            if touches >= min_touches:
                out.append((price, touches, src))

    for pt in pts:
        if group and pt[0] <= np.mean([g[0] for g in group]) * (1 + tol_pct):
            group.append(pt)
        else:
            flush()
            group = [pt]
    flush()
    return out


def analyze_sr(df: pd.DataFrame, atr: pd.Series, cfg: SRConfig) -> pd.DataFrame:
    """Per-bar S/R context and breakout state.

    Columns: res_level, sup_level (nearest known level above/below close),
    brk_up_age / brk_dn_age (bars since a valid breakout that is still holding; NaN if none).
    """
    n = len(df)
    h, l, c, o = (df[x].to_numpy(float) for x in ("High", "Low", "Close", "Open"))
    a = atr.to_numpy(float)
    days = df.index.normalize()
    day_codes = pd.factorize(days)[0]
    day_hi = df["High"].groupby(days).max()
    day_lo = df["Low"].groupby(days).min()
    uniq = list(day_hi.index)
    pdh = {uniq[i]: day_hi.iloc[i - 1] for i in range(1, len(uniq))}
    pdl = {uniq[i]: day_lo.iloc[i - 1] for i in range(1, len(uniq))}

    ph, pl = pivot_flags(df, cfg.pivot_window)
    pivots: list[tuple[int, float]] = []  # (confirmed_at, price)
    for i in np.flatnonzero(ph.to_numpy()):
        pivots.append((i + cfg.pivot_window, h[i]))
    for i in np.flatnonzero(pl.to_numpy()):
        pivots.append((i + cfg.pivot_window, l[i]))
    pivots.sort()
    pi = 0
    active: list[tuple[int, float]] = []

    res = np.full(n, np.nan)
    sup = np.full(n, np.nan)
    up_age = np.full(n, np.nan)
    dn_age = np.full(n, np.nan)
    levels_prev: list[float] = []
    levels_now: list[float] = []
    last_up = (-10**9, np.nan)   # (bar index, level)
    last_dn = (-10**9, np.nan)
    last_day = -1

    for t in range(n):
        # --- breakout detection against levels known BEFORE this bar ---
        if t > 0 and levels_prev and not np.isnan(a[t - 1]):
            buf = cfg.breakout_buffer_atr * a[t - 1]
            rng = h[t] - l[t]
            body = abs(c[t] - o[t])
            strong_up = rng > 0 and (c[t] - l[t]) / rng >= 0.6 and body >= 0.4 * rng and c[t] > o[t]
            strong_dn = rng > 0 and (h[t] - c[t]) / rng >= 0.6 and body >= 0.4 * rng and c[t] < o[t]
            if strong_up:
                ups = [L for L in levels_prev if c[t - 1] <= L and c[t] > L + buf]
                if ups:
                    last_up = (t, max(ups))
            if strong_dn:
                dns = [L for L in levels_prev if c[t - 1] >= L and c[t] < L - buf]
                if dns:
                    last_dn = (t, min(dns))
        # --- a breakout stays valid only while price holds beyond the level (false-breakout filter) ---
        if t - last_up[0] < cfg.breakout_hold_bars and c[t] > last_up[1]:
            up_age[t] = t - last_up[0]
        elif t - last_up[0] < cfg.breakout_hold_bars:
            last_up = (-10**9, np.nan)
        if t - last_dn[0] < cfg.breakout_hold_bars and c[t] < last_dn[1]:
            dn_age[t] = t - last_dn[0]
        elif t - last_dn[0] < cfg.breakout_hold_bars:
            last_dn = (-10**9, np.nan)

        # --- update level set with pivots confirmed at/before t ---
        changed = day_codes[t] != last_day
        while pi < len(pivots) and pivots[pi][0] <= t:
            active.append(pivots[pi])
            pi += 1
            changed = True
        if changed or t % 25 == 0:
            lo_bar = t - cfg.lookback_bars
            prices = [p for (conf, p) in active if conf >= lo_bar]
            extra = []
            if cfg.use_prev_day_levels and days[t] in pdh:
                extra = [float(pdh[days[t]]), float(pdl[days[t]])]
            cl = _cluster(prices, extra, cfg.cluster_tol_pct, cfg.min_touches)
            levels_now = [x[0] for x in cl]
        last_day = day_codes[t]
        levels_prev = levels_now   # becomes "levels known before the next bar"
        if levels_now:
            above = [x for x in levels_now if x > c[t]]
            below = [x for x in levels_now if x < c[t]]
            res[t] = min(above) if above else np.nan
            sup[t] = max(below) if below else np.nan

    return pd.DataFrame({"res_level": res, "sup_level": sup, "brk_up_age": up_age, "brk_dn_age": dn_age},
                        index=df.index)


def current_levels(df: pd.DataFrame, atr: pd.Series, cfg: SRConfig) -> list[Level]:
    """Levels known at the last bar, for display."""
    ph, pl = pivot_flags(df, cfg.pivot_window)
    n = len(df)
    lo_bar = n - cfg.lookback_bars
    prices = [df["High"].iloc[i] for i in np.flatnonzero(ph.to_numpy()) if i >= lo_bar]
    prices += [df["Low"].iloc[i] for i in np.flatnonzero(pl.to_numpy()) if i >= lo_bar]
    extra = []
    days = df.index.normalize().unique()
    if cfg.use_prev_day_levels and len(days) > 1:
        prev = df[df.index.normalize() == days[-2]]
        extra = [float(prev["High"].max()), float(prev["Low"].min())]
    last = float(df["Close"].iloc[-1])
    return [Level(p, t, "resistance" if p > last else "support", s)
            for p, t, s in _cluster([float(p) for p in prices], extra, cfg.cluster_tol_pct, cfg.min_touches)]
