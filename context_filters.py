"""Candle-only session-context vetoes for the signal engine.

Each filter says "this setup fights the day's bias" and can only BLOCK a signal, never create one.
Everything is causal: the value on bar t uses only bars <= t (previous-day and opening-range
levels are known before they are used; swing pivots count only once `structure_pivot` bars confirm them).
"""
import numpy as np
import pandas as pd

from config import AppConfig


def _day_map(dates: pd.DatetimeIndex, per_day: pd.Series) -> np.ndarray:
    return np.asarray(dates.map(per_day), dtype=float)


def _structure(h: np.ndarray, l: np.ndarray, k: int) -> np.ndarray:
    """+1 higher highs and higher lows, -1 lower highs and lower lows, 0 otherwise (one session, confirmed pivots only)."""
    n = len(h)
    out = np.zeros(n, dtype=int)
    phs: list[float] = []
    pls: list[float] = []
    for t in range(2 * k, n):
        i = t - k
        if h[i] >= h[i - k:t + 1].max():
            phs.append(h[i])
        if l[i] <= l[i - k:t + 1].min():
            pls.append(l[i])
        if len(phs) >= 2 and len(pls) >= 2:
            if phs[-1] > phs[-2] and pls[-1] > pls[-2]:
                out[t] = 1
            elif phs[-1] < phs[-2] and pls[-1] < pls[-2]:
                out[t] = -1
    return out


def context_veto(d: pd.DataFrame, cfg: AppConfig, interval_min: int, breakout: dict[str, pd.Series]) -> dict[str, pd.Series]:
    """Per side ('bull'/'bear'): reason text for bars where the setup fights the session context, else ''."""
    s = cfg.signal
    idx = d.index
    n = len(d)
    reason = {"bull": np.full(n, "", dtype=object), "bear": np.full(n, "", dtype=object)}

    def block(side: str, mask, text: str) -> None:
        m = np.asarray(mask, dtype=bool) & (reason[side] == "")
        reason[side][m] = text

    if n == 0:
        return {k: pd.Series(v, index=idx, dtype=object) for k, v in reason.items()}

    c = d["Close"].to_numpy(float)
    dates = idx.normalize()
    mins = np.asarray(idx.hour * 60 + idx.minute)
    open_min = cfg.data.session_open[0] * 60 + cfg.data.session_open[1]
    since_open = mins - open_min
    g = d.groupby(dates)

    if s.or_filter:
        in_or = since_open < s.or_minutes
        formed = since_open >= s.or_minutes
        or_hi = _day_map(dates, d["High"].where(in_or).groupby(dates).max())
        or_lo = _day_map(dates, d["Low"].where(in_or).groupby(dates).min())
        block("bear", formed & (c > or_hi), "Price is above the opening-range high (bullish day bias)")
        block("bull", formed & (c < or_lo), "Price is below the opening-range low (bearish day bias)")

    if s.prev_day_filter:
        pdh = _day_map(dates, g["High"].max().shift(1))
        pdl = _day_map(dates, g["Low"].min().shift(1))
        block("bear", c > pdh, "Price is above the previous day's high (bullish bias)")
        block("bull", c < pdl, "Price is below the previous day's low (bearish bias)")

    if s.gap_filter:
        prev_close = _day_map(dates, g["Close"].last().shift(1))
        day_open = _day_map(dates, g["Open"].first())
        gap = (day_open - prev_close) / prev_close * 100
        early = since_open < s.gap_minutes
        block("bear", early & (gap >= s.gap_pct) & (c > prev_close), "Gap-up not yet filled (early session)")
        block("bull", early & (gap <= -s.gap_pct) & (c < prev_close), "Gap-down not yet filled (early session)")

    if s.structure_filter:
        st = np.zeros(n, dtype=int)
        h, l = d["High"].to_numpy(float), d["Low"].to_numpy(float)
        for _, pos in pd.Series(np.arange(n)).groupby(dates):
            p = pos.to_numpy()
            st[p] = _structure(h[p], l[p], s.structure_pivot)
        block("bull", st == -1, "Intraday structure is lower highs / lower lows")
        block("bear", st == 1, "Intraday structure is higher highs / higher lows")

    if s.lull_filter and cfg.data.market == "IN":
        close_min = mins + interval_min
        lull = (close_min > s.lull_start[0] * 60 + s.lull_start[1]) & (close_min <= s.lull_end[0] * 60 + s.lull_end[1])
        for side in ("bull", "bear"):
            block(side, lull & ~(breakout[side].to_numpy() > 0), "Mid-day lull: only S/R breakouts are taken")

    return {k: pd.Series(v, index=idx, dtype=object) for k, v in reason.items()}
