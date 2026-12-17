"""Vectorised indicators shared by all strategies.

Daily quantities (VWAP, opening range, previous-day levels, pivots/CPR, volume profile, session high/low) reset
at the session open (09:15 IST by default): a bar before the open belongs to the previous session. Swing
pivots are published only `right` bars after they form, so nothing here looks into the future.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .base import StrategyConfig


def prepare_ohlcv(df: pd.DataFrame, cfg: StrategyConfig) -> pd.DataFrame:
    """Accept columns timestamp, open, high, low, close, volume (or a DatetimeIndex) -> clean frame indexed in exchange time."""
    d = df.copy()
    if "timestamp" in d.columns:
        d = d.set_index("timestamp")
    d.index = pd.DatetimeIndex(d.index)
    d.columns = [str(c).lower() for c in d.columns]
    missing = [c for c in ("open", "high", "low", "close") if c not in d.columns]
    if missing:
        raise ValueError(f"OHLCV frame is missing columns: {missing}")
    if "volume" not in d.columns:
        d["volume"] = 0.0
    if d.index.tz is None:
        d.index = d.index.tz_localize(cfg.tz, ambiguous="NaT", nonexistent="shift_forward")
    else:
        d.index = d.index.tz_convert(cfg.tz)
    d = d[d.index.notna()]
    d = d[["open", "high", "low", "close", "volume"]].apply(pd.to_numeric, errors="coerce")
    d = d[~d.index.duplicated(keep="last")].sort_index()
    d["volume"] = d["volume"].fillna(0.0)
    d = d.dropna(subset=["open", "high", "low", "close"])
    d.index.name = "timestamp"
    return d


def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False, min_periods=n).mean()


def wilder(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()


def true_range(h: pd.Series, l: pd.Series, c: pd.Series) -> pd.Series:
    pc = c.shift(1)
    return pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)


def rsi(c: pd.Series, n: int = 14) -> pd.Series:
    d = c.diff()
    up, dn = wilder(d.clip(lower=0), n), wilder((-d).clip(lower=0), n)
    return 100 - 100 / (1 + up / dn)          # dn == 0 gives inf -> 100


def macd(c: pd.Series, fast: int = 12, slow: int = 26, sig: int = 9) -> pd.DataFrame:
    line = c.ewm(span=fast, adjust=False, min_periods=fast).mean() - c.ewm(span=slow, adjust=False, min_periods=slow).mean()
    signal = line.ewm(span=sig, adjust=False, min_periods=sig).mean()
    return pd.DataFrame({"macd": line, "macd_signal": signal, "macd_hist": line - signal})


def adx(h: pd.Series, l: pd.Series, c: pd.Series, n: int = 14) -> pd.DataFrame:
    up, dn = h.diff(), -l.diff()
    plus = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=h.index)
    minus = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=h.index)
    atr_w = wilder(true_range(h, l, c), n)
    pdi, mdi = 100 * wilder(plus, n) / atr_w, 100 * wilder(minus, n) / atr_w
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    return pd.DataFrame({"adx": wilder(dx.fillna(0).where(pdi.notna()), n), "plus_di": pdi, "minus_di": mdi})


def supertrend(h: pd.Series, l: pd.Series, c: pd.Series, atr: pd.Series, mult: float = 3.0) -> pd.DataFrame:
    """Direction +1 (line = lower band, trailing support) / -1 (line = upper band)."""
    hl2 = ((h + l) / 2).to_numpy(float)
    a, cl = atr.to_numpy(float), c.to_numpy(float)
    ub, lb = hl2 + mult * a, hl2 - mult * a
    n = len(cl)
    fub, flb = ub.copy(), lb.copy()
    direction = np.zeros(n, dtype=int)
    line = np.full(n, np.nan)
    ok = np.flatnonzero(np.isfinite(a))
    if len(ok):
        i0 = ok[0]
        direction[i0], line[i0] = 1, lb[i0]
        for i in range(i0 + 1, n):
            fub[i] = ub[i] if (ub[i] < fub[i - 1] or cl[i - 1] > fub[i - 1]) else fub[i - 1]
            flb[i] = lb[i] if (lb[i] > flb[i - 1] or cl[i - 1] < flb[i - 1]) else flb[i - 1]
            if direction[i - 1] == 1:
                direction[i] = -1 if cl[i] < flb[i] else 1
            else:
                direction[i] = 1 if cl[i] > fub[i] else -1
            line[i] = flb[i] if direction[i] == 1 else fub[i]
    return pd.DataFrame({"st_dir": direction, "st_line": line}, index=h.index)


def swing_points(series: pd.Series, left: int, right: int, high: bool) -> pd.DataFrame:
    """Confirmed swing pivots. The pivot at bar i is published on bar i + right, so the value on bar t uses only bars <= t.

    Columns: level / pos (last confirmed pivot and its bar position), prev_level / prev_pos (the one before), new (True on the confirmation bar).
    """
    n = len(series)
    v = series.to_numpy(float)
    win = left + right + 1
    if high:
        extreme = series.rolling(win).max().shift(-right)
        strict = v > series.shift(1).rolling(left).max().to_numpy(float)       # first of equal highs only
    else:
        extreme = series.rolling(win).min().shift(-right)
        strict = v < series.shift(1).rolling(left).min().to_numpy(float)
    cand = np.flatnonzero((series.to_numpy(float) == extreme.to_numpy(float)) & strict)
    cand = cand[cand + right < n]
    lvl, pos = np.full(n, np.nan), np.full(n, np.nan)
    plvl, ppos = np.full(n, np.nan), np.full(n, np.nan)
    new = np.zeros(n, dtype=bool)
    t = cand + right
    lvl[t], pos[t], new[t] = v[cand], cand, True
    if len(cand) > 1:
        plvl[t[1:]], ppos[t[1:]] = v[cand[:-1]], cand[:-1]
    f = lambda a: pd.Series(a, index=series.index).ffill()
    return pd.DataFrame({"level": f(lvl), "pos": f(pos), "prev_level": f(plvl), "prev_pos": f(ppos), "new": new}, index=series.index)


def volume_profile(d: pd.DataFrame, sess: pd.Series, bin_pct: float, value_area: float) -> pd.DataFrame:
    """Developing intraday POC / VAH / VAL from the session's completed bars (published one bar later, so no look-ahead).

    Volume of each bar is spread evenly across the price bins it touched. Instruments without volume use time-at-price instead.
    """
    n = len(d)
    poc, vah, val = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    hi, lo, vol = d["high"].to_numpy(float), d["low"].to_numpy(float), d["volume"].to_numpy(float)
    opens = d["open"].to_numpy(float)
    for _, idx in pd.Series(np.arange(n)).groupby(sess.to_numpy()):
        p = idx.to_numpy()
        step = opens[p[0]] * bin_pct                      # fixed from the session's first bar, so it never depends on later data
        w = vol[p] if vol[p].sum() > 0 else np.ones(len(p))
        b0, b1 = np.floor(lo[p] / step).astype(int), np.floor(hi[p] / step).astype(int)
        base = b0.min()
        hist = np.zeros(b1.max() - base + 1)
        total = 0.0
        for k, i in enumerate(p):
            hist[b0[k] - base:b1[k] - base + 1] += w[k] / (b1[k] - b0[k] + 1)
            total += w[k]
            c = int(np.argmax(hist))
            lo_i = hi_i = c
            acc, need = hist[c], value_area * total
            while acc < need and (lo_i > 0 or hi_i < len(hist) - 1):
                below = hist[lo_i - 1] if lo_i > 0 else -1.0
                above = hist[hi_i + 1] if hi_i < len(hist) - 1 else -1.0
                if above >= below:
                    hi_i += 1
                    acc += above
                else:
                    lo_i -= 1
                    acc += below
            poc[i] = (c + base + 0.5) * step
            vah[i] = (hi_i + base + 1) * step
            val[i] = (lo_i + base) * step
    out = pd.DataFrame({"poc": poc, "vah": vah, "val": val}, index=d.index)
    return out.groupby(sess.to_numpy()).shift(1)


def _anchored_vwap(d: pd.DataFrame, sess: pd.Series, extreme_col: str, running: pd.Series, w: pd.Series, tp: pd.Series) -> pd.DataFrame:
    """VWAP anchored at the bar that set the session's running high/low (a new anchor starts whenever that extreme is exceeded)."""
    is_anchor = d[extreme_col] == running
    seg = is_anchor.groupby(sess).cumsum()
    key = [sess.to_numpy(), seg.to_numpy()]
    pv = (tp * w).groupby(key).cumsum()
    cw = w.groupby(key).cumsum()
    age = pd.Series(1, index=d.index).groupby(key).cumsum() - 1
    return pd.DataFrame({"v": pv / cw, "age": age})


def add_indicators(raw: pd.DataFrame, cfg: StrategyConfig | None = None) -> pd.DataFrame:
    cfg = cfg or StrategyConfig()
    d = prepare_ohlcv(raw, cfg)
    n = len(d)
    h, l, c, o, vol = d["high"], d["low"], d["close"], d["open"], d["volume"]
    has_vol = bool(vol.sum() > 0)
    step = d.index.to_series().diff().dt.total_seconds().median() / 60 if n > 1 else 5.0
    bar_minutes = int(round(step)) if np.isfinite(step) and step > 0 else 5

    for p in (9, 21, 50, 200):
        d[f"ema_{p}"] = ema(c, p)
    d["rsi"] = rsi(c, 14)
    d = d.join(macd(c))
    d["atr"] = wilder(true_range(h, l, c), 14)
    d = d.join(adx(h, l, c, 14))
    d = d.join(supertrend(h, l, c, d["atr"], 3.0))
    mid = c.rolling(20).mean()
    sd = c.rolling(20).std(ddof=0)
    d["bb_mid"], d["bb_up"], d["bb_lo"] = mid, mid + 2.0 * sd, mid - 2.0 * sd
    kc_mid = ema(c, 20)
    d["kc_up"], d["kc_lo"] = kc_mid + 1.5 * d["atr"], kc_mid - 1.5 * d["atr"]
    d["squeeze"] = ((d["bb_up"] < d["kc_up"]) & (d["bb_lo"] > d["kc_lo"])).astype(int)
    d["rvol"] = vol / vol.rolling(20).mean().shift(1).replace(0, np.nan) if has_vol else np.nan

    # ---- sessions: everything below resets at the open
    shifted = d.index - pd.Timedelta(hours=cfg.session_open[0], minutes=cfg.session_open[1])
    sess = pd.Series(shifted.normalize(), index=d.index)
    g = d.groupby(sess)
    d["sess_bar"] = g.cumcount()
    d["since_open"] = (d.index.hour * 60 + d.index.minute) - (cfg.session_open[0] * 60 + cfg.session_open[1])
    d["day_open"] = g["open"].transform("first")
    d["sess_hi"], d["sess_lo"] = g["high"].cummax(), g["low"].cummin()

    tp = (h + l + c) / 3
    has_sv = g["volume"].transform("sum") > 0
    w = vol.where(has_sv, 1.0)
    d["vwap"] = (tp * w).groupby(sess).cumsum() / w.groupby(sess).cumsum()
    av_hi = _anchored_vwap(d, sess, "high", d["sess_hi"], w, tp)
    av_lo = _anchored_vwap(d, sess, "low", d["sess_lo"], w, tp)
    d["avwap_high"], d["avwap_high_age"] = av_hi["v"], av_hi["age"]
    d["avwap_low"], d["avwap_low_age"] = av_lo["v"], av_lo["age"]

    # opening range, known only once its last bar has closed
    in_or = d["since_open"] < cfg.or_minutes
    formed = d["since_open"] >= cfg.or_minutes
    d["or_high"] = h.where(in_or).groupby(sess).transform("max").where(formed)
    d["or_low"] = l.where(in_or).groupby(sess).transform("min").where(formed)
    d["or_formed"] = formed

    # previous session levels
    daily = d.groupby(sess).agg(h=("high", "max"), l=("low", "min"), c=("close", "last")).shift(1)
    prev = daily.reindex(sess.to_numpy())
    d["pdh"], d["pdl"], d["pdc"] = prev["h"].to_numpy(), prev["l"].to_numpy(), prev["c"].to_numpy()
    d["gap_pct"] = (d["day_open"] - d["pdc"]) / d["pdc"] * 100
    pp = (d["pdh"] + d["pdl"] + d["pdc"]) / 3
    rg = d["pdh"] - d["pdl"]
    bc = (d["pdh"] + d["pdl"]) / 2
    tc = 2 * pp - bc
    d["pp"], d["r1"], d["s1"] = pp, 2 * pp - d["pdl"], 2 * pp - d["pdh"]
    d["r2"], d["s2"] = pp + rg, pp - rg
    d["cpr_top"], d["cpr_bot"] = np.maximum(tc, bc), np.minimum(tc, bc)

    # swing structure (confirmed pivots only)
    for name, ser, is_high in (("sw_hi", h, True), ("sw_lo", l, False)):
        s = swing_points(ser, cfg.swing_left, cfg.swing_right, is_high)
        d[name], d[f"{name}_pos"] = s["level"], s["pos"]
        d[f"{name}_prev"], d[f"{name}_prev_pos"] = s["prev_level"], s["prev_pos"]
        d[f"{name}_new"] = s["new"]

    d = d.join(volume_profile(d, sess, cfg.profile_bin_pct, cfg.profile_value_area))
    d["session"] = sess
    d.attrs.update(has_volume=has_vol, bar_minutes=bar_minutes)
    return d
