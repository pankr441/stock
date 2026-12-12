"""Candlestick pattern detection (vectorised, causal: a pattern is flagged on its LAST candle).

38 patterns. The original 10 ("core") drive the signal engine. The other 28 are always detected and shown, but only
feed signals when enabled via `PatternConfig.extra` - the pattern study (pattern_stats.py) tests which of them
actually predict anything on a given instrument before they are allowed to.
"""
import numpy as np
import pandas as pd

from config import PatternConfig

# name -> (direction, strength 0-1, explanation shown on the chart)
PATTERNS: dict[str, tuple[str, float, str]] = {
    # ---- core (used by the signal engine) ----
    "Hammer": ("bull", 0.70, "Long lower wick after a decline: sellers pushed price down but buyers took it back. Possible bottom."),
    "Bullish Engulfing": ("bull", 0.90, "A green candle's body fully covers the prior red body after a decline: buyers took control."),
    "Morning Star": ("bull", 1.00, "Big red candle, a small indecision candle, then a strong green close above the midpoint: downtrend reversing."),
    "Piercing Pattern": ("bull", 0.75, "Green candle opens at/below the prior close and closes above the midpoint of the red body."),
    "Three White Soldiers": ("bull", 1.00, "Three strong consecutive green candles with higher closes: sustained buying."),
    "Shooting Star": ("bear", 0.70, "Long upper wick after a rally: buyers were rejected at the highs. Possible top."),
    "Bearish Engulfing": ("bear", 0.90, "A red candle's body fully covers the prior green body after a rally: sellers took control."),
    "Evening Star": ("bear", 1.00, "Big green candle, a small indecision candle, then a strong red close below the midpoint: uptrend reversing."),
    "Dark Cloud Cover": ("bear", 0.75, "Red candle opens at/above the prior close and closes below the midpoint of the green body."),
    "Three Black Crows": ("bear", 1.00, "Three strong consecutive red candles with lower closes: sustained selling."),
    # ---- extended bullish ----
    "Bullish Harami": ("bull", 0.55, "A small green candle sits inside the body of a big red one: selling pressure is fading."),
    "Inverted Hammer": ("bull", 0.55, "Small body with a long upper wick after a decline: buyers tried to push higher."),
    "Dragonfly Doji": ("bull", 0.60, "Open, high and close at nearly the same level with a long lower wick after a decline: buyers rejected the lows."),
    "Bullish Abandoned Baby": ("bull", 0.90, "Red candle, a doji that gaps down, then a green candle that gaps up: a sharp sentiment flip."),
    "Three Inside Up": ("bull", 0.75, "Red candle, a small green candle inside it, then a green close above the first candle's open: reversal confirmed."),
    "Three Outside Up": ("bull", 0.80, "Red candle, a green candle that engulfs it, then a higher close: strong bullish confirmation."),
    "Bullish Kicker": ("bull", 0.85, "A long red candle followed by a longer green one that opens at/above the red open: sudden change of mind."),
    "Tweezer Bottom": ("bull", 0.55, "Two candles with matching lows after a decline: the market found support."),
    "Rising Three Methods": ("bull", 0.70, "Long green candle, three small red candles inside its range, then another long green close above its high: uptrend continues."),
    "Concealing Baby Swallow": ("bull", 0.70, "Two long red candles, a gap-down small candle, then a red candle engulfing it: selling is exhausted."),
    "Mat Hold": ("bull", 0.70, "Long green candle, a gap up, three small candles holding above its midpoint, then a long green close above its high."),
    "Bullish Separating Lines": ("bull", 0.55, "A red candle followed by a green one opening at the same level: the uptrend resumes after a pause."),
    "Bullish Belt Hold": ("bull", 0.60, "A long green candle that opens at its low after a decline: strong buying from the first minute."),
    "Bullish Three-Line Strike": ("bull", 0.60, "Three rising green candles, then a long red one that undoes them: usually a pause before the rise resumes."),
    "Ladder Bottom": ("bull", 0.70, "Three falling long red candles, a small candle, then a long green candle: the decline is ending."),
    "Meeting Lines": ("bull", 0.55, "A long red candle then a long green one opening lower but closing at the same price: selling flipped to buying."),
    # ---- extended bearish ----
    "Bearish Harami": ("bear", 0.55, "A small red candle sits inside the body of a big green one: buying pressure is fading."),
    "Hanging Man": ("bear", 0.55, "Small body with a long lower wick after a rally: selling pressure is building."),
    "Bearish Belt Hold": ("bear", 0.60, "A long red candle that opens at its high after a rally: strong selling from the first minute."),
    "Bearish Three-Line Strike": ("bear", 0.60, "Three falling red candles, then a long green one that undoes them: usually a pause before the fall resumes."),
    "Upside Gap Two Crows": ("bear", 0.65, "Long green candle, then two small red candles above it: the rally is losing steam."),
    "Bearish Doji Star": ("bear", 0.60, "A long green candle followed by a doji above it: buyers are undecided after a rally."),
    "Bearish Abandoned Baby": ("bear", 0.90, "Green candle, a doji that gaps up, then a red candle that gaps down: a sharp sentiment flip."),
    "Bearish Tweezer Top": ("bear", 0.55, "Two candles with matching highs after a rally: the market hit resistance."),
    "Bearish Kicker": ("bear", 0.85, "A long green candle followed by a longer red one that opens at/below the green open: sudden change of mind."),
    "Three Inside Down": ("bear", 0.75, "Green candle, a small red candle inside it, then a red close below the first candle's open: reversal confirmed."),
    "Three Outside Down": ("bear", 0.80, "Green candle, a red candle that engulfs it, then a lower close: strong bearish confirmation."),
    "Bearish Mat Hold": ("bear", 0.70, "Long red candle, three small green candles inside its range, then another long red close below its low: downtrend continues."),
}
CORE_PATTERNS = list(PATTERNS)[:10]
BULL_PATTERNS = [n for n, v in PATTERNS.items() if v[0] == "bull"]
BEAR_PATTERNS = [n for n, v in PATTERNS.items() if v[0] == "bear"]


def active_patterns(cfg: PatternConfig) -> list[str]:
    """Patterns allowed to influence signals: the core set plus any the user enabled after validation."""
    return CORE_PATTERNS + [n for n in cfg.extra if n in PATTERNS and n not in CORE_PATTERNS]


def detect_patterns(df: pd.DataFrame, atr: pd.Series, cfg: PatternConfig) -> pd.DataFrame:
    """Boolean column per pattern. `atr` is used to ignore insignificant (tiny) candles."""
    o, h, l, c = df["Open"], df["High"], df["Low"], df["Close"]
    body = (c - o).abs()
    rng = (h - l).replace(0, np.nan)
    upper = h - np.maximum(o, c)
    lower = np.minimum(o, c) - l
    green, red = c > o, c < o
    big = rng >= cfg.min_range_atr * atr
    lb = cfg.trend_lookback

    def down_before(k: int) -> pd.Series:   # price fell into the candle k bars ago
        return c.shift(k) < c.shift(k + lb)

    def up_before(k: int) -> pd.Series:
        return c.shift(k) > c.shift(k + lb)

    p = pd.DataFrame(index=df.index)
    wick_ok = body >= 0.05 * rng
    p["Hammer"] = big & wick_ok & (lower >= 2 * body) & (upper <= np.maximum(0.3 * body, 0.1 * rng)) & down_before(1)
    p["Shooting Star"] = big & wick_ok & (upper >= 2 * body) & (lower <= np.maximum(0.3 * body, 0.1 * rng)) & up_before(1)

    pb, pr = body.shift(1), rng.shift(1)
    prev_real = (pb >= 0.3 * pr) & (pr >= cfg.min_range_atr * atr.shift(1))
    p["Bullish Engulfing"] = (red.shift(1) & green & prev_real & big & (o <= c.shift(1)) & (c >= o.shift(1))
                              & (body > pb) & down_before(2))
    p["Bearish Engulfing"] = (green.shift(1) & red & prev_real & big & (o >= c.shift(1)) & (c <= o.shift(1))
                              & (body > pb) & up_before(2))

    b1, r1 = body.shift(2), rng.shift(2)
    mid1 = (o.shift(2) + c.shift(2)) / 2
    long1 = (b1 >= 0.6 * r1) & (r1 >= cfg.min_range_atr * atr.shift(2))
    small2 = body.shift(1) <= 0.3 * b1
    body_hi2, body_lo2 = np.maximum(o.shift(1), c.shift(1)), np.minimum(o.shift(1), c.shift(1))
    p["Morning Star"] = (red.shift(2) & long1 & small2 & (body_hi2 <= c.shift(2) + 0.1 * b1) & green
                         & (c > mid1) & big & down_before(3))
    p["Evening Star"] = (green.shift(2) & long1 & small2 & (body_lo2 >= c.shift(2) - 0.1 * b1) & red
                         & (c < mid1) & big & up_before(3))

    mid_prev = (o.shift(1) + c.shift(1)) / 2
    strong_prev = (pb >= 0.6 * pr) & prev_real
    p["Piercing Pattern"] = (red.shift(1) & strong_prev & green & big & (o <= c.shift(1))
                             & (c > mid_prev) & (c < o.shift(1)) & down_before(2))
    p["Dark Cloud Cover"] = (green.shift(1) & strong_prev & red & big & (o >= c.shift(1))
                             & (c < mid_prev) & (c > o.shift(1)) & up_before(2))

    def solid(k: int, colour: pd.Series) -> pd.Series:   # strong body, small wick on the continuation side
        return (colour.shift(k) & (body.shift(k) >= 0.5 * rng.shift(k))
                & (rng.shift(k) >= cfg.min_range_atr * atr.shift(k)))

    p["Three White Soldiers"] = (solid(0, green) & solid(1, green) & solid(2, green)
                                 & (c > c.shift(1)) & (c.shift(1) > c.shift(2))
                                 & (o >= o.shift(1)) & (o <= c.shift(1)) & (o.shift(1) >= o.shift(2)) & (o.shift(1) <= c.shift(2))
                                 & (upper <= 0.3 * body))
    p["Three Black Crows"] = (solid(0, red) & solid(1, red) & solid(2, red)
                              & (c < c.shift(1)) & (c.shift(1) < c.shift(2))
                              & (o <= o.shift(1)) & (o >= c.shift(1)) & (o.shift(1) <= o.shift(2)) & (o.shift(1) >= c.shift(2))
                              & (lower <= 0.3 * body))

    _extended(p, df, atr, cfg)
    return p[list(PATTERNS)].fillna(False).astype(bool)


def _extended(p: pd.DataFrame, df: pd.DataFrame, atr: pd.Series, cfg: PatternConfig) -> None:
    """The 28 additional patterns (blog list). Every term looks only at the current and earlier candles."""
    o, h, l, c = df["Open"], df["High"], df["Low"], df["Close"]
    body = (c - o).abs()
    rng = (h - l).replace(0, np.nan)
    upper = h - np.maximum(o, c)
    lower = np.minimum(o, c) - l
    green, red = c > o, c < o
    lb, mr = cfg.trend_lookback, cfg.min_range_atr
    big = rng >= mr * atr
    tol = 0.1 * atr                                           # "the same level"

    sh = lambda s, k: s.shift(k)
    gr = lambda k: green.shift(k, fill_value=False)
    rd = lambda k: red.shift(k, fill_value=False)
    long_ = lambda k: (sh(body, k) >= 0.6 * sh(rng, k)) & (sh(rng, k) >= mr * sh(atr, k))
    smallrel = lambda k, ref: sh(body, k) <= 0.6 * sh(body, ref)      # small compared with the long candle `ref` bars back
    doji = lambda k: sh(body, k) <= 0.1 * sh(rng, k)
    down = lambda k: c.shift(k) < c.shift(k + lb)
    up = lambda k: c.shift(k) > c.shift(k + lb)
    wick_ok = body >= 0.05 * rng
    tiny_wick = lambda w: w <= np.maximum(0.3 * body, 0.1 * rng)

    # ---- single candle
    p["Inverted Hammer"] = big & wick_ok & (upper >= 2 * body) & tiny_wick(lower) & down(1)
    p["Hanging Man"] = big & wick_ok & (lower >= 2 * body) & tiny_wick(upper) & up(1)
    p["Dragonfly Doji"] = big & (body <= 0.1 * rng) & (lower >= 0.6 * rng) & (upper <= 0.1 * rng) & down(1)
    p["Bullish Belt Hold"] = big & green & (body >= 0.6 * rng) & (lower <= 0.05 * rng) & down(1)
    p["Bearish Belt Hold"] = big & red & (body >= 0.6 * rng) & (upper <= 0.05 * rng) & up(1)

    # ---- two candles
    o1, c1, h1, l1 = o.shift(1), c.shift(1), h.shift(1), l.shift(1)
    b1 = body.shift(1)
    p["Bullish Harami"] = rd(1) & long_(1) & green & (body <= 0.5 * b1) & (o >= c1) & (c <= o1) & down(2)
    p["Bearish Harami"] = gr(1) & long_(1) & red & (body <= 0.5 * b1) & (o <= c1) & (c >= o1) & up(2)
    p["Bullish Kicker"] = rd(1) & long_(1) & green & big & (o >= o1) & (body > b1) & down(2)
    p["Bearish Kicker"] = gr(1) & long_(1) & red & big & (o <= o1) & (body > b1) & up(2)
    p["Tweezer Bottom"] = rd(1) & green & big & ((l - l1).abs() <= tol) & down(2)
    p["Bearish Tweezer Top"] = gr(1) & red & big & ((h - h1).abs() <= tol) & up(2)
    p["Bullish Separating Lines"] = rd(1) & long_(1) & green & big & ((o - o1).abs() <= tol) & up(2)
    p["Meeting Lines"] = rd(1) & long_(1) & green & (body >= 0.6 * rng) & big & (o < c1) & ((c - c1).abs() <= tol) & down(2)
    p["Bearish Doji Star"] = gr(1) & long_(1) & (body <= 0.1 * rng) & (np.minimum(o, c) >= c1) & up(2)

    # ---- three candles
    o2, c2, h2, l2 = o.shift(2), c.shift(2), h.shift(2), l.shift(2)
    mid2 = (o2 + c2) / 2
    p["Bullish Abandoned Baby"] = rd(2) & long_(2) & doji(1) & (h1 < l2) & green & big & (l > h1) & down(3)
    p["Bearish Abandoned Baby"] = gr(2) & long_(2) & doji(1) & (l1 > h2) & red & big & (h < l1) & up(3)
    p["Three Inside Up"] = (rd(2) & long_(2) & gr(1) & (o1 >= c2) & (c1 <= o2) & (c1 > mid2) & green & (c > o2) & (c > c1) & down(3))
    p["Three Inside Down"] = (gr(2) & long_(2) & rd(1) & (o1 <= c2) & (c1 >= o2) & (c1 < mid2) & red & (c < o2) & (c < c1) & up(3))
    p["Three Outside Up"] = (rd(2) & gr(1) & (o1 <= c2) & (c1 >= o2) & (body.shift(1) > body.shift(2)) & green & (c > c1) & big & down(3))
    p["Three Outside Down"] = (gr(2) & rd(1) & (o1 >= c2) & (c1 <= o2) & (body.shift(1) > body.shift(2)) & red & (c < c1) & big & up(3))
    p["Upside Gap Two Crows"] = (gr(2) & long_(2) & rd(1) & (o1 > c2) & (c1 > c2) & red & (o > o1) & (c < c1) & (c > c2) & up(3))

    # ---- four / five candles
    o3, c3 = o.shift(3), c.shift(3)
    o4, c4, h4, l4 = o.shift(4), c.shift(4), h.shift(4), l.shift(4)
    p["Concealing Baby Swallow"] = (rd(3) & long_(3) & rd(2) & long_(2) & (o1 < c2) & (body.shift(1) <= 0.5 * body.shift(2))
                                    & red & big & (o >= h1) & (c <= l1) & down(4))
    p["Bullish Three-Line Strike"] = (gr(3) & gr(2) & gr(1) & (c1 > c2) & (c2 > c3) & red & big & (o >= c1) & (c < o3) & up(4))
    p["Bearish Three-Line Strike"] = (rd(3) & rd(2) & rd(1) & (c1 < c2) & (c2 < c3) & green & big & (o <= c1) & (c > o3) & down(4))

    def inside_small(k: int, hi: pd.Series, lo: pd.Series, colour) -> pd.Series:
        return colour(k) & smallrel(k, 4) & (sh(h, k) <= hi) & (sh(l, k) >= lo)

    rising = (gr(4) & (body.shift(4) >= 0.6 * rng.shift(4)) & (rng.shift(4) >= mr * atr.shift(4))
              & inside_small(3, h4, l4, rd) & inside_small(2, h4, l4, rd) & inside_small(1, h4, l4, rd)
              & green & big & (c > h4) & up(5))
    p["Rising Three Methods"] = rising
    mid4 = (o4 + c4) / 2
    p["Mat Hold"] = (gr(4) & (body.shift(4) >= 0.6 * rng.shift(4)) & (rng.shift(4) >= mr * atr.shift(4))
                     & (o3 > c4) & smallrel(3, 4) & smallrel(2, 4) & smallrel(1, 4)
                     & (c3 > c2) & (c2 > c1) & (np.minimum(c1, c2) > mid4) & green & big & (c > h4) & up(5))
    p["Bearish Mat Hold"] = (rd(4) & (body.shift(4) >= 0.6 * rng.shift(4)) & (rng.shift(4) >= mr * atr.shift(4))
                             & inside_small(3, h4, l4, gr) & inside_small(2, h4, l4, gr) & inside_small(1, h4, l4, gr)
                             & red & big & (c < l4) & down(5))
    p["Ladder Bottom"] = (rd(4) & long_(4) & rd(3) & long_(3) & rd(2) & long_(2) & (c3 < c4) & (c2 < c3)
                          & (body.shift(1) <= 0.5 * body.shift(2)) & green & big & (c > h1) & down(5))


def pattern_strength(p: pd.DataFrame, names: list[str] | None = None) -> pd.DataFrame:
    """Per bar: strongest bullish / bearish pattern name and its strength (0 if none).

    `names` limits which patterns count (default: the core set, i.e. the original engine behaviour)."""
    allowed = set(names if names is not None else CORE_PATTERNS)
    out = pd.DataFrame(index=p.index)
    for side, side_names in (("bull", BULL_PATTERNS), ("bear", BEAR_PATTERNS)):
        use = [n for n in side_names if n in allowed]
        strengths = pd.DataFrame({n: p[n] * PATTERNS[n][1] for n in use})
        out[f"pat_{side}_strength"] = strengths.max(axis=1)
        best = strengths.idxmax(axis=1)
        out[f"pat_{side}_name"] = best.where(out[f"pat_{side}_strength"] > 0, "")
    return out


def pattern_events(df: pd.DataFrame, p: pd.DataFrame) -> pd.DataFrame:
    """Long-form list of detected patterns for charting/tables."""
    rows = []
    for name in p.columns:
        direction, _, text = PATTERNS[name]
        for ts in p.index[p[name]]:
            rows.append({"time": ts, "pattern": name, "direction": direction, "explanation": text,
                         "high": df.at[ts, "High"], "low": df.at[ts, "Low"]})
    if not rows:
        return pd.DataFrame(columns=["time", "pattern", "direction", "explanation", "high", "low"])
    return pd.DataFrame(rows).sort_values("time").reset_index(drop=True)
