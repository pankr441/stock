"""Candlestick pattern detection (vectorised, causal: a pattern is flagged on its LAST candle).

45 patterns. The original 10 ("core") drive the signal engine. The rest are always detected and shown, but only
feed signals when enabled via `PatternConfig.extra` - the pattern study (pattern_stats.py) tests which of them
actually predict anything on a given instrument before they are allowed to. Neutral patterns (doji, spinning top)
are shown and never open a trade.
"""
import numpy as np
import pandas as pd

from config import PatternConfig

# name -> (direction, strength 0-1, explanation shown when the pattern is hovered)
# "flat" is indecision: drawn on the chart, never a buy or a sell by itself.
PATTERNS: dict[str, tuple[str, float, str]] = {
    # ---- core (used by the signal engine) ----
    "Hammer": ("bull", 0.70, "What: after a fall, a small body near the high and a lower wick at least twice the body. Sellers pushed price down and buyers took it back. Next: a later close above this high supports a call. A close under this low cancels it. Not a guarantee."),
    "Bullish Engulfing": ("bull", 0.90, "What: after a fall, a green body fully covers the prior red body. Buyers took the whole prior candle. Next: a close above this pattern high supports a call. A close back inside the red candle cancels it."),
    "Morning Star": ("bull", 1.00, "What: a long red candle, a small indecision candle, then a strong green close back through the midpoint of the red candle. Next: the reversal is only counted once this third candle has closed. A close under the pattern low cancels it."),
    "Piercing Pattern": ("bull", 0.75, "What: after a fall, a green candle opens at or below the prior close and closes above the midpoint of that red body, but not above its open. Next: a further green close supports a call. A close under this low cancels it."),
    "Three White Soldiers": ("bull", 1.00, "What: three long green candles in a row, each closing higher, after a decline. Sustained buying. Next: it can keep rising, but a late entry after a long run often stalls. A close under the third candle's open weakens it."),
    "Shooting Star": ("bear", 0.70, "What: after a rally, a small body near the low and an upper wick at least twice the body. Buyers were rejected at the high. Next: a later close under this low supports a put. A close above this high cancels it."),
    "Bearish Engulfing": ("bear", 0.90, "What: after a rally, a red body fully covers the prior green body. Sellers took the whole prior candle. Next: a close under this pattern low supports a put. A close back inside the green candle cancels it."),
    "Evening Star": ("bear", 1.00, "What: a long green candle, a small indecision candle, then a strong red close back through the midpoint of the green candle. Next: the reversal is only counted once this third candle has closed. A close above the pattern high cancels it."),
    "Dark Cloud Cover": ("bear", 0.75, "What: after a rally, a red candle opens at or above the prior close and closes below the midpoint of that green body, but not below its open. Next: a further red close supports a put. A close above this high cancels it."),
    "Three Black Crows": ("bear", 1.00, "What: three long red candles in a row, each closing lower, after a rally. Sustained selling. Next: it can keep falling, but a late entry after a long drop often bounces. A close above the third candle's open weakens it."),
    # ---- extended bullish ----
    "Bullish Harami": ("bull", 0.55, "What: after a fall, a small green body sits inside a long red body. Selling is slowing, not reversed. Next: wait for a green close above the red candle's high before a call. The pattern alone is weak."),
    "Inverted Hammer": ("bull", 0.55, "What: after a fall, a small body near the low with a long upper wick. Buyers tried to push higher and were not fully rejected. Next: a close above this high supports a call. A close under this low cancels it."),
    "Dragonfly Doji": ("bull", 0.60, "What: after a fall, open, high and close sit together and the lower wick is most of the candle. Buyers rejected the low. Next: a green close above this high supports a call. A close under this low cancels it."),
    "Bullish Abandoned Baby": ("bull", 0.90, "What: a red candle, a doji that gaps below it, then a green candle that gaps above the doji. A sharp flip in mood. Next: the call case is the gap holding. A close back into the doji cancels it."),
    "Three Inside Up": ("bull", 0.75, "What: a long red candle, a small green candle inside it that closes past its midpoint, then a green close above the red candle's open. Next: that third close is the confirmation. A close back under the red open cancels it."),
    "Three Outside Up": ("bull", 0.80, "What: a red candle, a green candle that engulfs it, then another green close above that engulfing candle. Next: the third close confirms the reversal. A close under the engulfing candle's open cancels it."),
    "Bullish Kicker": ("bull", 0.85, "What: a long red candle, then a longer green candle that opens at or above the red open. Buyers changed their mind immediately. Next: holding above the green open supports a call. A close back under that open cancels it."),
    "Tweezer Bottom": ("bull", 0.55, "What: after a fall, two candles share the same low. The market found a floor. Next: a green close above the pair supports a call. A close under that shared low cancels it."),
    "Rising Three Methods": ("bull", 0.70, "What: a long green candle, three small red candles that stay inside its range, then a green close above its high. The uptrend paused and resumed. Next: that breakout close is the continuation. A close back inside the first candle cancels it."),
    "Concealing Baby Swallow": ("bull", 0.70, "What: two long red candles, a small gap-down candle, then a red candle that engulfs that small one. Selling is exhausting itself. Next: a green close above the pattern supports a call. Another long red close means the fall is not done."),
    "Mat Hold": ("bull", 0.70, "What: a long green candle, a gap up, three small candles that hold above its midpoint, then a green close above its high. Next: that breakout close continues the rise. A close under the first candle's midpoint cancels it."),
    "Bullish Separating Lines": ("bull", 0.55, "What: in an uptrend, a red candle is followed by a green candle that opens at the same price. The pause failed. Next: holding above that shared open supports a call. A close under it cancels it."),
    "Bullish Belt Hold": ("bull", 0.60, "What: after a fall, a long green candle opens at its low, so buying started immediately. Next: a close above this high supports a call. A close under this open cancels it."),
    "Bullish Three-Line Strike": ("bull", 0.60, "What: three rising green candles, then one long red candle that erases them. Usually a pause, not a reversal. Next: a green close back above the red candle supports the rise continuing. A close under the red candle's low means the pause became a reversal."),
    "Ladder Bottom": ("bull", 0.70, "What: three long red candles stepping down, a small candle, then a long green candle. The decline is running out of sellers. Next: a close above the green candle supports a call. A close under the small candle's low cancels it."),
    "Meeting Lines": ("bull", 0.55, "What: a long red candle, then a long green candle that opens lower and closes at the same price. Selling flipped to buying at one level. Next: a close above that shared price supports a call. A close under the green candle's low cancels it."),
    # ---- extended bearish ----
    "Bearish Harami": ("bear", 0.55, "What: after a rally, a small red body sits inside a long green body. Buying is slowing, not reversed. Next: wait for a red close under the green candle's low before a put. The pattern alone is weak."),
    "Hanging Man": ("bear", 0.55, "What: after a rally, a small body near the high and a long lower wick, the same shape as a hammer. Selling showed up at the top. Next: a close under this low supports a put. A close above this high cancels it."),
    "Bearish Belt Hold": ("bear", 0.60, "What: after a rally, a long red candle opens at its high, so selling started immediately. Next: a close under this low supports a put. A close above this open cancels it."),
    "Bearish Three-Line Strike": ("bear", 0.60, "What: three falling red candles, then one long green candle that erases them. Usually a pause, not a reversal. Next: a red close back under the green candle supports the fall continuing. A close above the green candle's high means the pause became a reversal."),
    "Upside Gap Two Crows": ("bear", 0.65, "What: a long green candle, then two small red candles that gap above it and the second closes inside the first. The rally is losing buyers. Next: a close under the green candle's high supports a put. A close above both red candles cancels it."),
    "Bearish Doji Star": ("bear", 0.60, "What: a long green candle followed by a doji that sits above it. Buyers stalled. Next: a red close under the doji supports a put. A close above the doji high cancels it."),
    "Bearish Abandoned Baby": ("bear", 0.90, "What: a green candle, a doji that gaps above it, then a red candle that gaps below the doji. A sharp flip in mood. Next: the put case is the gap holding. A close back into the doji cancels it."),
    "Bearish Tweezer Top": ("bear", 0.55, "What: after a rally, two candles share the same high. The market hit a ceiling. Next: a red close under the pair supports a put. A close above that shared high cancels it."),
    "Bearish Kicker": ("bear", 0.85, "What: a long green candle, then a longer red candle that opens at or below the green open. Sellers changed their mind immediately. Next: holding under the red open supports a put. A close back above that open cancels it."),
    "Three Inside Down": ("bear", 0.75, "What: a long green candle, a small red candle inside it that closes past its midpoint, then a red close under the green candle's open. Next: that third close is the confirmation. A close back above the green open cancels it."),
    "Three Outside Down": ("bear", 0.80, "What: a green candle, a red candle that engulfs it, then another red close under that engulfing candle. Next: the third close confirms the reversal. A close above the engulfing candle's open cancels it."),
    "Bearish Mat Hold": ("bear", 0.70, "What: a long red candle, three small green candles inside its range, then a red close under its low. The downtrend paused and resumed. Next: that breakdown close is the continuation. A close back inside the first candle cancels it."),
    # ---- from the NIFTY candlestick spec: indecision, momentum, and the missing continuation ----
    "Standard Doji": ("flat", 0.0, "What: open and close are almost the same, with wicks on both sides. Buyers and sellers are tied. Next: no trade from this candle alone. A later close above the high or under the low is what picks the direction."),
    "Long-Legged Doji": ("flat", 0.0, "What: open and close are almost the same, near the middle, with long wicks both ways. The session went far in both directions and settled nowhere. Next: no trade until price closes outside this high or low and the next candle follows."),
    "Gravestone Doji": ("bear", 0.60, "What: after a rally, open, close and low sit together and the upper wick is most of the candle. Buyers were rejected. Next: a red close under this low supports a put. A close above this high cancels it."),
    "Spinning Top": ("flat", 0.0, "What: a small body with a wick on both sides. The market is pausing, not choosing. Next: no trade until a candle closes clearly above this high or under this low."),
    "Bullish Marubozu": ("bull", 0.65, "What: a long green candle with almost no wicks. Buyers controlled the whole candle. Next: it supports a call only if price is breaking out with the trend, not if it is already extended. A close under this open cancels the momentum."),
    "Bearish Marubozu": ("bear", 0.65, "What: a long red candle with almost no wicks. Sellers controlled the whole candle. Next: it supports a put only if price is breaking down with the trend, not if it is already extended. A close above this open cancels the momentum."),
    "Falling Three Methods": ("bear", 0.70, "What: a long red candle, three small candles that stay inside its range, then a red close under its low. The downtrend paused and resumed. Next: that breakdown close is the continuation. A close back inside the first candle cancels it."),
}
CORE_PATTERNS = list(PATTERNS)[:10]
BULL_PATTERNS = [n for n, v in PATTERNS.items() if v[0] == "bull"]
BEAR_PATTERNS = [n for n, v in PATTERNS.items() if v[0] == "bear"]
# The last candle of these is already the confirming close, so they count on their own bar.
ALREADY_CONFIRMED = {
    "Morning Star", "Evening Star", "Three White Soldiers", "Three Black Crows",
    "Three Inside Up", "Three Inside Down", "Three Outside Up", "Three Outside Down",
    "Rising Three Methods", "Falling Three Methods",
}


def pattern_catalog() -> dict:
    """Candles plus swing patterns. Chart labels, Candle info, and the score all read this."""
    from chart_patterns import CHART_PATTERNS
    return {**PATTERNS, **CHART_PATTERNS}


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

    # Indecision and momentum candles, plus the bearish mirror of Rising Three Methods.
    doji_body = body <= 0.1 * rng
    both_long = (upper >= 0.35 * rng) & (lower >= 0.35 * rng)
    p["Standard Doji"] = big & doji_body & (upper >= 0.15 * rng) & (lower >= 0.15 * rng) & ~both_long
    p["Long-Legged Doji"] = big & doji_body & (upper >= 0.35 * rng) & (lower >= 0.35 * rng)
    p["Gravestone Doji"] = big & doji_body & (upper >= 0.6 * rng) & (lower <= 0.1 * rng) & up(1)
    p["Spinning Top"] = big & (body > 0.1 * rng) & (body <= 0.35 * rng) & (upper >= 0.25 * rng) & (lower >= 0.25 * rng)
    p["Bullish Marubozu"] = big & green & (body >= 0.9 * rng)
    p["Bearish Marubozu"] = big & red & (body >= 0.9 * rng)

    def inside_any(k: int) -> pd.Series:
        return smallrel(k, 4) & (sh(h, k) <= h4) & (sh(l, k) >= l4)

    p["Falling Three Methods"] = (rd(4) & (body.shift(4) >= 0.6 * rng.shift(4)) & (rng.shift(4) >= mr * atr.shift(4))
                                  & inside_any(3) & inside_any(2) & inside_any(1)
                                  & red & big & (c < l4) & down(5))


def confirmed_flags(df: pd.DataFrame, pats: pd.DataFrame) -> pd.DataFrame:
    """Copy used by the score. A candle pattern counts only after confirmation.

    Single- and two-candle patterns count on the next bar, and only when that close is beyond
    the pattern high (bull) or low (bear). Patterns whose own last candle is the confirmation
    stay on that bar. Flat patterns never count. The chart still shows the raw flags.
    """
    bull_ok = (df["Close"] > df["High"].shift(1)).fillna(False)
    bear_ok = (df["Close"] < df["Low"].shift(1)).fillna(False)
    out = pats.copy()
    for name in pats.columns:
        spec = PATTERNS.get(name)
        if spec is None or spec[0] == "flat":
            if name in out:
                out[name] = False
            continue
        if name in ALREADY_CONFIRMED:
            continue
        prev = pats[name].shift(1, fill_value=False).astype(bool)
        out[name] = prev & (bull_ok if spec[0] == "bull" else bear_ok)
    return out


def pattern_strength(p: pd.DataFrame, names: list[str] | None = None) -> pd.DataFrame:
    """Per bar: strongest bullish / bearish pattern name and its strength (0 if none).

    `names` limits which patterns count (default: the core set, i.e. the original engine behaviour)."""
    catalog = pattern_catalog()
    allowed = set(names if names is not None else CORE_PATTERNS)
    out = pd.DataFrame(index=p.index)
    for side in ("bull", "bear"):
        use = [n for n, spec in catalog.items() if spec[0] == side and n in allowed and n in p.columns]
        if not use:
            out[f"pat_{side}_strength"] = 0.0
            out[f"pat_{side}_name"] = ""
            continue
        strengths = pd.DataFrame({n: p[n].astype(float) * catalog[n][1] for n in use}, index=p.index)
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
