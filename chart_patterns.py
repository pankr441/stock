"""Swing patterns, flagged on the breakout candle only.

A pivot is known `W` bars after it prints, so a flag on bar t never uses a later bar.
The breakout close is the confirmation: these names are not shifted again.
"""
import numpy as np
import pandas as pd

# name -> (direction, strength, explanation). Strength is one vote inside the pattern factor.
CHART_PATTERNS: dict[str, tuple[str, float, str]] = {
    "Bull Flag": ("bull", 0.65, "What: price runs up fast, then drifts down a little. Next: buy a call when a candle closes above that small drift. If price falls back, skip it."),
    "Bear Flag": ("bear", 0.65, "What: price drops fast, then drifts up a little. Next: buy a put when a candle closes under that small drift. If price climbs back, skip it."),
    "Bullish Pennant": ("bull", 0.65, "What: price runs up fast, then squeezes into a small point. Next: buy a call when a candle closes above the point. If price falls back inside, skip it."),
    "Bearish Pennant": ("bear", 0.65, "What: price drops fast, then squeezes into a small point. Next: buy a put when a candle closes under the point. If price climbs back inside, skip it."),
    "Double Top": ("bear", 0.75, "What: price hits the same high twice and fails both times. Next: buy a put when a candle closes under the dip between those highs. If price climbs back over the dip, skip it."),
    "Double Bottom": ("bull", 0.75, "What: price hits the same low twice and holds both times. Next: buy a call when a candle closes above the bounce between those lows. If price falls back under the bounce, skip it."),
    "Head and Shoulders": ("bear", 0.80, "What: three peaks. The middle peak is the tallest. Next: buy a put when a candle closes under the low after that tall peak. If price climbs back over it, skip it."),
    "Inverse Head and Shoulders": ("bull", 0.80, "What: three dips. The middle dip is the deepest. Next: buy a call when a candle closes above the high after that deep dip. If price falls back under it, skip it."),
    "Ascending Triangle": ("bull", 0.70, "What: the top is flat and the lows keep climbing. Buyers are pushing on a ceiling. Next: buy a call when a candle closes above that flat top. If price falls back under it, skip it."),
    "Descending Triangle": ("bear", 0.70, "What: the bottom is flat and the highs keep falling. Sellers are pushing on a floor. Next: buy a put when a candle closes under that flat bottom. If price climbs back over it, skip it."),
    "Symmetrical Triangle Up": ("bull", 0.60, "What: the range gets narrower until it is a point. Next: buy a call when a candle closes above the point. If price falls back inside, skip it."),
    "Symmetrical Triangle Down": ("bear", 0.60, "What: the range gets narrower until it is a point. Next: buy a put when a candle closes under the point. If price climbs back inside, skip it."),
    "Rising Wedge": ("bear", 0.70, "What: price climbs, but the range gets tighter as it goes. Next: buy a put when a candle closes under the lower line. If price climbs back over it, skip it."),
    "Falling Wedge": ("bull", 0.70, "What: price falls, but the range gets tighter as it goes. Next: buy a call when a candle closes above the upper line. If price falls back under it, skip it."),
    "Rectangle Breakout": ("bull", 0.60, "What: price bounces between a flat top and a flat bottom. Next: buy a call when a candle closes above the top. If price falls back inside the box, skip it."),
    "Rectangle Breakdown": ("bear", 0.60, "What: price bounces between a flat top and a flat bottom. Next: buy a put when a candle closes under the bottom. If price climbs back inside the box, skip it."),
}

# Pictures use the same candle scale as the candlestick shapes: 100 is the top.
SHAPES: dict[str, tuple] = {
    "Bull Flag": ((22, 78, 16, 74), (68, 74, 58, 62), (60, 66, 52, 56), (54, 60, 48, 50), (58, 92, 54, 88)),
    "Bear Flag": ((78, 84, 22, 26), (34, 48, 30, 44), (40, 54, 36, 50), (46, 60, 42, 56), (50, 56, 12, 16)),
    "Bullish Pennant": ((20, 76, 14, 72), (66, 74, 48, 54), (58, 64, 52, 56), (54, 60, 54, 58), (60, 92, 56, 88)),
    "Bearish Pennant": ((80, 86, 24, 28), (36, 52, 30, 40), (40, 48, 34, 42), (42, 46, 38, 44), (40, 44, 12, 16)),
    "Double Top": ((30, 86, 24, 80), (70, 78, 36, 42), (40, 86, 34, 80), (74, 80, 20, 24)),
    "Double Bottom": ((70, 78, 16, 22), (30, 64, 24, 58), (62, 70, 16, 22), (28, 80, 22, 76)),
    "Head and Shoulders": ((28, 62, 22, 56), (48, 56, 30, 36), (34, 90, 28, 84), (52, 60, 34, 40), (36, 64, 28, 58), (60, 68, 18, 22)),
    "Inverse Head and Shoulders": ((72, 80, 40, 46), (50, 66, 44, 60), (66, 74, 12, 18), (48, 64, 42, 58), (64, 72, 38, 44), (40, 84, 34, 80)),
    "Ascending Triangle": ((40, 78, 20, 70), (62, 78, 36, 70), (56, 78, 48, 72), (64, 92, 60, 88)),
    "Descending Triangle": ((60, 80, 24, 32), (40, 64, 24, 36), (48, 52, 24, 30), (36, 42, 8, 12)),
    "Symmetrical Triangle Up": ((30, 84, 24, 76), (64, 72, 36, 44), (48, 66, 44, 58), (52, 60, 50, 56), (58, 90, 54, 86)),
    "Symmetrical Triangle Down": ((70, 78, 18, 26), (36, 64, 30, 56), (52, 58, 38, 44), (48, 52, 42, 46), (44, 48, 12, 16)),
    "Rising Wedge": ((24, 48, 16, 42), (40, 62, 32, 56), (52, 74, 46, 68), (64, 80, 58, 66), (60, 68, 20, 26)),
    "Falling Wedge": ((76, 84, 54, 60), (60, 68, 42, 48), (48, 56, 32, 38), (36, 46, 24, 30), (40, 88, 36, 84)),
    "Rectangle Breakout": ((28, 74, 22, 68), (62, 74, 26, 32), (30, 74, 24, 68), (60, 74, 28, 34), (66, 92, 62, 88)),
    "Rectangle Breakdown": ((72, 78, 28, 34), (34, 74, 28, 68), (70, 76, 28, 34), (36, 74, 30, 66), (32, 40, 10, 14)),
}

_UP, _DN, _GUIDE = "#22c55e", "#ef4444", "#64748b"
# Each picture is guide lines, then the price path. y grows downward.
_PICTURES: dict[str, tuple] = {
    "Bull Flag": (([(78, 32), (168, 58)], [(98, 56), (188, 82)]), [(28, 124), (78, 28), (120, 50), (155, 42), (188, 68), (268, 18)], True),
    "Bear Flag": (([(78, 118), (168, 92)], [(98, 94), (188, 68)]), [(28, 26), (78, 122), (120, 100), (155, 108), (188, 82), (268, 132)], False),
    "Bullish Pennant": (([(78, 30), (175, 58)], [(78, 82), (175, 66)]), [(28, 124), (78, 34), (115, 74), (145, 54), (175, 64), (268, 18)], True),
    "Bearish Pennant": (([(78, 120), (175, 92)], [(78, 68), (175, 84)]), [(28, 26), (78, 116), (115, 76), (145, 96), (175, 86), (268, 132)], False),
    "Double Top": (([(90, 96), (250, 96)],), [(24, 120), (90, 32), (155, 96), (215, 32), (286, 126)], False),
    "Double Bottom": (([(90, 54), (250, 54)],), [(24, 30), (90, 118), (155, 54), (215, 118), (286, 24)], True),
    "Head and Shoulders": (([(108, 100), (230, 100)],), [(18, 108), (62, 58), (108, 100), (165, 26), (222, 100), (268, 60), (304, 124)], False),
    "Inverse Head and Shoulders": (([(108, 50), (230, 50)],), [(18, 42), (62, 92), (108, 50), (165, 124), (222, 50), (268, 90), (304, 26)], True),
    "Ascending Triangle": (([(36, 40), (210, 40)], [(36, 122), (210, 72)]), [(36, 100), (80, 46), (120, 108), (165, 44), (205, 78), (275, 18)], True),
    "Descending Triangle": (([(36, 36), (210, 86)], [(36, 112), (210, 112)]), [(36, 50), (80, 104), (125, 42), (165, 108), (205, 70), (275, 132)], False),
    "Symmetrical Triangle Up": (([(30, 28), (205, 70)], [(30, 124), (205, 82)]), [(30, 80), (75, 36), (120, 110), (165, 62), (205, 78), (278, 20)], True),
    "Symmetrical Triangle Down": (([(30, 28), (205, 70)], [(30, 124), (205, 82)]), [(30, 70), (75, 36), (120, 112), (165, 64), (205, 80), (278, 130)], False),
    "Rising Wedge": (([(30, 88), (205, 36)], [(30, 126), (205, 68)]), [(30, 112), (80, 70), (125, 100), (170, 52), (205, 72), (275, 128)], False),
    "Falling Wedge": (([(30, 28), (205, 78)], [(30, 64), (205, 102)]), [(30, 40), (80, 78), (125, 48), (170, 96), (205, 74), (275, 22)], True),
    "Rectangle Breakout": (([(40, 42), (210, 42)], [(40, 112), (210, 112)], [(40, 42), (40, 112)], [(210, 42), (210, 112)]), [(40, 78), (85, 48), (130, 106), (175, 48), (210, 100), (275, 18)], True),
    "Rectangle Breakdown": (([(40, 42), (210, 42)], [(40, 112), (210, 112)], [(40, 42), (40, 112)], [(210, 42), (210, 112)]), [(40, 72), (85, 48), (130, 106), (175, 50), (210, 104), (275, 132)], False),
}


def picture(name: str) -> str:
    """A small chart of the swing pattern. Empty string for candle-only names."""
    spec = _PICTURES.get(name)
    if not spec:
        return ""
    guides, price, up = spec
    color = _UP if up else _DN
    parts = ['<rect width="320" height="150" rx="12" fill="#151a24"/>']
    for x in (80, 160, 240):
        parts.append(f'<line x1="{x}" y1="14" x2="{x}" y2="136" stroke="#243044" stroke-width="1"/>')
    for y in (48, 96):
        parts.append(f'<line x1="16" y1="{y}" x2="304" y2="{y}" stroke="#243044" stroke-width="1"/>')
    for guide in guides:
        pts = " ".join(f"{x:.0f},{y:.0f}" for x, y in guide)
        parts.append(f'<polyline points="{pts}" fill="none" stroke="{_GUIDE}" stroke-width="1.6" stroke-dasharray="5 4" stroke-linecap="round"/>')
    pts = " ".join(f"{x:.0f},{y:.0f}" for x, y in price)
    parts.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2.8" stroke-linejoin="round" stroke-linecap="round"/>')
    x, y = price[-1]
    parts.append(f'<circle cx="{x}" cy="{y}" r="4.5" fill="{color}"/>')
    label = "breaks up" if up else "breaks down"
    parts.append(f'<text x="16" y="22" fill="{color}" font-size="13" font-family="Segoe UI, sans-serif">{label}</text>')
    return f'<svg xmlns="http://www.w3.org/2000/svg" width="100%" height="150" viewBox="0 0 320 150" preserveAspectRatio="xMidYMid meet">{"".join(parts)}</svg>'


W = 3
_FRESH = 12


def detect_chart_patterns(df: pd.DataFrame) -> pd.DataFrame:
    """Boolean column per swing pattern. Empty frames stay all false."""
    n = len(df)
    flags = {name: np.zeros(n, dtype=bool) for name in CHART_PATTERNS}
    if n < 2 * W + 3:
        return pd.DataFrame(flags, index=df.index)
    h = df["High"].to_numpy(float)
    l = df["Low"].to_numpy(float)
    c = df["Close"].to_numpy(float)
    atr = pd.Series(h - l).rolling(14, min_periods=5).mean().to_numpy()
    ph: list[tuple[int, float]] = []
    pl: list[tuple[int, float]] = []
    for t in range(n):
        i = t - W
        if i >= W:
            if h[i] > h[i - W:i].max() and h[i] > h[i + 1:i + W + 1].max():
                ph.append((i, h[i]))
            if l[i] < l[i - W:i].min() and l[i] < l[i + 1:i + W + 1].min():
                pl.append((i, l[i]))
        ph = [p for p in ph if p[0] >= t - 50]
        pl = [p for p in pl if p[0] >= t - 50]
        name = _match(h, l, c, atr, t, ph, pl)
        if name:
            flags[name][t] = True
    return pd.DataFrame(flags, index=df.index)


def _tol(atr, t, h, l) -> float:
    # The breakout bar is often the widest candle, so tolerance uses the bar before it.
    j = t - 1 if t else t
    a = atr[j] if j < len(atr) and np.isfinite(atr[j]) and atr[j] > 0 else (h[t] - l[t])
    return max(float(a) * 0.55, 0.05)


def _cross(c, t, level, known_from, down: bool) -> bool:
    if t < known_from or t > known_from + _FRESH:
        return False
    through = c[t] < level if down else c[t] > level
    if not through:
        return False
    if t == known_from:
        return True
    prev = c[t - 1] < level if down else c[t - 1] > level
    return not (prev and t - 1 >= known_from)


def _match(h, l, c, atr, t, ph, pl) -> str | None:
    if t < 1:
        return None
    tol = _tol(atr, t, h, l)
    name = _reversal(c, t, ph, pl, tol)
    if name:
        return name
    name = _bounds(c, t, ph, pl, tol)
    if name:
        return name
    return _flag(h, l, c, atr, t, ph, pl)


def _reversal(c, t, ph, pl, tol) -> str | None:
    if len(ph) >= 3 and len(pl) >= 2:
        left, head, right = ph[-3], ph[-2], ph[-1]
        if head[1] > left[1] + tol * 0.5 and head[1] > right[1] + tol * 0.5 and abs(left[1] - right[1]) <= tol * 1.6:
            left_dip = [p for p in pl if left[0] < p[0] < head[0]]
            right_dip = [p for p in pl if head[0] < p[0] < right[0]]
            if left_dip and right_dip and _cross(c, t, right_dip[-1][1], right[0] + W, True):
                return "Head and Shoulders"
    if len(pl) >= 3 and len(ph) >= 2:
        left, head, right = pl[-3], pl[-2], pl[-1]
        if head[1] < left[1] - tol * 0.5 and head[1] < right[1] - tol * 0.5 and abs(left[1] - right[1]) <= tol * 1.6:
            left_bump = [p for p in ph if left[0] < p[0] < head[0]]
            right_bump = [p for p in ph if head[0] < p[0] < right[0]]
            if left_bump and right_bump and _cross(c, t, right_bump[-1][1], right[0] + W, False):
                return "Inverse Head and Shoulders"
    if len(ph) >= 2 and pl:
        a, b = ph[-2], ph[-1]
        dips = [p for p in pl if a[0] < p[0] < b[0]]
        lows_flat = len(pl) >= 2 and abs(pl[-1][1] - pl[-2][1]) <= tol
        if dips and not lows_flat and abs(a[1] - b[1]) <= tol and min(a[1], b[1]) - dips[-1][1] > tol:
            if _cross(c, t, dips[-1][1], b[0] + W, True):
                return "Double Top"
    if len(pl) >= 2 and ph:
        a, b = pl[-2], pl[-1]
        bumps = [p for p in ph if a[0] < p[0] < b[0]]
        highs_flat = len(ph) >= 2 and abs(ph[-1][1] - ph[-2][1]) <= tol
        if bumps and not highs_flat and abs(a[1] - b[1]) <= tol and bumps[-1][1] - max(a[1], b[1]) > tol:
            if _cross(c, t, bumps[-1][1], b[0] + W, False):
                return "Double Bottom"
    return None


def _bounds(c, t, ph, pl, tol) -> str | None:
    if len(ph) < 2 or len(pl) < 2:
        return None
    h1, h2 = ph[-2], ph[-1]
    l1, l2 = pl[-2], pl[-1]
    if max(h2[0], l2[0]) < t - 40:
        return None
    flat_h = abs(h1[1] - h2[1]) <= tol
    flat_l = abs(l1[1] - l2[1]) <= tol
    higher_h = h2[1] > h1[1] + tol * 0.45
    lower_h = h2[1] < h1[1] - tol * 0.45
    higher_l = l2[1] > l1[1] + tol * 0.45
    lower_l = l2[1] < l1[1] - tol * 0.45
    span1, span2 = abs(h1[1] - l1[1]), abs(h2[1] - l2[1])
    tight = span1 > tol and span2 < span1 * 0.85
    known = max(h2[0], l2[0]) + W
    if t > known + _FRESH:
        return None
    ceil, floor = max(h1[1], h2[1]), min(l1[1], l2[1])
    if higher_h and higher_l and tight and _cross(c, t, l2[1], known, True):
        return "Rising Wedge"
    if lower_h and lower_l and tight and _cross(c, t, h2[1], known, False):
        return "Falling Wedge"
    if flat_h and higher_l and not flat_l and _cross(c, t, ceil, known, False):
        return "Ascending Triangle"
    if flat_l and lower_h and not flat_h and _cross(c, t, floor, known, True):
        return "Descending Triangle"
    if lower_h and higher_l and _cross(c, t, h2[1], known, False):
        return "Symmetrical Triangle Up"
    if lower_h and higher_l and _cross(c, t, l2[1], known, True):
        return "Symmetrical Triangle Down"
    if flat_h and flat_l and span1 > tol * 1.5 and abs(span1 - span2) <= span1 * 0.4:
        if _cross(c, t, ceil, known, False):
            return "Rectangle Breakout"
        if _cross(c, t, floor, known, True):
            return "Rectangle Breakdown"
    return None


def _flag(h, l, c, atr, t, ph, pl) -> str | None:
    if ph:
        hi = ph[-1]
        lows = [p for p in pl if p[0] < hi[0] and hi[0] - p[0] <= 20]
        if lows:
            name = _pause(h, l, c, atr, t, lows[-1][1], hi[0], hi[1], True)
            if name:
                return name
    if pl:
        lo = pl[-1]
        highs = [p for p in ph if p[0] < lo[0] and lo[0] - p[0] <= 20]
        if highs:
            return _pause(h, l, c, atr, t, highs[-1][1], lo[0], lo[1], False)
    return None


def _pause(h, l, c, atr, t, pole_other, pole_i, pole_px, up: bool) -> str | None:
    """`pole_i` is the end of the impulse. `pole_other` is the price at the start of it."""
    if not (pole_i + W <= t <= pole_i + _FRESH) or t - pole_i < 4:
        return None
    move = (pole_px - pole_other) if up else (pole_other - pole_px)
    j = t - 1
    a = atr[j] if np.isfinite(atr[j]) and atr[j] > 0 else 1.0
    if move < 2.2 * a:
        return None
    seg_h, seg_l = h[pole_i + 1:t], l[pole_i + 1:t]
    if len(seg_h) < 3:
        return None
    mid = (pole_px + pole_other) / 2
    if up:
        if seg_h.max() >= pole_px or seg_l.min() <= mid:
            return None
        if not (c[t] > seg_h.max() and c[t - 1] <= seg_h.max()):
            return None
        narrow = seg_h[-1] < seg_h[0] and seg_l[-1] > seg_l[0]
        return "Bullish Pennant" if narrow else "Bull Flag"
    if seg_l.min() <= pole_px or seg_h.max() >= mid:
        return None
    if not (c[t] < seg_l.min() and c[t - 1] >= seg_l.min()):
        return None
    narrow = seg_h[-1] < seg_h[0] and seg_l[-1] > seg_l[0]
    return "Bearish Pennant" if narrow else "Bear Flag"
