"""Next-session outlook built from daily candles and the model's call (pure logic, no Streamlit).

Descriptive only: it reads the indicators and the model output that already exist and turns them into levels,
scenarios and a recap of the last session. It never changes the model or its probabilities.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class Level:
    label: str
    price: float
    kind: str                 # support | resistance
    dist_pct: float = 0.0     # distance from the last close


@dataclass
class Outlook:
    bias: str
    tone: str                 # up | down | wait
    summary: list[str]
    trend_votes: int          # -4 .. +4 from price/trend indicators
    levels: list[Level] = field(default_factory=list)
    breakouts: list[tuple[str, float | None, str, str]] = field(default_factory=list)   # (title, price, text, tone)
    bull: list[str] = field(default_factory=list)
    bear: list[str] = field(default_factory=list)
    indicators: list[tuple[str, str, str, str]] = field(default_factory=list)           # (name, value, reading, tone)
    session: dict = field(default_factory=dict)
    session_lines: list[str] = field(default_factory=list)

    @property
    def supports(self) -> list[Level]:
        return sorted((x for x in self.levels if x.kind == "support"), key=lambda x: -x.price)

    @property
    def resistances(self) -> list[Level]:
        return sorted((x for x in self.levels if x.kind == "resistance"), key=lambda x: x.price)


def _levels(data: pd.DataFrame) -> list[Level]:
    last = data.iloc[-1]
    h, l, c = float(last["High"]), float(last["Low"]), float(last["Close"])
    p = (h + l + c) / 3
    cands = [("Pivot", p), ("R1", 2 * p - l), ("S1", 2 * p - h), ("R2", p + (h - l)), ("S2", p - (h - l)),
             ("20-day high", float(data["High"].iloc[-20:].max())), ("20-day low", float(data["Low"].iloc[-20:].min())),
             ("20-day average", float(last["SMA_20"])), ("50-day average", float(last["SMA_50"])),
             ("Upper Bollinger band", float(last["BB_Upper"])), ("Lower Bollinger band", float(last["BB_Lower"]))]
    merged: list[Level] = []
    for label, price in sorted(cands, key=lambda t: t[1]):
        if not np.isfinite(price) or abs(price - c) / c < 0.0005:
            continue
        kind = "resistance" if price > c else "support"
        if merged and merged[-1].kind == kind and abs(price - merged[-1].price) / c < 0.0015:
            merged[-1].label += f" / {label}"
            continue
        merged.append(Level(label, price, kind, (price / c - 1) * 100))
    return merged


def _candle_lines(last: pd.Series, prev: pd.Series, avg_range: float, vol_avg: float) -> tuple[dict, list[str]]:
    o, h, l, c = (float(last[k]) for k in ("Open", "High", "Low", "Close"))
    pc = float(prev["Close"])
    rng = max(h - l, 1e-9)
    body = abs(c - o) / rng
    upper, lower = (h - max(o, c)) / rng, (min(o, c) - l) / rng
    pos = (c - l) / rng
    chg, gap = (c / pc - 1) * 100, (o / pc - 1) * 100
    if body >= 0.6:
        shape = "a strong bullish candle: buyers controlled the session" if c > o else "a strong bearish candle: sellers controlled the session"
    elif body <= 0.2 and upper >= 0.3 and lower >= 0.3:
        shape = "a small body with long wicks on both sides: indecision"
    elif lower >= 0.5:
        shape = "a long lower wick: buyers defended the lower prices"
    elif upper >= 0.5:
        shape = "a long upper wick: sellers rejected the higher prices"
    else:
        shape = "a mixed candle with no dominant side"
    where = ("near the high of the day (strength)" if pos >= 0.7 else "near the low of the day (weakness)" if pos <= 0.3 else "in the middle of the day's range")
    ratio = rng / avg_range if avg_range else 1.0
    lines = [f"Closed at {c:,.2f} ({chg:+.2f}% vs the previous close), {where}.",
             f"Opened {'above' if gap > 0.05 else 'below' if gap < -0.05 else 'near'} the previous close ({gap:+.2f}% gap)."
             f" The candle is {shape}.",
             f"The day's range was {ratio:.1f}x the 20-day average ({'wider' if ratio > 1.15 else 'narrower' if ratio < 0.85 else 'about normal'})."]
    vol = float(last.get("Volume", 0) or 0)
    if vol > 0 and vol_avg > 0:
        lines.append(f"Volume was {vol / vol_avg:.1f}x its 20-day average ({'heavier' if vol / vol_avg > 1.2 else 'lighter' if vol / vol_avg < 0.8 else 'normal'} participation).")
    sess = {"date": last.name, "open": o, "high": h, "low": l, "close": c, "change_pct": chg, "gap_pct": gap, "range_ratio": ratio, "close_pos": pos}
    return sess, lines


def _indicator_rows(data: pd.DataFrame) -> tuple[list[tuple[str, str, str, str]], int]:
    last, prev = data.iloc[-1], data.iloc[-2]
    c, rsi = float(last["Close"]), float(last["RSI"])
    hist, hist_prev = float(last["MACD_Hist"]), float(prev["MACD_Hist"])
    s20, s50, pos = float(last["SMA_20"]), float(last["SMA_50"]), float(last["BB_Pos"])
    vol_now = float(last["Volatility_10d"]) * 100
    vol_med = float(data["Volatility_10d"].iloc[-120:].median()) * 100
    rows = [
        ("RSI (14)", f"{rsi:.1f}", "overbought: a pullback is more likely" if rsi >= 70 else "oversold: a bounce is more likely" if rsi <= 30
         else "positive momentum" if rsi > 55 else "weak momentum" if rsi < 45 else "neutral", "down" if rsi >= 70 else "up" if rsi <= 30 else "up" if rsi > 55 else "down" if rsi < 45 else "flat"),
        ("MACD histogram", f"{hist:+.2f}", ("positive" if hist > 0 else "negative") + (", strengthening" if abs(hist) > abs(hist_prev) else ", fading"),
         "up" if hist > 0 else "down"),
        ("Price vs 20-day average", f"{(c / s20 - 1) * 100:+.2f}%", "above the short-term trend" if c > s20 else "below the short-term trend", "up" if c > s20 else "down"),
        ("20-day vs 50-day average", f"{(s20 / s50 - 1) * 100:+.2f}%", "short-term trend above the longer one (uptrend)" if s20 > s50 else "short-term trend below the longer one (downtrend)",
         "up" if s20 > s50 else "down"),
        ("Bollinger position", f"{pos * 100:.0f}%", "near the upper band: stretched up" if pos > 0.85 else "near the lower band: stretched down" if pos < 0.15 else "inside the bands",
         "flat"),
        ("10-day volatility", f"{vol_now:.2f}% / day", f"{'higher' if vol_now > vol_med * 1.2 else 'lower' if vol_now < vol_med * 0.8 else 'about'} than the usual {vol_med:.2f}%", "flat"),
    ]
    votes = int(np.sign(c - s20)) + int(np.sign(s20 - s50)) + int(np.sign(hist)) + int(np.sign(rsi - 50))
    return rows, votes


def _bias(votes: int, lean_up: bool, called: bool, has_skill: bool) -> tuple[str, str, list[str]]:
    ml = 0
    if has_skill:
        ml = (1 if lean_up else -1) * (2 if called else 1)
    s = votes + ml
    label = ("Bullish" if s >= 4 else "Mildly bullish" if s >= 2 else "Bearish" if s <= -4 else "Mildly bearish" if s <= -2 else "Neutral / mixed")
    tone = "up" if s >= 2 else "down" if s <= -2 else "wait"
    notes = []
    if has_skill and ml and votes and (ml > 0) != (votes > 0):
        notes.append("The model and the trend indicators disagree, so conviction is low.")
    elif not has_skill:
        notes.append("The model has shown no reliable skill on this symbol, so the bias rests on the trend indicators alone.")
    return label, tone, notes


def build_outlook(data: pd.DataFrame, lean_up: bool, confidence: float, called: bool, has_skill: bool, cur: str = "") -> Outlook:
    """data = daily candles with indicators (features.build_dataset). `called` = the model's confidence cleared the user's bar."""
    last, prev = data.iloc[-1], data.iloc[-2]
    c = float(last["Close"])
    levels = _levels(data)
    sup = sorted((x for x in levels if x.kind == "support"), key=lambda x: -x.price)
    res = sorted((x for x in levels if x.kind == "resistance"), key=lambda x: x.price)
    ind, votes = _indicator_rows(data)
    bias, tone, notes = _bias(votes, lean_up, called, has_skill)
    rsi, hist = float(last["RSI"]), float(last["MACD_Hist"])

    lean = "UP" if lean_up else "DOWN"
    model_line = (f"The model leans {lean} at {confidence * 100:.0f}% confidence" + (" (a firm call)." if called else " (below your bar, so no firm call)."))
    bullish = sum(1 for v in (c - float(last["SMA_20"]), float(last["SMA_20"] - last["SMA_50"]), hist, rsi - 50) if v > 0)
    summary = [model_line, f"{bullish} of 4 trend indicators are bullish."] + notes

    r1, r2 = (res[0], res[1] if len(res) > 1 else None) if res else (None, None)
    s1, s2 = (sup[0], sup[1] if len(sup) > 1 else None) if sup else (None, None)
    macd_up = f"the MACD histogram {'stays' if hist > 0 else 'turns'} positive (now {hist:+.2f})"
    macd_dn = f"the MACD histogram {'stays' if hist < 0 else 'turns'} negative (now {hist:+.2f})"
    bull = [f"Price holds above support at {cur}{s1.price:,.2f} and closes above resistance at {cur}{r1.price:,.2f}"
            + (f"; the next resistance is {cur}{r2.price:,.2f}." if r2 else ".") if r1 and s1 else "Price keeps rising and closes at new highs.",
            f"Momentum confirms: RSI {'holds' if rsi > 50 else 'climbs'} above 50 (now {rsi:.0f}) and {macd_up}.",
            "Strong overnight cues from the other big markets, and a firm open, would support this case."]
    bear = [f"Price loses support at {cur}{s1.price:,.2f} on a closing basis; the next support is {cur}{s2.price:,.2f}." if s1 and s2
            else f"Price breaks below support at {cur}{s1.price:,.2f}." if s1 else "Price keeps falling and closes at new lows.",
            f"Momentum fades: RSI {'slips' if rsi > 50 else 'stays'} below 50 (now {rsi:.0f}) and {macd_dn}.",
            "Weak overnight cues from the other big markets, and a soft open, would add pressure."]

    up_zone = max(([r1.price] if r1 else []) + [float(data["High"].iloc[-20:].max())])
    dn_zone = min(([s1.price] if s1 else []) + [float(data["Low"].iloc[-20:].min())])
    width = data["BB_Width"].iloc[-120:]
    squeezed = len(width) > 40 and float(width.iloc[-1]) <= float(width.quantile(0.2))
    breakouts = [("Upside breakout above", up_zone, "A daily close above this level would confirm buyers taking control.", "up"),
                 ("Downside breakdown below", dn_zone, "A daily close below this level would confirm sellers taking control.", "down")]
    if squeezed:
        breakouts.append(("Volatility squeeze", None, "The Bollinger bands are unusually tight. A bigger move often follows, but the direction is not known in advance.", "flat"))
    elif dn_zone < c < up_zone:
        breakouts.append(("Range", None, f"Price sits inside its recent range ({cur}{dn_zone:,.2f} - {cur}{up_zone:,.2f}); expect it to stay range-bound until one side breaks.", "flat"))

    rng20 = float((data["High"] - data["Low"]).iloc[-21:-1].mean())
    vol_avg = float(data["Volume"].iloc[-21:-1].mean()) if "Volume" in data else 0.0
    sess, lines = _candle_lines(last, prev, rng20, vol_avg)
    return Outlook(bias, tone, summary, votes, levels, breakouts, bull, bear, ind, sess, lines)
