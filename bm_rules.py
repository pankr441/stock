"""Price-action benchmark checklist -> BUY CE (call) / BUY PE (put) / NO TRADE. Pure logic, no I/O.

Every benchmark below is implemented exactly as defined, then turned into a score between -1 (bearish) and +1 (bullish):

  1. Change vs previous close     Change = LTP - Previous Close; % = Change / Previous Close x 100        (above = bullish)
  2. Open gap                     Gap up if Open > Previous Close, gap down if Open < Previous Close
  3. Previous day high / low      above the previous high = breakout (bullish); below the previous low = breakdown (bearish)
  4. VWAP                         bullish if LTP > VWAP, bearish if LTP < VWAP
  5. Trend structure              uptrend = higher highs + higher lows; downtrend = lower highs + lower lows; else sideways
  6. Breadth                      advance / decline ratio of NSE stocks
  7. Moving averages              price above the 20 EMA / 50 SMA / 200 SMA = bullish, below = bearish
  8. 52-week range                where price sits between the 52-week low and high

The sign of every score follows the rule above. How much each benchmark COUNTS is a weight: equal by default, or learned from
history by bm_train.py (with each rule's direction fixed, so a benchmark that never worked gets weight 0 instead of being reversed).
The same scoring functions are used live and in the historical training, so what is tested is what is shown.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

BENCH = ["change", "gap", "prev_hl", "vwap", "trend_daily", "trend_intraday", "breadth", "ema20", "sma50", "sma200", "w52"]
TRAINABLE = ["gap", "prev_hl", "trend_daily", "ema20", "sma50", "sma200", "w52"]       # have long daily history
LABEL = {"change": "Change vs previous close", "gap": "Opening gap", "prev_hl": "Previous day high / low", "vwap": "VWAP",
         "trend_daily": "Trend structure (daily)", "trend_intraday": "Trend structure (today)", "breadth": "Market breadth (advance / decline)",
         "ema20": "Price vs 20 EMA", "sma50": "Price vs 50 SMA", "sma200": "Price vs 200 SMA", "w52": "52-week range position"}
RULE = {
    "change": "Change = LTP - Previous Close. Above the previous close is bullish, below is bearish.",
    "gap": "Gap up if Open > Previous Close (bullish), gap down if Open < Previous Close (bearish).",
    "prev_hl": "LTP above the previous day's high is a breakout (bullish); below the previous low is a breakdown (bearish); in between is neutral.",
    "vwap": "Bullish if LTP > VWAP, bearish if LTP < VWAP.",
    "trend_daily": "Uptrend = higher highs and higher lows; downtrend = lower highs and lower lows; otherwise sideways (neutral). Daily candles.",
    "trend_intraday": "Same swing rule on today's intraday candles.",
    "breadth": "More advancing than declining stocks on NSE is bullish; more declining is bearish.",
    "ema20": "Price above the 20-day EMA is bullish momentum; below is bearish.",
    "sma50": "Price above the 50-day SMA is bullish momentum; below is bearish.",
    "sma200": "Price above the 200-day SMA is bullish momentum; below is bearish.",
    "w52": "Upper half of the 52-week range leans bullish (near the high = strength); lower half leans bearish (near the low = weakness).",
}


@dataclass(frozen=True)
class BMConfig:
    weights: dict = field(default_factory=lambda: {k: 1.0 for k in BENCH})
    min_win_score: float = 40.0           # the winning side's score (0-100)
    min_net_score: float = 30.0           # winning side minus the other
    min_agree: int = 5                    # benchmarks leaning the same way
    lean: float = 0.15                    # a benchmark "leans" when |score| exceeds this
    change_band_pct: float = 0.10         # moves smaller than this are treated as flat
    swing_window: int = 3                 # bars each side of a swing high / low
    use_learned: bool = False


# ----------------------------------------------------------------------------- scoring rules (work on floats and Series)
def sc_change(ltp, prev_close, band: float = 0.10, scale: float = 0.8):
    pct = (ltp / prev_close - 1) * 100
    return np.where(np.abs(pct) < band, 0.0, np.clip(pct / scale, -1, 1))


def sc_gap(open_, prev_close, band: float = 0.10, scale: float = 0.5):
    return sc_change(open_, prev_close, band, scale)


def sc_prev_hl(ltp, prev_high, prev_low):
    return np.where(ltp > prev_high, 1.0, np.where(ltp < prev_low, -1.0, 0.0))


def sc_vwap(ltp, vwap, scale: float = 0.3):
    return np.clip((ltp / vwap - 1) * 100 / scale, -1, 1)


def sc_ma(ltp, ma, scale: float = 1.5):
    return np.clip((ltp / ma - 1) * 100 / scale, -1, 1)


def sc_52w(ltp, hi, lo):
    rng = np.where(hi > lo, hi - lo, np.nan)
    return np.clip(((ltp - lo) / rng - 0.5) * 2, -1, 1)


def sc_breadth(adv, dec):
    return np.clip((adv - dec) / np.maximum(adv + dec, 1) * 2.5, -1, 1)


# ----------------------------------------------------------------------------- trend structure (swing highs / lows)
def trend_series(high: pd.Series, low: pd.Series, k: int = 3) -> pd.Series:
    """+1 uptrend (HH & HL), -1 downtrend (LH & LL), 0 sideways, NaN until two swings of each kind exist.

    A swing high is a bar whose high is above the k bars before it and not below the k bars after it (low likewise). It can only be
    confirmed k bars later, so the value at bar t uses data up to bar t only - no look-ahead."""
    h, l = high.to_numpy(float), low.to_numpy(float)
    n = len(h)
    out = np.full(n, np.nan)
    hs: list[float] = []
    ls: list[float] = []
    for t in range(n):
        p = t - k
        if p >= k:
            if h[p] > h[p - k:p].max() and h[p] >= h[p + 1:p + k + 1].max():
                hs.append(h[p])
            if l[p] < l[p - k:p].min() and l[p] <= l[p + 1:p + k + 1].min():
                ls.append(l[p])
        if len(hs) >= 2 and len(ls) >= 2:
            hh, hl = hs[-1] > hs[-2], ls[-1] > ls[-2]
            lh, ll = hs[-1] < hs[-2], ls[-1] < ls[-2]
            out[t] = 1.0 if (hh and hl) else -1.0 if (lh and ll) else 0.0
    return pd.Series(out, index=high.index)


def swing_points(high: pd.Series, low: pd.Series, k: int = 3) -> tuple[list[tuple[int, float]], list[tuple[int, float]]]:
    """(position, price) of every confirmed swing high and swing low (a swing needs k bars on each side, so the newest k bars have none yet)."""
    h, l = high.to_numpy(float), low.to_numpy(float)
    sh = [(p, h[p]) for p in range(k, len(h) - k) if h[p] > h[p - k:p].max() and h[p] >= h[p + 1:p + k + 1].max()]
    sl = [(p, l[p]) for p in range(k, len(l) - k) if l[p] < l[p - k:p].min() and l[p] <= l[p + 1:p + k + 1].min()]
    return sh, sl


def trend_detail(high: pd.Series, low: pd.Series, k: int = 3) -> tuple[float | None, str]:
    """Latest trend score plus the last swing points, in words."""
    s = trend_series(high, low, k)
    if s.isna().all() or np.isnan(s.iloc[-1]):
        return None, "not enough swing highs and lows yet"
    sh, sl = swing_points(high, low, k)
    hs, ls = [p for _, p in sh[-2:]], [p for _, p in sl[-2:]]
    v = float(s.iloc[-1])
    word = "higher highs and higher lows (uptrend)" if v > 0 else "lower highs and lower lows (downtrend)" if v < 0 else "mixed swings (sideways / range-bound)"
    return v, f"{word}: last swing highs {hs[0]:,.0f} then {hs[1]:,.0f}, swing lows {ls[0]:,.0f} then {ls[1]:,.0f}"


# ----------------------------------------------------------------------------- the checklist
@dataclass
class Benchmark:
    key: str
    value: str                          # the measured numbers, in words
    score: float | None                 # -1..+1, None = no data
    weight: float = 1.0
    source: str = ""
    note: str = ""

    @property
    def label(self) -> str:
        return LABEL[self.key]

    @property
    def rule(self) -> str:
        return RULE[self.key]

    @property
    def usable(self) -> bool:
        return self.score is not None and self.score == self.score

    @property
    def state(self) -> str:
        if not self.usable:
            return "no data"
        return "bullish" if self.score > 0.05 else "bearish" if self.score < -0.05 else "neutral"


@dataclass
class Verdict:
    action: str                         # CE | PE | NO TRADE
    bullish: float
    bearish: float
    net: float
    agree: int
    available: int
    items: list[Benchmark]
    reasons: list[str]
    blockers: list[str]
    contributions: dict = field(default_factory=dict)       # key -> signed points
    lean: str = ""                                           # informational: CALL / PUT / MIXED, from the sign and size of net


def evaluate(snap: dict, cfg: BMConfig) -> list[Benchmark]:
    """Run every benchmark on one snapshot of the market.

    snap keys: ltp, open, prev_close, prev_high, prev_low, vwap, vwap_note, intraday (DataFrame High/Low), daily_before (completed
    sessions before today), adv, dec, year_high, year_low, src (dict of source labels)."""
    w, src = cfg.weights, snap.get("src", {})
    out: list[Benchmark] = []
    ltp, pc = snap.get("ltp"), snap.get("prev_close")

    def add(key, value, score, note=""):
        s = None if score is None or (isinstance(score, float) and score != score) else float(score)
        out.append(Benchmark(key, value, s, float(w.get(key, 1.0)), src.get(key, ""), note))

    if ltp and pc:
        add("change", f"LTP {ltp:,.2f} vs previous close {pc:,.2f}: {ltp - pc:+,.2f} pts ({(ltp / pc - 1) * 100:+.2f}%)", float(sc_change(ltp, pc, cfg.change_band_pct)))
    else:
        add("change", "LTP or previous close unavailable", None)
    op = snap.get("open")
    if op and pc:
        g = (op / pc - 1) * 100
        word = "Gap up" if g > cfg.change_band_pct else "Gap down" if g < -cfg.change_band_pct else "Flat open"
        add("gap", f"Open {op:,.2f} vs previous close {pc:,.2f}: {word} {g:+.2f}%", float(sc_gap(op, pc, cfg.change_band_pct)))
    else:
        add("gap", "open price unavailable", None)
    ph, pl = snap.get("prev_high"), snap.get("prev_low")
    if ltp and ph and pl:
        where = "above the previous high (breakout)" if ltp > ph else "below the previous low (breakdown)" if ltp < pl else "inside the previous day's range"
        add("prev_hl", f"Previous high {ph:,.2f} / low {pl:,.2f}; LTP {ltp:,.2f} is {where}", float(sc_prev_hl(ltp, ph, pl)))
    else:
        add("prev_hl", "previous day high / low unavailable", None)
    vw = snap.get("vwap")
    add("vwap", (f"VWAP {vw:,.2f} vs LTP {ltp:,.2f}" + (f" ({snap.get('vwap_note')})" if snap.get("vwap_note") else "")) if vw and ltp else "VWAP unavailable",
        float(sc_vwap(ltp, vw)) if vw and ltp else None)
    daily = snap.get("daily_before")
    if daily is not None and len(daily) > 30:
        v, txt = trend_detail(daily["High"], daily["Low"], cfg.swing_window)
        add("trend_daily", txt, v)
    else:
        add("trend_daily", "not enough daily candles", None)
    intra = snap.get("intraday")
    if intra is not None and len(intra) >= 15:
        v, txt = trend_detail(intra["High"], intra["Low"], cfg.swing_window)
        add("trend_intraday", txt, v)
    else:
        add("trend_intraday", "not enough candles in today's session yet", None)
    adv, dec = snap.get("adv"), snap.get("dec")
    if adv is not None and dec is not None and adv + dec > 0:
        add("breadth", f"{adv:,} advancing vs {dec:,} declining on NSE (ratio {adv / max(dec, 1):.2f})", float(sc_breadth(adv, dec)))
    else:
        add("breadth", "advance / decline counts unavailable", None)
    if daily is not None and len(daily) >= 200 and ltp:
        c = daily["Close"]
        for key, ma, name in (("ema20", c.ewm(span=20, adjust=False).mean().iloc[-1], "20 EMA"), ("sma50", c.rolling(50).mean().iloc[-1], "50 SMA"),
                              ("sma200", c.rolling(200).mean().iloc[-1], "200 SMA")):
            add(key, f"{name} {ma:,.2f}; LTP {ltp:,.2f} is {(ltp / ma - 1) * 100:+.2f}% {'above' if ltp > ma else 'below'} it", float(sc_ma(ltp, ma)))
    else:
        for key in ("ema20", "sma50", "sma200"):
            add(key, "not enough daily candles", None)
    yh, yl = snap.get("year_high"), snap.get("year_low")
    if ltp and yh and yl and yh > yl:
        p = (ltp - yl) / (yh - yl)
        add("w52", f"52-week low {yl:,.2f} / high {yh:,.2f}; LTP is {p * 100:.0f}% of the way up the range ({(ltp / yh - 1) * 100:+.1f}% from the high)", float(sc_52w(ltp, yh, yl)))
    else:
        add("w52", "52-week range unavailable", None)
    return out


def decide(items: list[Benchmark], cfg: BMConfig) -> Verdict:
    """Weighted bullish / bearish scores over the benchmarks that have data, then the call."""
    use = [b for b in items if b.usable and b.weight > 0]
    wsum = sum(b.weight for b in use) or 1.0
    bull = sum(b.weight * max(b.score, 0) for b in use) / wsum * 100
    bear = sum(b.weight * max(-b.score, 0) for b in use) / wsum * 100
    net = bull - bear
    lead = "CE" if net >= 0 else "PE"
    sign = 1 if lead == "CE" else -1
    agree = sum(1 for b in use if b.score * sign >= cfg.lean)
    win = bull if lead == "CE" else bear
    blockers = []
    if win < cfg.min_win_score:
        blockers.append(f"the {'bullish' if lead == 'CE' else 'bearish'} score is {win:.0f}, below the {cfg.min_win_score:.0f} needed")
    if abs(net) < cfg.min_net_score:
        blockers.append(f"the gap between bullish and bearish is only {abs(net):.0f} points (needs {cfg.min_net_score:.0f})")
    if agree < cfg.min_agree:
        blockers.append(f"only {agree} of {len(use)} benchmarks lean the same way (needs {cfg.min_agree})")
    contrib = {b.key: b.weight * b.score / wsum * 100 for b in use}
    reasons = []
    for b in sorted(use, key=lambda b: -abs(contrib[b.key])):
        mark = "supports" if b.score * sign > 0.05 else "opposes" if b.score * sign < -0.05 else "is neutral on"
        reasons.append(f"{b.label} {mark} the {'call' if lead == 'CE' else 'put'} ({contrib[b.key]:+.1f} pts): {b.value}")
    lean = "CALL" if net >= 15 else "PUT" if net <= -15 else "MIXED"
    return Verdict(lead if not blockers else "NO TRADE", float(bull), float(bear), float(net), agree, len(use), items, reasons, blockers, contrib, lean)


# ----------------------------------------------------------------------------- the same rules on daily history (for training)
def history_features(df: pd.DataFrame, cfg: BMConfig | None = None) -> pd.DataFrame:
    """Benchmark scores for every day, evaluated at that day's OPEN using only earlier sessions (and the open itself).

    Trainable benchmarks only: the others (change vs LTP, VWAP, intraday trend, breadth) need intraday / live data with no free history.
    Columns are scores in -1..+1 plus the two outcomes: open->close and previous close->close direction."""
    cfg = cfg or BMConfig()
    o, h, l, c = df["Open"], df["High"], df["Low"], df["Close"]
    f = pd.DataFrame(index=df.index)
    f["gap"] = sc_gap(o, c.shift(1), cfg.change_band_pct)
    f["prev_hl"] = sc_prev_hl(o, h.shift(1), l.shift(1))
    f["trend_daily"] = trend_series(h, l, cfg.swing_window).shift(1)
    f["ema20"] = sc_ma(o, c.ewm(span=20, adjust=False).mean().shift(1))
    f["sma50"] = sc_ma(o, c.rolling(50).mean().shift(1))
    f["sma200"] = sc_ma(o, c.rolling(200).mean().shift(1))
    f["w52"] = sc_52w(o, h.rolling(252, min_periods=200).max().shift(1), l.rolling(252, min_periods=200).min().shift(1))
    f["ret_oc"] = (c / o - 1) * 100
    f["ret_cc"] = (c / c.shift(1) - 1) * 100
    f["ret"] = f["ret_oc"]                      # primary outcome for the "read at the open" variant
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    f["atr"] = tr.rolling(14).mean().shift(1)
    f["open"], f["close"] = o, c
    return f


def history_features_eod(df: pd.DataFrame, cfg: BMConfig | None = None) -> pd.DataFrame:
    """The same benchmarks read at each day's CLOSE (price = the close), to call TOMORROW. Outcome `ret` = tomorrow's close-to-close move.

    Tomorrow's gap is unknown at the close, so nothing in the outcome is already known - this is the fair test for an end-of-day call.
    Row t uses data up to and including day t only."""
    cfg = cfg or BMConfig()
    o, h, l, c = df["Open"], df["High"], df["Low"], df["Close"]
    f = pd.DataFrame(index=df.index)
    f["gap"] = sc_gap(o, c.shift(1), cfg.change_band_pct)
    f["prev_hl"] = sc_prev_hl(c, h.shift(1), l.shift(1))
    f["trend_daily"] = trend_series(h, l, cfg.swing_window)
    f["ema20"] = sc_ma(c, c.ewm(span=20, adjust=False).mean())
    f["sma50"] = sc_ma(c, c.rolling(50).mean())
    f["sma200"] = sc_ma(c, c.rolling(200).mean())
    f["w52"] = sc_52w(c, h.rolling(252, min_periods=200).max(), l.rolling(252, min_periods=200).min())
    f["ret"] = (c.shift(-1) / c - 1) * 100
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    f["atr"] = tr.rolling(14).mean()
    f["open"], f["close"] = o, c
    return f


def score_frame(f: pd.DataFrame, weights: dict, cfg: BMConfig) -> pd.DataFrame:
    """Bullish / bearish scores and the call for each day of `history_features` output, with the same `decide` thresholds."""
    keys = [k for k in TRAINABLE if weights.get(k, 0) > 0]
    W = np.array([weights[k] for k in keys])
    S = f[keys].to_numpy(float)
    ok = ~np.isnan(S)
    wsum = (ok * W).sum(axis=1)
    wsum[wsum == 0] = np.nan
    bull = (np.where(ok, np.maximum(S, 0), 0) * W).sum(axis=1) / wsum * 100
    bear = (np.where(ok, np.maximum(-S, 0), 0) * W).sum(axis=1) / wsum * 100
    net = bull - bear
    lead = np.where(net >= 0, 1, -1)
    agree = (np.where(ok, (S * lead[:, None]) >= cfg.lean, False)).sum(axis=1)
    win = np.where(net >= 0, bull, bear)
    go = (win >= cfg.min_win_score) & (np.abs(net) >= cfg.min_net_score) & (agree >= cfg.min_agree) & (ok.sum(axis=1) >= 5)
    action = np.where(go, np.where(net >= 0, "CE", "PE"), "NO TRADE")
    out = pd.DataFrame({"bullish": bull, "bearish": bear, "net": net, "agree": agree, "action": action, "atr": f["atr"].to_numpy()}, index=f.index)
    return out.dropna(subset=["bullish"])
