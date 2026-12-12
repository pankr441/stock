"""Market scoring engine (pure logic, no I/O).

Every reading (e.g. "GIFT Nifty gap", "FII cash flow") is turned into a score between -1 (bearish) and +1 (bullish) by a
small, documented formula. Readings are grouped (global, India trend, volatility, breadth, institutions, macro, options,
technicals, news); a group's score is the weighted average of its readings, so correlated inputs (S&P / Nasdaq / Dow, or
PCR / OI walls / max pain) count once, not several times.

  * missing or stale data scores NEUTRAL (0) and lowers the confidence; it is never guessed;
  * Bullish and Bearish scores (0-100) are the weighted share of the groups leaning each way;
  * "confidence" = data coverage x agreement between groups x strength of the lean. It is NOT a probability of profit;
  * the output is a CANDIDATE (BUY CE / BUY PE / NO TRADE) with every reason spelled out. Nothing here places an order.
"""
import math
from dataclasses import dataclass, field
from datetime import datetime

from mi_config import GROUP_LABEL, GROUPS, SUB_LABEL, MIConfig


def squash(x: float, scale: float) -> float:
    return math.tanh(x / scale)


def clip(x: float, lo: float = -1.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


@dataclass
class Prov:
    """Where a reading came from and whether it can be trusted."""
    source: str = ""
    asof: datetime | None = None
    status: str = "ok"                  # ok | stale | missing


@dataclass
class Reading:
    group: str
    sub: str
    score: float | None                 # -1..+1, None = no data
    detail: str
    prov: Prov = field(default_factory=Prov)

    @property
    def label(self) -> str:
        return SUB_LABEL.get(self.sub, self.sub)

    @property
    def usable(self) -> bool:
        return self.score is not None and self.prov.status == "ok"

    @property
    def effective(self) -> float:
        return float(self.score) if self.usable else 0.0         # stale / missing -> neutral


def missing(group: str, sub: str, why: str, source: str = "") -> Reading:
    return Reading(group, sub, None, why, Prov(source, None, "missing"))


# ----------------------------------------------------------------------------- sub-score formulas  (score, plain-English detail)
def s_gift(gap_pct: float):
    return squash(gap_pct, 0.5), f"GIFT Nifty is {gap_pct:+.2f}% versus Nifty's last close"


def s_region(name: str, chg: float, scale: float = 0.8):
    return squash(chg, scale), f"{name} average move {chg:+.2f}%"


def s_momentum(nifty: float | None, bank: float | None):
    vals = [v for v in (nifty, bank) if v is not None]
    if not vals:
        return None, ""
    avg = sum(vals) / len(vals)
    txt = " and ".join(f"{n} {v:+.2f}%" for n, v in (("Nifty", nifty), ("Bank Nifty", bank)) if v is not None)
    return squash(avg, 0.8), txt


def s_structure(pos: float):
    where = "above the previous day's high" if pos > 1 else "below the previous day's low" if pos < 0 else f"{pos * 100:.0f}% of the way up the previous day's range"
    return clip((pos - 0.5) * 2), f"last close sits {where}"


def s_vix_change(chg: float):
    return -squash(chg, 6.0), f"India VIX {chg:+.1f}% ({'rising fear' if chg > 0 else 'falling fear'})"


def s_vix_level(pctile: float, level: float):
    return -clip((pctile - 0.5) * 2) * 0.6, f"India VIX {level:.1f} is at the {pctile * 100:.0f}th percentile of the last year"


def s_advance_decline(adv: int, dec: int):
    x = (adv - dec) / max(adv + dec, 1)
    return clip(x * 1.25), f"{adv} Nifty 50 stocks up vs {dec} down"


def s_sectors(up: int, down: int):
    y = (up - down) / max(up + down, 1)
    return clip(y * 1.25), f"{up} of {up + down} sector indices are up"


def s_fii_cash(net: float):
    return squash(net, 4000), f"FII/FPI net {'bought' if net >= 0 else 'sold'} Rs {abs(net):,.0f} crore (cash market)"


def s_dii_cash(net: float):
    return squash(net, 4000), f"DII net {'bought' if net >= 0 else 'sold'} Rs {abs(net):,.0f} crore (cash market)"


def s_fii_futures(long_pct: float, trend: float | None):
    level = clip((long_pct - 35) / 15)
    tr = squash(trend, 20000) if trend is not None else 0.0
    s = 0.5 * level + 0.5 * tr if trend is not None else level
    t = "" if trend is None else f", net position {'rising' if trend > 0 else 'falling'} over the last sessions"
    return s, f"FII hold {long_pct:.0f}% of index-futures contracts long{t}"


def s_usdinr(chg: float):
    return -squash(chg, 0.35), f"USD/INR {chg:+.2f}% ({'rupee weaker, a headwind' if chg > 0 else 'rupee stronger, a tailwind'})"


def s_dollar_yields(dxy: float | None, dy_bp: float | None):
    parts, txt = [], []
    if dxy is not None:
        parts.append(-squash(dxy, 0.5))
        txt.append(f"dollar index {dxy:+.2f}%")
    if dy_bp is not None:
        parts.append(-squash(dy_bp, 8.0))
        txt.append(f"US 10Y yield {dy_bp:+.1f} bp")
    return (sum(parts) / len(parts), ", ".join(txt)) if parts else (None, "")


def s_crude(chg: float):
    return -squash(chg, 2.0), f"crude oil {chg:+.1f}% ({'dearer oil hurts' if chg > 0 else 'cheaper oil helps'} India, which imports most of its oil)"


def s_pcr(pcr: float):
    return squash(pcr - 1, 0.35), f"put-call ratio (OI) {pcr:.2f}"


def s_oi_change(d_put: float, d_call: float):
    x = (d_put - d_call) / (abs(d_put) + abs(d_call) + 1)
    return 0.8 * x, f"near the money, put OI changed {d_put:+,.0f} and call OI {d_call:+,.0f} contracts today"


def s_walls(spot: float, put_wall: float, call_wall: float):
    if not call_wall > put_wall:
        return None, ""
    pos = (spot - put_wall) / (call_wall - put_wall)
    return clip((0.5 - pos) * 1.2), f"spot is {pos * 100:.0f}% of the way from the put wall ({put_wall:,.0f}) to the call wall ({call_wall:,.0f})"


def s_max_pain(spot: float, pain: float):
    gap = (pain - spot) / spot * 100
    return 0.5 * squash(gap, 0.8), f"max pain {pain:,.0f} is {gap:+.2f}% from spot"


def s_news(net: float):
    return squash(net, 0.5), f"recency-weighted headline sentiment {net:+.2f}"


# ----------------------------------------------------------------------------- results
@dataclass
class GroupResult:
    group: str
    weight: float
    score: float                        # -1..+1
    status: str                         # ok | partial | stale | missing
    coverage: float                     # share of the group's reading weight that has fresh data
    readings: list[Reading]
    points: float = 0.0                 # signed contribution to (bullish - bearish), in score points

    @property
    def label(self) -> str:
        return GROUP_LABEL[self.group]


@dataclass
class Assessment:
    groups: list[GroupResult]
    bullish: float
    bearish: float
    net: float
    trend: str
    volatility: str
    volatility_detail: str
    confidence: float
    coverage: float
    agreement: float
    action: str                         # CE | PE | NO TRADE
    headline: str
    reasons_for: list[str]
    reasons_against: list[str]
    blockers: list[str]
    gaps: list[str]
    event_note: str = ""

    @property
    def candidate(self) -> bool:
        return self.action in ("CE", "PE")


@dataclass
class Context:
    """Non-directional inputs: event risk and volatility facts."""
    hours_to_event: float | None = None
    event_name: str = ""
    vix_level: float | None = None
    vix_pctile: float | None = None
    gap_pct: float | None = None
    atr_pct: float | None = None


def volatility_regime(ctx: Context) -> tuple[str, str]:
    """Low / Normal / Elevated / High, from India VIX (level and 1-year percentile), plus gap / realised-range pressure."""
    if ctx.vix_level is None:
        return "Unknown", "India VIX is unavailable"
    p = ctx.vix_pctile if ctx.vix_pctile is not None else 0.5
    level = 0 if p < 0.25 else 1 if p < 0.60 else 2 if p < 0.85 else 3
    if ctx.vix_level >= 25:
        level = 3
    bumps = []
    if ctx.gap_pct is not None and abs(ctx.gap_pct) >= 1.0:
        level, bumps = min(level + 1, 3), bumps + [f"a {ctx.gap_pct:+.1f}% opening gap is indicated"]
    names = ["Low", "Normal", "Elevated", "High"]
    move = ctx.vix_level / math.sqrt(252)
    detail = (f"India VIX {ctx.vix_level:.1f} ({p * 100:.0f}th percentile of the last year); options imply a typical daily move of about +/-{move:.2f}%"
              + (f"; {ctx.atr_pct:.2f}% realised daily range (ATR)" if ctx.atr_pct else "") + ("; " + "; ".join(bumps) if bumps else ""))
    return names[level], detail


# ----------------------------------------------------------------------------- aggregation
def assess(readings: list[Reading], cfg: MIConfig, ctx: Context | None = None, only_groups: set | None = None) -> Assessment:
    """Combine readings into scores, a trend, a volatility regime, a confidence figure and a candidate with its reasons.

    `only_groups` limits the groups counted (used by the backtest, where some factors have no history); live use counts all."""
    ctx = ctx or Context()
    groups_used = [g for g in GROUPS if only_groups is None or g in only_groups]
    by_group = {g: [r for r in readings if r.group == g] for g in groups_used}
    results: list[GroupResult] = []
    for g in groups_used:
        rs = by_group[g]
        subw = cfg.sub.get(g, {})
        tot = sum(subw.get(r.sub, 0.0) for r in rs) or 1.0
        score = sum(subw.get(r.sub, 0.0) * r.effective for r in rs) / tot
        ok_w = sum(subw.get(r.sub, 0.0) for r in rs if r.usable) / tot
        n_ok = sum(1 for r in rs if r.usable)
        stale = any(r.prov.status == "stale" for r in rs)
        status = "missing" if n_ok == 0 and not stale else "stale" if n_ok == 0 else "ok" if n_ok == len(rs) else "partial"
        results.append(GroupResult(g, float(cfg.weights.get(g, 0.0)), float(score), status, float(ok_w), rs))

    wsum = sum(r.weight for r in results) or 1.0
    bull = sum(r.weight * max(r.score, 0) for r in results) / wsum * 100
    bear = sum(r.weight * max(-r.score, 0) for r in results) / wsum * 100
    net = bull - bear
    for r in results:
        r.points = r.weight * r.score / wsum * 100

    coverage = sum(r.weight * r.coverage for r in results) / wsum
    live = [r for r in results if r.status in ("ok", "partial")]
    denom = sum(r.weight * abs(r.score) for r in live)
    agreement = abs(sum(r.weight * r.score for r in live)) / denom if denom > 0 else 0.0
    strength = min(1.0, abs(net) / 50.0)
    confidence = 100 * coverage * (0.5 * agreement + 0.5 * strength)
    event_note = ""
    if ctx.hours_to_event is not None and 0 <= ctx.hours_to_event <= 24:
        confidence *= cfg.event_confidence_penalty
        event_note = f"{ctx.event_name} is due in about {ctx.hours_to_event:.0f} hour(s); confidence is reduced"

    trend = ("Strongly bullish" if net >= cfg.strong_net else "Bullish" if net >= cfg.mild_net else
             "Strongly bearish" if net <= -cfg.strong_net else "Bearish" if net <= -cfg.mild_net else "Sideways / mixed")
    vol, vol_detail = volatility_regime(ctx)

    # ---- the candidate and every reason for or against it
    lead = "CE" if net >= 0 else "PE"
    win_score = bull if lead == "CE" else bear
    sign = 1 if lead == "CE" else -1
    agree_n = sum(1 for r in live if r.score * sign >= cfg.group_lean)
    tech = next((r for r in results if r.group == "technical"), None)
    blockers = []
    if win_score < cfg.min_bull_score:
        blockers.append(f"the {'bullish' if lead == 'CE' else 'bearish'} score is {win_score:.0f}, below the {cfg.min_bull_score:.0f} needed")
    if abs(net) < cfg.min_net_score:
        blockers.append(f"the gap between bullish and bearish is only {abs(net):.0f} points (needs {cfg.min_net_score:.0f})")
    if agree_n < cfg.min_groups_agree:
        blockers.append(f"only {agree_n} factor group(s) lean the same way (needs {cfg.min_groups_agree})")
    if confidence < cfg.min_confidence:
        blockers.append(f"confidence is {confidence:.0f}, below the {cfg.min_confidence:.0f} needed (it reflects data coverage and agreement)")
    if tech is not None and tech.status in ("ok", "partial") and tech.score * sign <= -0.35:
        blockers.append("technical analysis points the other way")
    if ctx.hours_to_event is not None and 0 <= ctx.hours_to_event <= 3:
        blockers.append(f"{ctx.event_name} is due within 3 hours - wait for it")
    action = lead if not blockers else "NO TRADE"

    def line(r: GroupResult) -> str:
        subw = cfg.sub.get(r.group, {})
        top = sorted((x for x in r.readings if x.usable), key=lambda x: -abs(x.effective * subw.get(x.sub, 0)))[:3]
        tag = lambda x: "bullish" if x.effective > 0.1 else "bearish" if x.effective < -0.1 else "neutral"
        return f"{r.label} ({r.points:+.1f} pts): " + "; ".join(f"{x.detail} [{tag(x)}]" for x in top if x.detail)

    pro = sorted((r for r in results if r.points * sign > 0.2 and r.status in ("ok", "partial")), key=lambda r: -abs(r.points))
    con = sorted((r for r in results if r.points * sign < -0.2 and r.status in ("ok", "partial")), key=lambda r: -abs(r.points))
    gaps = []
    for r in results:
        for x in r.readings:
            if not x.usable:
                gaps.append(f"{x.label}: " + ("stale - scored neutral" if x.prov.status == "stale" else f"unavailable ({x.detail}) - scored neutral"))
    word = "CE (call)" if lead == "CE" else "PE (put)"
    headline = (f"BUY {word} candidate" if action != "NO TRADE" else "NO TRADE")
    return Assessment(results, float(bull), float(bear), float(net), trend, vol, vol_detail, float(confidence), float(coverage), float(agreement), action,
                      headline, [line(r) for r in pro], [line(r) for r in con], blockers, gaps, event_note)
