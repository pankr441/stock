"""CALL / PUT prediction engine: five weighted components, six trade conditions, confirmation and conflict rules.

Every component returns a bullish and a bearish score (0-100, complementary; 50/50 = neutral) or "unavailable". The weighted bullish and
bearish scores decide the lean; a signal needs MULTIPLE independent confirmations, no serious conflict, a cross-check between option-chain
evidence and price/indicator evidence, and a tradeable strike with a valid risk plan. Anything else is NO TRADE, with the reasons listed.
Scores are rule-based setup strengths - they are not probabilities.
"""
from dataclasses import dataclass, replace
from datetime import date, datetime

import numpy as np
import pandas as pd

from oci_analysis import (LONG_UNWINDING, OI_BUILDUP, OI_UNWINDING, SHORT_BUILDUP, SHORT_COVERING, ChainAnalysis, analyze_chain, atm_strike)
from oci_config import COMPONENT_LABEL, COMPONENTS, OciConfig, SignalRules, normalised_weights
from oci_risk import DayState, OciPlan, build_plan, entry_block
from oci_strikes import StrikeChoice, select_strike

BUY_CALL, BUY_PUT, NO_TRADE = "BUY CALL", "BUY PUT", "NO TRADE"
HARD_MIN_CONFIRMATIONS = 2     # a signal can never rest on one indicator, whatever the settings say


@dataclass
class TechState:
    """NIFTY technicals on the last COMPLETED candle (causal). Missing values stay None."""
    close: float | None = None
    vwap: float | None = None
    ema_fast: float | None = None
    ema_slow: float | None = None
    ema_long: float | None = None
    rsi: float | None = None
    atr: float | None = None
    pat_bull: float = 0.0          # 0-1 strength of a bullish candlestick pattern in the last candles
    pat_bear: float = 0.0
    candles: float | None = None   # -1..1: direction of the last 3 candles (body and close location)
    structure: float | None = None  # -1..1: higher highs / higher lows (+) vs lower highs / lower lows (-)
    bar_time: str = ""
    vwap_is_proxy: bool = False    # indices carry no volume: VWAP is then the session average price

    def to_dict(self) -> dict:
        return dict(self.__dict__)

    @classmethod
    def from_dict(cls, d: dict | None) -> "TechState":
        return cls(**{k: v for k, v in (d or {}).items() if k in cls.__dataclass_fields__})


@dataclass
class ComponentScore:
    name: str
    label: str
    weight: float                  # normalised
    bull: float | None
    bear: float | None
    detail: str

    @property
    def available(self) -> bool:
        return self.bull is not None


@dataclass
class Condition:
    name: str
    group: str                     # "chain" | "price"
    passed: bool | None            # None = cannot be evaluated (data unavailable)
    detail: str


@dataclass
class Signal:
    action: str
    direction: str | None
    bull_score: float
    bear_score: float
    sentiment: str
    confidence: float
    strength: str
    components: list[ComponentScore]
    conditions: dict               # {"CE": [Condition...], "PE": [...]}
    confirmations: int
    conflicts: list[str]
    reasons: list[str]
    blockers: list[str]
    strike: StrikeChoice | None
    plan: OciPlan | None
    rejected_strikes: list
    generated_at: datetime
    key: str
    spot: float
    expiry: date | None = None


@dataclass
class Context:
    df: pd.DataFrame
    spot: float
    step: float
    expiry: date
    now: datetime
    tech: TechState | None
    prev_df: pd.DataFrame | None
    momentum_pct: float | None     # spot change over the lookback window
    data_block: str                # reason the data cannot be traded on ('' = fine)
    funds: float
    open_exposure: float
    day: DayState
    lot_size: int
    years: float                   # time to expiry
    freeze_qty: int | None = None
    open_positions: int = 0
    unrealized: float = 0.0
    session_open_min: int = 9 * 60 + 15
    session_close_min: int = 15 * 60 + 30


def _clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


def _from_signed(s: float) -> tuple[float, float]:
    """Signed lean (-1 bearish .. +1 bullish) -> complementary (bull, bear) scores."""
    bull = 50 + 50 * _clamp(s, -1, 1)
    return bull, 100 - bull


# ----------------------------------------------------------------------------- components
def score_oi(an: ChainAnalysis) -> tuple[tuple[float, float] | None, str]:
    """Where the big open-interest walls sit relative to the spot: room to run, wall balance and max-pain pull."""
    subs, why = [], []
    s, r = an.support, an.resistance
    if s and r:
        ds, dr = an.spot - s.strike, r.strike - an.spot
        share_room = dr / (ds + dr) if ds + dr > 0 else 0.5
        subs.append(_clamp((share_room - 0.25) / 0.5))
        why.append(f"support {s.strike:,.0f} is {ds:,.0f} pts below, resistance {r.strike:,.0f} is {dr:,.0f} pts above")
        total = s.oi + r.oi
        if total > 0:
            subs.append(_clamp((s.oi / total - 0.3) / 0.4))
            why.append(f"put wall OI {s.oi:,.0f} vs call wall OI {r.oi:,.0f}")
    if an.max_pain is not None:
        subs.append(0.5 + 0.5 * _clamp((an.max_pain - an.spot) / (3 * an.step), -1, 1))
        why.append(f"max pain {an.max_pain:,.0f}")
    if not subs:
        return None, "Open interest is too thin to define levels"
    bull = 100 * sum(subs) / len(subs)
    return (bull, 100 - bull), "; ".join(why)


def score_oi_change(an: ChainAnalysis, rules_min_ratio: float) -> tuple[tuple[float, float] | None, str]:
    if an.flow_net is None:
        return None, "Change in OI is not available from the data source"
    shrink = 1.0 if an.flow_ratio_pct is None else _clamp(an.flow_ratio_pct / rules_min_ratio) if rules_min_ratio > 0 else 1.0
    ce, pe = an.side_flow["ce"], an.side_flow["pe"]
    text = f"call OI {ce['label']}" + (f" ({ce['oi_chg']:+,.0f})" if ce["oi_chg"] is not None else "") + \
           f", put OI {pe['label']}" + (f" ({pe['oi_chg']:+,.0f})" if pe["oi_chg"] is not None else "")
    if shrink < 1:
        text += f"; flow is only {an.flow_ratio_pct:.2f}% of band OI so it is discounted"
    return _from_signed(an.flow_net * shrink), text


def score_price_action(t: TechState | None, momentum_pct: float | None, rules: SignalRules) -> tuple[tuple[float, float] | None, str]:
    if t is None:
        return None, "Candle data unavailable"
    parts, why = [], []
    if t.pat_bull or t.pat_bear:
        parts.append((0.35, t.pat_bull - t.pat_bear))
        why.append("bullish pattern" if t.pat_bull > t.pat_bear else "bearish pattern")
    else:
        parts.append((0.35, 0.0))
        why.append("no candlestick pattern")
    if t.candles is not None:
        parts.append((0.25, t.candles))
        why.append(f"last 3 candles {'up' if t.candles > 0.2 else 'down' if t.candles < -0.2 else 'mixed'}")
    if t.structure is not None:
        parts.append((0.20, t.structure))
        why.append("higher highs/lows" if t.structure > 0.2 else "lower highs/lows" if t.structure < -0.2 else "no clear structure")
    if momentum_pct is not None:
        parts.append((0.20, _clamp(momentum_pct / (2 * rules.momentum_min_pct), -1, 1)))
        why.append(f"spot {momentum_pct:+.2f}% over the window")
    w = sum(p[0] for p in parts)
    return _from_signed(sum(a * b for a, b in parts) / w), ", ".join(why)


def score_pcr(an: ChainAnalysis, rules) -> tuple[tuple[float, float] | None, str]:
    if an.pcr_oi is None:
        return None, "PCR unavailable"
    mid, half = (rules.pcr_bull + rules.pcr_bear) / 2, (rules.pcr_bull - rules.pcr_bear) / 2
    lean = _clamp((an.pcr_oi - mid) / half if half > 0 else 0.0, -1, 1)
    note = f"PCR {an.pcr_oi:.2f}"
    if an.pcr_oi >= rules.pcr_extreme_high or an.pcr_oi <= rules.pcr_extreme_low:
        lean *= 0.3
        note += " (extreme: possibly overcrowded, discounted)"
    if an.d_pcr is not None:
        lean = 0.7 * lean + 0.3 * _clamp(an.d_pcr / rules.pcr_change_scale, -1, 1)
        note += f", change {an.d_pcr:+.3f}"
    return _from_signed(lean), note


def score_technical(t: TechState | None, rules: SignalRules) -> tuple[tuple[float, float] | None, str]:
    if t is None or t.close is None:
        return None, "Candle data unavailable"
    subs, why = [], []
    if t.vwap is not None and t.atr:
        subs.append(_clamp((t.close - t.vwap) / (t.atr * 0.5), -1, 1))
        why.append(f"price {'above' if t.close > t.vwap else 'below'} VWAP{' (average-price proxy)' if t.vwap_is_proxy else ''}")
    if t.ema_fast is not None and t.ema_slow is not None:
        e = 0.6 * (1 if t.ema_fast > t.ema_slow else -1)
        if t.ema_long is not None:
            e += 0.4 * (1 if t.ema_slow > t.ema_long else -1)
        else:
            e /= 0.6
        subs.append(e)
        why.append("EMAs " + ("rising stack" if e > 0.5 else "falling stack" if e < -0.5 else "mixed"))
    if t.rsi is not None:
        if t.rsi >= rules.rsi_overbought:
            subs.append(-0.3)
            why.append(f"RSI {t.rsi:.0f} overbought")
        elif t.rsi <= rules.rsi_oversold:
            subs.append(0.3)
            why.append(f"RSI {t.rsi:.0f} oversold")
        else:
            subs.append(_clamp((t.rsi - 50) / 20, -1, 1))
            why.append(f"RSI {t.rsi:.0f}")
    if not subs:
        return None, "Indicators unavailable"
    return _from_signed(sum(subs) / len(subs)), ", ".join(why)


# ----------------------------------------------------------------------------- conditions
def _zone(an: ChainAnalysis, side: str, level, ctx: Context, near_pct: float) -> list[float]:
    """Strikes that count as 'near' a level: within one step of it, or within `near_pct` of the spot on that side."""
    ks = np.asarray(an.table.index, dtype=float)
    near = np.abs(ks - level.strike) <= an.step * 1.01 if level else np.zeros(len(ks), dtype=bool)
    pts = ctx.spot * near_pct / 100
    near = near | ((ks <= ctx.spot) & (ks >= ctx.spot - pts)) if side == "pe" else near | ((ks >= ctx.spot) & (ks <= ctx.spot + pts))
    return [float(k) for k in ks[near]]


def _flow_at(an: ChainAnalysis, side: str, strikes: list[float], labels: tuple) -> list[float]:
    return [k for k in strikes if an.table.at[k, f"{side}_class"] in labels]


def conditions_for(direction: str, an: ChainAnalysis, t: TechState | None, ctx: Context, pa: ComponentScore, rules: SignalRules,
                   near_pct: float) -> list[Condition]:
    up = direction == "CE"
    word = "bullish" if up else "bearish"
    out: list[Condition] = []

    mom = ctx.momentum_pct
    if mom is None or t is None or t.close is None or t.ema_fast is None:
        out.append(Condition(f"{word.title()} momentum", "price", None, "Momentum data unavailable"))
    else:
        ok = (mom >= rules.momentum_min_pct and t.close > t.ema_fast) if up else (mom <= -rules.momentum_min_pct and t.close < t.ema_fast)
        out.append(Condition(f"{word.title()} momentum", "price", ok, f"spot {mom:+.2f}% over the window, price {'above' if t.close > t.ema_fast else 'below'} the fast EMA"))

    # CALL: put writing near support, call unwinding near resistance. PUT: call writing near resistance, put unwinding near support.
    w_side, w_level, w_name = ("pe", an.support, "support") if up else ("ce", an.resistance, "resistance")
    u_side, u_level, u_name = ("ce", an.resistance, "resistance") if up else ("pe", an.support, "support")
    if w_level is None:
        out.append(Condition(f"{'Put' if up else 'Call'} writing near {w_name}", "chain", None, f"No {w_name} level identified"))
    else:
        hits = _flow_at(an, w_side, _zone(an, w_side, w_level, ctx, near_pct), (SHORT_BUILDUP, OI_BUILDUP))
        hits = [k for k in hits if an.table.at[k, f"{w_side}_oi_chg"] > 0]
        known = an.table.loc[_zone(an, w_side, w_level, ctx, near_pct), f"{w_side}_oi_chg"].notna().any()
        out.append(Condition(f"{'Put' if up else 'Call'} writing near {w_name}", "chain", (bool(hits) if known else None),
                             f"{w_name} {w_level.strike:,.0f}: " + (f"OI being written at {', '.join(f'{k:,.0f}' for k in hits)}" if hits else
                                                                     "no writing seen" if known else "change in OI unavailable")))
    if u_level is None:
        out.append(Condition(f"{'Call' if up else 'Put'} unwinding near {u_name}", "chain", None, f"No {u_name} level identified"))
    else:
        zone = _zone(an, u_side, u_level, ctx, near_pct)
        labels = (SHORT_COVERING, OI_UNWINDING) if up else (SHORT_COVERING, OI_UNWINDING, LONG_UNWINDING)
        hits = [k for k in _flow_at(an, u_side, zone, labels) if an.table.at[k, f"{u_side}_oi_chg"] < 0]
        known = an.table.loc[zone, f"{u_side}_oi_chg"].notna().any()
        out.append(Condition(f"{'Call' if up else 'Put'} unwinding near {u_name}", "chain", (bool(hits) if known else None),
                             f"{u_name} {u_level.strike:,.0f}: " + (f"OI unwinding at {', '.join(f'{k:,.0f}' for k in hits)}" if hits else
                                                                     "no unwinding seen" if known else "change in OI unavailable")))

    if t is None or t.close is None or t.vwap is None or not t.atr:
        out.append(Condition("VWAP confirmation", "price", None, "VWAP unavailable"))
    else:
        gap = t.close - t.vwap
        ok = gap > rules.vwap_buffer_atr * t.atr if up else gap < -rules.vwap_buffer_atr * t.atr
        out.append(Condition("VWAP confirmation", "price", ok, f"price {gap:+,.1f} pts from VWAP{' (average-price proxy)' if t.vwap_is_proxy else ''}"))

    if t is None or t.rsi is None or t.ema_fast is None or t.ema_slow is None:
        out.append(Condition("RSI and EMA confirmation", "price", None, "RSI / EMA unavailable"))
    else:
        rsi_ok = rules.rsi_bull_min <= t.rsi < rules.rsi_overbought if up else rules.rsi_oversold < t.rsi <= rules.rsi_bear_max
        ema_ok = t.ema_fast > t.ema_slow if up else t.ema_fast < t.ema_slow
        out.append(Condition("RSI and EMA confirmation", "price", rsi_ok and ema_ok, f"RSI {t.rsi:.0f} ({'ok' if rsi_ok else 'not confirming'}), EMA {'ok' if ema_ok else 'not confirming'}"))

    if not pa.available:
        out.append(Condition(f"{word.title()} price action", "price", None, "Candle data unavailable"))
    else:
        s = pa.bull if up else pa.bear
        out.append(Condition(f"{word.title()} price action", "price", s >= rules.component_confirm, f"{pa.detail} (score {s:.0f})"))
    return out


# ----------------------------------------------------------------------------- engine
def sentiment_label(bull: float, bear: float, r: SignalRules) -> str:
    gap = bull - bear
    if gap >= r.sentiment_strong_gap:
        return "Bullish"
    if gap >= r.sentiment_mild_gap:
        return "Mildly bullish"
    if gap <= -r.sentiment_strong_gap:
        return "Bearish"
    if gap <= -r.sentiment_mild_gap:
        return "Mildly bearish"
    return "Neutral"


def _reasons(direction: str, comps: list[ComponentScore], conds: list[Condition], an: ChainAnalysis) -> list[str]:
    up = direction == "CE"
    out = []
    for c in conds:
        if c.passed:
            out.append(f"{c.name}: {c.detail}")
    for c in sorted(comps, key=lambda c: -(c.bull if up else c.bear) if c.available else 0):
        if c.available and (c.bull if up else c.bear) >= 58:
            out.append(f"{c.label} favours {'CALL' if up else 'PUT'} ({c.bull if up else c.bear:.0f}/100): {c.detail}")
    return out


def evaluate(ctx: Context, cfg: OciConfig) -> tuple[Signal, ChainAnalysis]:
    """Full decision for one chain snapshot. Never raises on missing data: it degrades to NO TRADE and says why."""
    r, a = cfg.signal, cfg.analysis
    an = analyze_chain(ctx.df, ctx.spot, ctx.step, a, ctx.prev_df)
    t = ctx.tech
    w = normalised_weights(r.weights)
    raw = {"oi": score_oi(an), "oi_change": score_oi_change(an, a.min_flow_ratio_pct), "price_action": score_price_action(t, ctx.momentum_pct, r),
           "pcr": score_pcr(an, a), "technical": score_technical(t, r)}
    comps = [ComponentScore(k, COMPONENT_LABEL[k], w[k], *(raw[k][0] or (None, None)), raw[k][1]) for k in COMPONENTS]
    active = [c for c in comps if c.weight > 0]                 # a group the user weighted at 0 takes no part, so it cannot "confirm" anything
    avail = [c for c in active if c.available]
    wsum = sum(c.weight for c in avail)
    bull = sum(c.weight * c.bull for c in avail) / wsum if wsum > 0 else 50.0
    bear = sum(c.weight * c.bear for c in avail) / wsum if wsum > 0 else 50.0
    sentiment = sentiment_label(bull, bear, r)

    pa = next(c for c in comps if c.name == "price_action")
    conds = {d: conditions_for(d, an, t, ctx, pa, r, a.near_level_pct) for d in ("CE", "PE")}
    lean = "CE" if bull >= bear else "PE"
    dom, other = (bull, bear) if lean == "CE" else (bear, bull)
    side = (lambda c: c.bull) if lean == "CE" else (lambda c: c.bear)
    opp = (lambda c: c.bear) if lean == "CE" else (lambda c: c.bull)

    blockers: list[str] = []
    if ctx.data_block:
        blockers.append(ctx.data_block)
    minutes = ctx.now.hour * 60 + ctx.now.minute
    if minutes < ctx.session_open_min + r.avoid_open_minutes:
        blockers.append(f"First {r.avoid_open_minutes} minutes of the session: too noisy")
    if minutes >= ctx.session_close_min - r.avoid_close_minutes:
        blockers.append(f"Last {r.avoid_close_minutes} minutes of the session: no new signals")
    if len(avail) < min(3, len(active)):
        blockers.append(f"Only {len(avail)} of {len(active)} indicator groups have data; at least {min(3, len(active))} are needed")
    confirming = [c for c in avail if side(c) >= r.component_confirm]
    conflicts = [c for c in avail if opp(c) >= r.conflict_level]
    need = max(r.min_confirming_components, HARD_MIN_CONFIRMATIONS)
    passed = [c for c in conds[lean] if c.passed]
    if dom < r.min_dominant_score:
        blockers.append(f"Leading side scores {dom:.0f}/100, below the {r.min_dominant_score:g} needed")
    if dom - other < r.min_margin:
        blockers.append(f"Bullish ({bull:.0f}) and bearish ({bear:.0f}) scores are too close (need a {r.min_margin:g}-point gap)")
    if len(confirming) < need:
        blockers.append(f"Only {len(confirming)} indicator group(s) confirm {'CALL' if lean == 'CE' else 'PUT'}; {need} are required")
    if len(conflicts) > r.max_conflicts:
        blockers.append("Indicators conflict: " + ", ".join(c.label for c in conflicts) + f" point the other way (allowed {r.max_conflicts})")
    if len(passed) < r.min_conditions:
        blockers.append(f"Only {len(passed)} of {len(conds[lean])} {'CALL' if lean == 'CE' else 'PUT'} conditions are met; {r.min_conditions} required")
    if r.require_cross_confirmation and not ({c.group for c in passed} >= {"chain", "price"}):
        blockers.append("Needs both option-chain evidence and price / indicator evidence, and one of them is missing")

    conf = 0.40 * dom + 0.25 * min((dom - other) / 40, 1) * 100 + 0.25 * (len(confirming) / max(len(avail), 1)) * 100 + \
        0.10 * (len(passed) / len(conds[lean])) * 100 - 10 * len(conflicts) - 5 * (len(active) - len(avail))
    conf = round(_clamp(conf, 0, 100), 1)
    if not blockers and conf < r.min_confidence:
        blockers.append(f"Confidence {conf:.0f} is below the {r.min_confidence:g} needed")
    strength = "Strong" if dom >= r.strong_score else "Moderate" if dom >= r.moderate_score else "Weak"

    base = dict(bull_score=round(bull, 1), bear_score=round(bear, 1), sentiment=sentiment, confidence=conf, strength=strength, components=comps,
                conditions=conds, confirmations=len(confirming), conflicts=[c.label for c in conflicts], generated_at=ctx.now, spot=ctx.spot,
                expiry=ctx.expiry)
    bar = t.bar_time if t and t.bar_time else ctx.now.strftime("%Y-%m-%d %H:%M")
    if blockers:
        return Signal(NO_TRADE, None, reasons=[], blockers=blockers, strike=None, plan=None, rejected_strikes=[], key=f"NONE|{bar}", **base), an

    atm = atm_strike(ctx.df, ctx.spot)
    choice, rejected = select_strike(ctx.df, lean, ctx.spot, atm, ctx.step, ctx.years, ctx.lot_size, cfg.risk.capital, cfg.strike,
                                     cfg.execution.use_bid_ask, ctx.expiry.strftime("%d%b%y").upper())
    why = None
    if choice is None:
        why = "No strike passes the liquidity / spread filters: " + "; ".join(f"{k:g}: {m}" for k, m in rejected[:4])
    else:
        level = an.resistance if lean == "CE" else an.support
        risk_rules = replace(cfg.risk, lot_size=ctx.lot_size)
        plan, why = build_plan(choice, t.atr if t else None, ctx.spot, level.strike if level else None, risk_rules, ctx.funds, ctx.open_exposure,
                               ctx.freeze_qty)
        if plan is not None:
            block = entry_block(cfg.risk, ctx.day, ctx.now, ctx.open_positions, ctx.unrealized)
            why = block or None
            if not block:
                reasons = _reasons(lean, comps, conds[lean], an)
                return Signal(BUY_CALL if lean == "CE" else BUY_PUT, lean, reasons=reasons, blockers=[], strike=choice, plan=plan,
                              rejected_strikes=rejected, key=f"{lean}|{ctx.expiry}|{choice.strike:g}|{bar}", **base), an
    return Signal(NO_TRADE, None, reasons=[], blockers=[why or "No valid trade plan"], strike=choice, plan=None, rejected_strikes=rejected,
                  key=f"NONE|{bar}", **base), an
