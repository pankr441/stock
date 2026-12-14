"""Strike selection: the most suitable CALL / PUT strike near the spot, rejecting illiquid or wide-spread contracts.

Candidates are the ATM strike plus a few ITM and OTM strikes. Each must pass hard filters (premium, open interest, volume, spread, quote depth,
delta band, IV sanity, cost); the survivors are ranked by closeness to the target delta, liquidity, spread and relative IV.
Every rejection is reported so the page can say why a strike was skipped.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from oci_analysis import normalize_chain
from oci_config import StrikeRules
from options_chain import bs_delta, moneyness


@dataclass
class StrikeChoice:
    strike: float
    kind: str                 # "CE" | "PE"
    moneyness: str
    symbol: str | None
    ltp: float
    bid: float | None
    ask: float | None
    spread_pct: float | None
    oi: int
    volume: int
    iv: float | None
    delta: float
    entry: float              # price an order would pay: the ask when quoted, otherwise the last price
    lot_cost: float
    score: float
    notes: list[str] = field(default_factory=list)


@dataclass
class _Candidate:
    strike: float
    ltp: float
    bid: float | None
    ask: float | None
    spread: float | None
    oi: float
    vol: float
    iv: float | None
    delta: float
    entry: float


def contract_id(df: pd.DataFrame, strike: float, kind: str, expiry_label: str) -> str:
    """Broker symbol when the chain has one, otherwise a stable synthetic id (used by the paper trader only)."""
    col = f"{kind.lower()}_sym"
    sym = df.at[strike, col] if col in df.columns else None
    return sym if isinstance(sym, str) and sym else f"NIFTY-{expiry_label}-{strike:g}-{kind}"


def _nan_to_none(x) -> float | None:
    return None if x != x else float(x)


def _check(r: pd.Series, k: float, kind: str, spot: float, years: float, lot_size: int, capital: float, atm_iv: float | None,
           rules: StrikeRules, use_ask: bool) -> _Candidate | str:
    """A candidate, or the reason this strike is not acceptable."""
    p = kind.lower()
    ltp, oi, vol = r[f"{p}_ltp"], float(r[f"{p}_oi"]), float(r[f"{p}_vol"])
    bid, ask = r[f"{p}_bid"], r[f"{p}_ask"]
    if not ltp or ltp != ltp or ltp < rules.min_premium:
        return f"premium {ltp if ltp == ltp else 'n/a'} below the minimum {rules.min_premium:g}"
    if oi < rules.min_oi:
        return f"open interest {oi:,.0f} below {rules.min_oi:,}"
    if vol < rules.min_volume:
        return f"volume {vol:,.0f} below {rules.min_volume:,}"
    spread = None
    if bid == bid and ask == ask and ask >= bid > 0:
        spread = (ask - bid) / ((ask + bid) / 2) * 100
        if spread > rules.max_spread_pct:
            return f"bid-ask spread {spread:.1f}% is wider than {rules.max_spread_pct:g}%"
    elif not rules.allow_unknown_spread:
        return "no live bid / ask quote, spread unknown"
    for name, qty in (("bid", r[f"{p}_bid_qty"]), ("ask", r[f"{p}_ask_qty"])):
        if qty == qty and qty < rules.min_quote_lots * lot_size:
            return f"{name} quantity {qty:,.0f} is below {rules.min_quote_lots:g} lot"
    iv = r[f"{p}_iv"]
    delta = r[f"{p}_delta"]
    if delta != delta:
        delta = bs_delta(spot, k, years, iv, kind)
    if delta != delta:
        return "delta unavailable (no IV)"
    if not rules.delta_min <= abs(delta) <= rules.delta_max:
        return f"delta {abs(delta):.2f} outside {rules.delta_min:g}-{rules.delta_max:g}"
    if iv == iv and atm_iv and iv > rules.max_iv_vs_atm * atm_iv:
        return f"IV {iv:.1f}% is far above the ATM IV {atm_iv:.1f}%"
    entry = float(ask) if use_ask and ask == ask else float(ltp)
    if entry * lot_size > capital * rules.max_premium_pct_capital / 100:
        return f"one lot costs ₹{entry * lot_size:,.0f}, above {rules.max_premium_pct_capital:g}% of capital"
    return _Candidate(k, float(ltp), _nan_to_none(bid), _nan_to_none(ask), spread, oi, vol, _nan_to_none(iv), abs(float(delta)), entry)


def select_strike(df: pd.DataFrame, direction: str, spot: float, atm: float, step: float, years: float, lot_size: int, capital: float,
                  rules: StrikeRules, use_ask: bool = True, expiry_label: str = "") -> tuple[StrikeChoice | None, list[tuple[float, str]]]:
    """(best strike or None, [(strike, why rejected)]). `direction` is "CE" or "PE"."""
    df = normalize_chain(df)
    kind = direction
    atm_iv_vals = [x for x in (df.loc[atm, "ce_iv"], df.loc[atm, "pe_iv"]) if x == x] if atm in df.index else []
    atm_iv = float(np.mean(atm_iv_vals)) if atm_iv_vals else None

    sign = -1 if kind == "CE" else 1                     # ITM lies below the ATM for calls and above it for puts
    strikes = [round(atm + sign * i * step, 4) for i in range(rules.itm_strikes, 0, -1)] + [atm] + \
              [round(atm - sign * i * step, 4) for i in range(1, rules.otm_strikes + 1)]
    cands: list[_Candidate] = []
    rejected: list[tuple[float, str]] = []
    for k in strikes:
        if k not in df.index:
            continue
        res = _check(df.loc[k], k, kind, spot, years, lot_size, capital, atm_iv, rules, use_ask)
        if isinstance(res, str):
            rejected.append((k, res))
        else:
            cands.append(res)
    if not cands:
        return None, rejected

    max_vol, max_oi = max(c.vol for c in cands), max(c.oi for c in cands)
    wsum = rules.w_delta + rules.w_liquidity + rules.w_spread + rules.w_iv
    best, best_score = None, -1.0
    for c in cands:
        s_delta = 1 - min(abs(c.delta - rules.target_delta) / 0.25, 1)
        s_liq = 0.5 * c.vol / max_vol + 0.5 * c.oi / max_oi
        s_spread = 0.3 if c.spread is None else max(1 - c.spread / rules.max_spread_pct, 0.0) if rules.max_spread_pct > 0 else 1.0
        s_iv = 0.5 if c.iv is None or not atm_iv else 1 - min(max(c.iv / atm_iv - 0.9, 0) / max(rules.max_iv_vs_atm - 0.9, 1e-9), 1)
        score = 100 * (rules.w_delta * s_delta + rules.w_liquidity * s_liq + rules.w_spread * s_spread + rules.w_iv * s_iv) / wsum
        if score > best_score:
            best, best_score = c, score
    c = best
    notes = ["bid-ask spread unknown"] if c.spread is None else []
    return StrikeChoice(c.strike, kind, moneyness(c.strike, atm, kind), contract_id(df, c.strike, kind, expiry_label), c.ltp, c.bid, c.ask, c.spread,
                        int(c.oi), int(c.vol), c.iv, c.delta, c.entry, c.entry * lot_size, round(best_score, 1), notes), rejected
