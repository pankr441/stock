"""Option-chain analysis: PCR, support / resistance from open interest, OI build-up and unwinding, IV and volume.

Pure functions (no network, no Streamlit). A chain is a DataFrame indexed by strike with, for each side p in ce / pe:
{p}_ltp, {p}_oi, {p}_oi_chg (day change), {p}_chg_pct (day change of the premium, %), {p}_vol, {p}_iv, {p}_bid, {p}_ask,
{p}_bid_qty, {p}_ask_qty, {p}_delta. Columns a data source does not provide are NaN and are reported as unavailable, never invented.

Meaning of the labels, for the option leg being looked at (day change in OI together with day change in its premium):
    OI up   + premium up   -> Long buildup      OI up   + premium down -> Short buildup (writing)
    OI down + premium up   -> Short covering    OI down + premium down -> Long unwinding
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from oci_config import AnalysisRules

SIDES = ("ce", "pe")
FIELDS = ("ltp", "oi", "oi_chg", "chg_pct", "vol", "iv", "bid", "ask", "bid_qty", "ask_qty", "delta")
LONG_BUILDUP, SHORT_BUILDUP, SHORT_COVERING, LONG_UNWINDING = "Long buildup", "Short buildup", "Short covering", "Long unwinding"
OI_BUILDUP, OI_UNWINDING, NEUTRAL, NA = "OI buildup", "OI unwinding", "Neutral", "n/a"

# Bullish value (+1) or bearish value (-1) of each reading, per option side. Calls written / puts bought = bearish, and so on.
CE_WEIGHT = {SHORT_BUILDUP: -1.0, LONG_BUILDUP: 0.6, SHORT_COVERING: 1.0, LONG_UNWINDING: -0.6, OI_BUILDUP: -0.6, OI_UNWINDING: 0.4}
PE_WEIGHT = {SHORT_BUILDUP: 1.0, LONG_BUILDUP: -0.6, SHORT_COVERING: -1.0, LONG_UNWINDING: 0.6, OI_BUILDUP: 0.6, OI_UNWINDING: -0.4}
FLOW_WEIGHT = {"ce": CE_WEIGHT, "pe": PE_WEIGHT}


@dataclass(frozen=True)
class Level:
    strike: float
    kind: str                 # "support" (put OI at or below spot) | "resistance" (call OI at or above spot)
    oi: float
    oi_chg: float | None
    strength: float           # 0-1, share of the largest OI on its side
    distance: float           # points from the spot


@dataclass
class ChainAnalysis:
    table: pd.DataFrame                           # per-strike frame with the derived columns
    spot: float
    atm: float
    step: float
    pcr_oi: float | None
    pcr_band: float | None
    pcr_vol: float | None
    pcr_prev: float | None
    d_pcr: float | None
    max_pain: float | None
    call_wall: float | None
    put_wall: float | None
    levels: list[Level]
    support: Level | None
    resistance: Level | None
    side_flow: dict                               # {"ce": {...}, "pe": {...}} aggregate reading per side
    flow_net: float | None                        # -1 (bearish flow) .. +1 (bullish flow)
    flow_ratio_pct: float | None
    iv: dict
    volume: dict
    coverage: dict                                # share of band strikes that have each optional field
    notes: list[str] = field(default_factory=list)


def normalize_chain(df: pd.DataFrame) -> pd.DataFrame:
    """Numeric copy with every expected column present (NaN where the source gave nothing); zero bid / ask / IV mean 'no quote'."""
    out = df.copy()
    out.index = out.index.astype(float)
    for s in SIDES:
        for f in FIELDS:
            col = f"{s}_{f}"
            out[col] = pd.to_numeric(out[col], errors="coerce") if col in out.columns else np.nan
        for f in ("bid", "ask", "iv", "bid_qty", "ask_qty"):
            out.loc[out[f"{s}_{f}"] <= 0, f"{s}_{f}"] = np.nan
        out[f"{s}_oi"] = out[f"{s}_oi"].fillna(0.0)
        out[f"{s}_vol"] = out[f"{s}_vol"].fillna(0.0)
    return out.sort_index()


def pcr(df: pd.DataFrame, lo: float | None = None, hi: float | None = None, col: str = "oi") -> float | None:
    sub = df if lo is None else df[(df.index >= lo) & (df.index <= hi)]
    ce, pe = sub[f"ce_{col}"].sum(), sub[f"pe_{col}"].sum()
    return float(pe / ce) if ce > 0 else None


def max_pain(df: pd.DataFrame) -> float | None:
    if df["ce_oi"].sum() + df["pe_oi"].sum() == 0:
        return None
    k = df.index.to_numpy(dtype=float)
    pain = [(df["ce_oi"].to_numpy() * np.clip(x - k, 0, None)).sum() + (df["pe_oi"].to_numpy() * np.clip(k - x, 0, None)).sum() for x in k]
    return float(k[int(np.argmin(pain))])


def atm_strike(df: pd.DataFrame, spot: float) -> float:
    k = df.index.to_numpy(dtype=float)
    return float(k[np.abs(k - spot).argmin()])


def classify(oi_chg: float, oi: float, prem_chg_pct: float, rules: AnalysisRules) -> str:
    """Reading of one leg. A change in OI below `buildup_pct` of the strike's previous OI is Neutral; a missing premium change gives the generic OI label."""
    if oi_chg is None or oi_chg != oi_chg:
        return NA
    prev_oi = oi - oi_chg
    pct = oi_chg / prev_oi * 100 if prev_oi > 0 else (100.0 if oi_chg > 0 else 0.0)
    if abs(pct) < rules.buildup_pct:
        return NEUTRAL
    up = oi_chg > 0
    if prem_chg_pct is None or prem_chg_pct != prem_chg_pct or abs(prem_chg_pct) < rules.price_move_pct:
        return OI_BUILDUP if up else OI_UNWINDING
    if up:
        return LONG_BUILDUP if prem_chg_pct > 0 else SHORT_BUILDUP
    return SHORT_COVERING if prem_chg_pct > 0 else LONG_UNWINDING


def _levels(df: pd.DataFrame, spot: float, rules: AnalysisRules) -> list[Level]:
    out: list[Level] = []
    for kind, side, mask in (("support", "pe", df.index <= spot), ("resistance", "ce", df.index >= spot)):
        sub = df[mask]
        oi = sub[f"{side}_oi"]
        chg = sub[f"{side}_oi_chg"].fillna(0.0)
        eff = (oi + 0.5 * chg).clip(lower=0)                 # a growing wall is stronger, a collapsing one weaker
        if eff.empty or eff.max() <= 0:
            continue
        strength = eff / eff.max()
        keep = strength[strength >= rules.level_min_strength].sort_values(ascending=False).head(rules.levels_each_side)
        for k, s in keep.items():
            c = sub.at[k, f"{side}_oi_chg"]
            out.append(Level(float(k), kind, float(sub.at[k, f"{side}_oi"]), None if c != c else float(c), float(s), float(abs(k - spot))))
    return out


def _side_flow(df: pd.DataFrame, side: str, band: pd.Index, rules: AnalysisRules) -> dict:
    """Aggregate reading of one option side over the band: total change in OI, its premium-weighted price change and the resulting label."""
    sub = df.loc[band]
    chg = sub[f"{side}_oi_chg"]
    known = chg.notna()
    if not known.any():
        return {"label": NA, "oi_chg": None, "oi_chg_pct": None, "prem_chg_pct": None, "strikes": 0}
    total_chg = float(chg[known].sum())
    oi_now = float(sub.loc[known, f"{side}_oi"].sum())
    base = oi_now - total_chg
    prem = sub.loc[known, f"{side}_chg_pct"]
    weights = sub.loc[known, f"{side}_oi"]
    ok = prem.notna() & (weights > 0)
    prem_chg = float(np.average(prem[ok], weights=weights[ok])) if ok.any() else None
    return {"label": classify(total_chg, oi_now, prem_chg, rules), "oi_chg": total_chg, "oi_chg_pct": total_chg / base * 100 if base > 0 else None,
            "prem_chg_pct": prem_chg, "strikes": int(known.sum())}


def analyze_chain(df: pd.DataFrame, spot: float, step: float, rules: AnalysisRules, prev: pd.DataFrame | None = None) -> ChainAnalysis:
    """Everything derived from one chain (and optionally the chain from `history_lookback_min` ago, for the changes)."""
    df = normalize_chain(df)
    atm = atm_strike(df, spot)
    lo, hi = atm - rules.band_strikes * step, atm + rules.band_strikes * step
    band = df.index[(df.index >= lo) & (df.index <= hi)]
    notes: list[str] = []

    pcr_oi, pcr_band, pcr_vol = pcr(df), pcr(df, lo, hi), pcr(df, col="vol")
    pcr_prev = pcr(normalize_chain(prev)) if prev is not None and len(prev) else None
    d_pcr = pcr_oi - pcr_prev if pcr_oi is not None and pcr_prev is not None else None

    t = df.copy()
    for s in SIDES:
        prev_oi = (t[f"{s}_oi"] - t[f"{s}_oi_chg"]).where(lambda x: x > 0)
        t[f"{s}_oi_chg_pct"] = t[f"{s}_oi_chg"] / prev_oi * 100
        t[f"{s}_class"] = [classify(c, o, p, rules) for c, o, p in zip(t[f"{s}_oi_chg"], t[f"{s}_oi"], t[f"{s}_chg_pct"])]
        avg_vol = t.loc[band, f"{s}_vol"].mean() if len(band) else 0.0
        t[f"{s}_vol_spike"] = (t[f"{s}_vol"] >= rules.volume_spike_mult * avg_vol) & (avg_vol > 0) & t.index.isin(band)
        t[f"{s}_significant"] = t[f"{s}_class"].isin([LONG_BUILDUP, SHORT_BUILDUP, SHORT_COVERING, LONG_UNWINDING, OI_BUILDUP, OI_UNWINDING])
    t["in_band"] = t.index.isin(band)

    levels = _levels(df, spot, rules)
    sup = [lv for lv in levels if lv.kind == "support"]
    res = [lv for lv in levels if lv.kind == "resistance"]
    support = min(sup, key=lambda lv: lv.distance) if sup else None
    resistance = min(res, key=lambda lv: lv.distance) if res else None
    t["level"] = ""
    for lv in levels:
        t.at[lv.strike, "level"] = lv.kind
    if not levels:
        notes.append("Not enough open interest to define support / resistance levels")

    flows = {s: _side_flow(t, s, band, rules) for s in SIDES}
    raw = AnalysisRules(buildup_pct=0.0, price_move_pct=rules.price_move_pct)     # every non-zero change counts towards the flow
    num = den = 0.0
    for s in SIDES:
        for k in band:
            c = t.at[k, f"{s}_oi_chg"]
            if c != c or c == 0:
                continue
            label = classify(c, t.at[k, f"{s}_oi"], t.at[k, f"{s}_chg_pct"], raw)
            if label not in FLOW_WEIGHT[s]:
                continue
            otm = (k >= atm) if s == "ce" else (k <= atm)
            m = abs(c) / (1 + abs(k - spot) / step / 4.0) * (1.0 if otm else 0.5)
            num += FLOW_WEIGHT[s][label] * m
            den += m
    band_oi = float(t.loc[band, "ce_oi"].sum() + t.loc[band, "pe_oi"].sum())
    abs_chg = float(t.loc[band, "ce_oi_chg"].abs().sum() + t.loc[band, "pe_oi_chg"].abs().sum())
    flow_ratio = abs_chg / band_oi * 100 if band_oi > 0 else None
    flow_net = num / den if den > 0 else None

    cov = {f: float(t.loc[band, f"ce_{f}"].notna().mean()) if len(band) else 0.0 for f in ("oi_chg", "chg_pct", "bid", "ask", "bid_qty", "ask_qty", "iv")}
    if cov["oi_chg"] < 0.5:
        notes.append("Change in OI is unavailable for most strikes - OI-flow analysis is limited")
    if cov["chg_pct"] < 0.5:
        notes.append("Premium change is unavailable - build-up cannot be separated into long build-up / short build-up")

    a = t.loc[atm]
    ce_iv, pe_iv = a["ce_iv"], a["pe_iv"]
    ivs = [x for x in (ce_iv, pe_iv) if x == x]
    atm_iv = float(np.mean(ivs)) if ivs else None
    prev_iv = None
    if prev is not None and len(prev):
        pn = normalize_chain(prev)
        pa = pn.loc[atm_strike(pn, spot)]
        pv = [x for x in (pa["ce_iv"], pa["pe_iv"]) if x == x]
        prev_iv = float(np.mean(pv)) if pv else None
    iv = {"atm_iv": atm_iv, "ce_iv": None if ce_iv != ce_iv else float(ce_iv), "pe_iv": None if pe_iv != pe_iv else float(pe_iv),
          "skew": float(pe_iv - ce_iv) if ce_iv == ce_iv and pe_iv == pe_iv else None,
          "change": atm_iv - prev_iv if atm_iv is not None and prev_iv is not None else None, "reading": "IV unavailable"}
    if atm_iv is not None:
        level = "High IV: options are expensive, a premium crush is possible" if atm_iv >= rules.iv_high_pct else \
                "Low IV: options are cheap" if atm_iv <= rules.iv_low_pct else "Normal IV"
        sk = iv["skew"]
        skew = "" if sk is None else (" Put IV above call IV: downside protection is in demand." if sk >= rules.iv_skew_pts
                                      else " Call IV above put IV: upside demand." if sk <= -rules.iv_skew_pts else "")
        rising = "" if iv["change"] is None else (" IV is rising." if iv["change"] > 0.2 else " IV is falling." if iv["change"] < -0.2 else "")
        iv["reading"] = level + "." * (not level.endswith(".")) + skew + rising

    vol = {"ce": float(t.loc[band, "ce_vol"].sum()), "pe": float(t.loc[band, "pe_vol"].sum())}
    vol["ratio"] = vol["pe"] / vol["ce"] if vol["ce"] > 0 else None
    vol["spikes"] = [(float(k), s.upper()) for s in SIDES for k in t.index[t[f"{s}_vol_spike"]]]
    vol["top"] = [(float(k), int(t.at[k, "ce_vol"] + t.at[k, "pe_vol"])) for k in (t.loc[band, "ce_vol"] + t.loc[band, "pe_vol"]).nlargest(3).index]
    vol["reading"] = ("Put volume dominates" if vol["ratio"] and vol["ratio"] > 1.2 else "Call volume dominates" if vol["ratio"] and vol["ratio"] < 0.8
                      else "Balanced volume") if vol["ratio"] is not None else "Volume unavailable"

    return ChainAnalysis(
        table=t, spot=float(spot), atm=atm, step=float(step), pcr_oi=pcr_oi, pcr_band=pcr_band, pcr_vol=pcr_vol, pcr_prev=pcr_prev, d_pcr=d_pcr,
        max_pain=max_pain(df), call_wall=float(df["ce_oi"].idxmax()) if df["ce_oi"].sum() > 0 else None,
        put_wall=float(df["pe_oi"].idxmax()) if df["pe_oi"].sum() > 0 else None, levels=levels, support=support, resistance=resistance,
        side_flow=flows, flow_net=flow_net, flow_ratio_pct=flow_ratio, iv=iv, volume=vol, coverage=cov, notes=notes)


def pcr_reading(pcr_value: float | None, rules: AnalysisRules) -> str:
    if pcr_value is None:
        return "PCR unavailable"
    if pcr_value >= rules.pcr_extreme_high:
        return "Extremely high PCR: very bullish positioning but may be overcrowded"
    if pcr_value >= rules.pcr_bull:
        return "High PCR: put writing dominates, supportive"
    if pcr_value <= rules.pcr_extreme_low:
        return "Extremely low PCR: very bearish positioning but may be overcrowded"
    if pcr_value <= rules.pcr_bear:
        return "Low PCR: call writing dominates, capping the market"
    return "Balanced PCR"
