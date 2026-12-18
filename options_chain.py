"""Options chain analysis. Groww for India; Yahoo Finance for the US (delayed).

A strike is recommended ONLY when the chain passes reliability checks; otherwise the module returns
the reason instead of a guess.
"""
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd
import yfinance as yf

import fo_contracts
from config import AppConfig, OptionsConfig
from data_provider import DataUnavailable, close_minutes, is_forbidden, market_open, now_local
from risk_management import TradePlan


@dataclass
class ChainSnapshot:
    df: pd.DataFrame                 # index = strike
    spot: float
    expiry: date
    fetched_at: datetime
    atm: float
    step: float
    pcr_oi: float | None
    pcr_volume: float | None
    max_pain: float | None
    call_wall: float | None          # strike with the most call OI (resistance)
    put_wall: float | None           # strike with the most put OI (support)
    source: str = "Groww"
    delayed: bool = False
    problems: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def reliable(self) -> bool:
        return not self.problems


@dataclass
class Recommendation:
    kind: str
    strike: float
    moneyness: str
    ltp: float
    delta: float
    iv: float | None
    oi: int
    volume: int
    lot_cost: float
    sl_premium: float
    t1_premium: float
    t2_premium: float
    reasons: list[str]


def norm_cdf(x: float) -> float:
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def bs_delta(spot: float, strike: float, years: float, iv_pct: float, kind: str, rate: float = 0.065) -> float:
    """Black-Scholes delta, used only when the data source omits Greeks."""
    if years <= 0 or iv_pct is None or not iv_pct > 0:
        return float("nan")
    s = iv_pct / 100
    d1 = (math.log(spot / strike) + (rate + s * s / 2) * years) / (s * math.sqrt(years))
    return norm_cdf(d1) if kind == "CE" else norm_cdf(d1) - 1


def nearest_strike(spot: float, strikes) -> float:
    arr = np.asarray(list(strikes), dtype=float)
    return float(arr[np.abs(arr - spot).argmin()])


def moneyness(strike: float, atm: float, kind: str) -> str:
    if abs(strike - atm) < 1e-9:
        return "ATM"
    return ("ITM" if strike < atm else "OTM") if kind == "CE" else ("ITM" if strike > atm else "OTM")


def fmt_strike(k: float) -> str:
    return f"{k:g}"


# ----------------------------------------------------------------------------- expiries
def list_expiries(client, cfg: AppConfig, today: date | None = None, n: int = 4) -> list[date]:
    today = today or now_local(cfg.data).date()
    if cfg.data.options_source == "yahoo":
        try:
            opts = yf.Ticker(cfg.data.options_symbol).options
        except Exception as exc:
            raise DataUnavailable(f"Could not load option expiries: {exc}") from exc
        return sorted(e for e in (date.fromisoformat(x) for x in opts) if e >= today)[:n]
    if client is None:
        raise DataUnavailable("Log in to Groww to load the options chain")
    found: set[date] = set()
    for k in range(2):
        y, m = divmod(today.month - 1 + k, 12)
        try:
            resp = client.get_expiries(exchange=cfg.data.groww_exchange, underlying_symbol=cfg.data.groww_trading_symbol,
                                       year=today.year + y, month=m + 1)
            found |= {date.fromisoformat(e) for e in (resp or {}).get("expiries", [])}
        except Exception as exc:
            # Groww rejects next January's request in December ("Year cannot be in the future"); the current month's answer still stands
            if not (is_forbidden(exc) or (y > 0 and "future" in str(exc).lower())):
                raise
    upcoming = sorted(e for e in found if e >= today)[:n]
    if len(upcoming) < 2:                               # no access to Groww's expiry endpoint, or only the month's last expiry is left: use the public instruments list
        try:
            return fo_contracts.expiries(cfg.data.groww_trading_symbol, today, n, cfg.data.groww_exchange)
        except fo_contracts.ContractsUnavailable as exc:
            if upcoming:
                return upcoming
            raise DataUnavailable(str(exc)) from exc
    return upcoming


# ----------------------------------------------------------------------------- shared helpers
def _max_pain(df: pd.DataFrame) -> float | None:
    if df["ce_oi"].sum() + df["pe_oi"].sum() == 0:
        return None
    strikes = df.index.to_numpy(dtype=float)
    pain = [(df["ce_oi"] * np.clip(k - strikes, 0, None)).sum() + (df["pe_oi"] * np.clip(strikes - k, 0, None)).sum() for k in strikes]
    return float(strikes[int(np.argmin(pain))])


def _finish(df: pd.DataFrame, spot: float, expiry: date, cfg: AppConfig, step: float, source: str, delayed: bool,
            notes: list[str], problems: list[str]) -> ChainSnapshot:
    atm = nearest_strike(spot, df.index)
    ce_oi, pe_oi = df["ce_oi"].sum(), df["pe_oi"].sum()
    ce_v, pe_v = df["ce_vol"].sum(), df["pe_vol"].sum()
    if len(df) < 10:
        problems.append("Too few strikes returned")
    a = df.loc[atm]
    if not (a["ce_ltp"] and a["pe_ltp"] and a["ce_ltp"] > 0 and a["pe_ltp"] > 0):
        problems.append("ATM option premiums are missing or zero")
    if not (a["ce_oi"] > 0 and a["pe_oi"] > 0):
        problems.append("ATM open interest is zero")
    return ChainSnapshot(
        df=df, spot=float(spot), expiry=expiry, fetched_at=now_local(cfg.data), atm=atm, step=step,
        pcr_oi=float(pe_oi / ce_oi) if ce_oi else None, pcr_volume=float(pe_v / ce_v) if ce_v else None,
        max_pain=_max_pain(df), call_wall=float(df["ce_oi"].idxmax()) if ce_oi else None,
        put_wall=float(df["pe_oi"].idxmax()) if pe_oi else None, source=source, delayed=delayed, problems=problems, notes=notes)


# ----------------------------------------------------------------------------- Groww (India)
def _quote_contract(client, cfg: AppConfig, symbol: str) -> dict | None:
    try:
        q = client.get_quote(exchange=getattr(client, f"EXCHANGE_{cfg.data.groww_exchange}"), segment=client.SEGMENT_FNO,
                             trading_symbol=symbol) or {}
    except Exception:
        return None
    oi_chg = q.get("oi_day_change")
    if oi_chg is None and q.get("open_interest") is not None and q.get("previous_open_interest") is not None:
        oi_chg = q["open_interest"] - q["previous_open_interest"]
    return {"oi_chg": oi_chg, "bid": q.get("bid_price"), "ask": q.get("offer_price"),
            "bid_qty": q.get("bid_quantity"), "ask_qty": q.get("offer_quantity"), "chg_pct": q.get("day_change_perc")}


def _fetch_groww(client, cfg: AppConfig, expiry: date) -> ChainSnapshot:
    try:
        resp = client.get_option_chain(exchange=cfg.data.groww_exchange, underlying=cfg.data.groww_trading_symbol,
                                       expiry_date=expiry.isoformat())
    except Exception as exc:
        raise DataUnavailable(f"Option chain request failed: {exc}") from exc
    strikes = (resp or {}).get("strikes") or {}
    spot = (resp or {}).get("underlying_ltp")
    if not strikes or not spot:
        raise DataUnavailable("Option chain response was empty")

    rows, symbols = [], {}
    for k, v in strikes.items():
        row = {"strike": round(float(k), 4)}
        for kind in ("CE", "PE"):
            leg = (v or {}).get(kind) or {}
            g = leg.get("greeks") or {}
            p = kind.lower()
            row.update({f"{p}_ltp": leg.get("ltp"), f"{p}_oi": leg.get("open_interest") or 0, f"{p}_vol": leg.get("volume") or 0,
                        f"{p}_iv": g.get("iv"), f"{p}_delta": g.get("delta"),
                        f"{p}_oi_chg": None, f"{p}_bid": None, f"{p}_ask": None, f"{p}_bid_qty": None, f"{p}_ask_qty": None,
                                                f"{p}_chg_pct": None, f"{p}_sym": leg.get("trading_symbol")})
            if leg.get("trading_symbol"):
                symbols[(row["strike"], kind)] = leg["trading_symbol"]
        rows.append(row)
    df = pd.DataFrame(rows).set_index("strike").sort_index()
    spot_f = float(spot)
    around = df.index[(df.index > spot_f * 0.9) & (df.index < spot_f * 1.1)].to_numpy(dtype=float)
    step = float(np.min(np.diff(around))) if len(around) > 1 else cfg.data.strike_step   # strike spacing differs per instrument
    atm = nearest_strike(spot, df.index)

    near = [(k, kind, sym) for (k, kind), sym in symbols.items() if abs(k - atm) <= cfg.options.strikes_each_side * step]
    failures = 0
    with ThreadPoolExecutor(max_workers=4) as pool:
        for (k, kind, _), res in zip(near, pool.map(lambda x: _quote_contract(client, cfg, x[2]), near)):
            if res is None:
                failures += 1
                continue
            p = kind.lower()
            df.at[k, f"{p}_oi_chg"], df.at[k, f"{p}_bid"], df.at[k, f"{p}_ask"] = res["oi_chg"], res["bid"], res["ask"]
            df.at[k, f"{p}_bid_qty"], df.at[k, f"{p}_ask_qty"], df.at[k, f"{p}_chg_pct"] = res["bid_qty"], res["ask_qty"], res["chg_pct"]
    notes = [f"Change in OI / bid-ask unavailable for {failures} contracts"] if failures else []
    return _finish(df, float(spot), expiry, cfg, step, "Groww", False, notes, [])


# ----------------------------------------------------------------------------- Yahoo (US)
def _yahoo_spot(sym: str) -> float:
    t = yf.Ticker(sym)
    try:
        v = t.fast_info["last_price"]
        if v and v == v:
            return float(v)
    except Exception:
        pass
    h = t.history(period="1d", interval="1m")
    if h is None or h.empty:
        raise DataUnavailable(f"No spot price for {sym}")
    return float(h["Close"].iloc[-1])


def _fetch_yahoo(cfg: AppConfig, expiry: date) -> ChainSnapshot:
    sym = cfg.data.options_symbol
    if not sym:
        raise DataUnavailable("No listed options for this instrument")
    t = yf.Ticker(sym)
    try:
        ch = t.option_chain(expiry.isoformat())
        spot = _yahoo_spot(sym)
    except DataUnavailable:
        raise
    except Exception as exc:
        raise DataUnavailable(f"Option chain request failed: {exc}") from exc
    if ch.calls.empty or ch.puts.empty:
        raise DataUnavailable("Option chain response was empty")

    now = now_local(cfg.data)
    years = max((datetime.combine(expiry, datetime.min.time()) + timedelta(minutes=close_minutes(cfg.data)) - now).total_seconds(), 0) / (365 * 86400)
    out, last_trade = {}, {}
    for kind, frame in (("ce", ch.calls), ("pe", ch.puts)):
        f = frame.copy()
        f["strike"] = f["strike"].astype(float).round(4)
        f = f.drop_duplicates("strike").set_index("strike")
        bid, ask = f["bid"].fillna(0), f["ask"].fillna(0)
        mid = np.where((bid > 0) & (ask > 0), (bid + ask) / 2, f["lastPrice"])
        iv = (f["impliedVolatility"] * 100)
        iv = iv.where(iv >= 1.0)                       # Yahoo emits ~0 IV for dead contracts
        out[kind] = pd.DataFrame({
            f"{kind}_ltp": mid, f"{kind}_oi": f["openInterest"].fillna(0).astype(int), f"{kind}_vol": f["volume"].fillna(0).astype(int),
            f"{kind}_iv": iv, f"{kind}_bid": bid.replace(0, np.nan), f"{kind}_ask": ask.replace(0, np.nan), f"{kind}_oi_chg": np.nan,
            f"{kind}_bid_qty": np.nan, f"{kind}_ask_qty": np.nan, f"{kind}_chg_pct": f.get("percentChange", np.nan)},
            index=f.index)
        out[kind][f"{kind}_delta"] = [bs_delta(spot, k, years, v, kind.upper(), rate=0.045) for k, v in zip(f.index, iv)]
        right = "C" if kind == "ce" else "P"
        out[kind][f"{kind}_sym"] = [f"{sym}|{expiry.isoformat()}|{right}|{float(k):.4f}" for k in f.index]
        last_trade[kind] = f["lastTradeDate"]
    df = out["ce"].join(out["pe"], how="inner").sort_index()
    if df.empty:
        raise DataUnavailable("Option chain has no strikes common to calls and puts")
    near = df.index[(df.index > spot * 0.9) & (df.index < spot * 1.1)].to_numpy(dtype=float)
    step = float(np.min(np.diff(near))) if len(near) > 1 else 1.0
    step = (round(step * 2) / 2) or 1.0

    problems: list[str] = []
    notes = ["Yahoo option data is delayed (~15 min). Open interest updates once a day and change-in-OI is not provided.",
             "Premium = bid/ask midpoint when quoted, otherwise last trade."]
    atm = nearest_strike(spot, df.index)
    if market_open(cfg.data, now):
        utc_now = datetime.now(timezone.utc)
        ages = []
        for kind in ("ce", "pe"):
            ts = last_trade[kind].get(atm)
            if ts is not None and pd.notna(ts):
                ages.append((utc_now - pd.Timestamp(ts).to_pydatetime()).total_seconds() / 60)
        if ages and max(ages) > 45:
            problems.append(f"ATM contracts last traded {max(ages):.0f} min ago (stale quotes)")
    return _finish(df, spot, expiry, cfg, step, "Yahoo", True, notes, problems)


def fetch_chain(client, cfg: AppConfig, expiry: date) -> ChainSnapshot:
    if cfg.data.options_source == "yahoo":
        return _fetch_yahoo(cfg, expiry)
    if cfg.data.options_source == "groww" and client is not None:
        return _fetch_groww(client, cfg, expiry)
    raise DataUnavailable("Log in to Groww to load the options chain" if cfg.data.options_source == "groww"
                          else "This instrument has no listed options")


# ----------------------------------------------------------------------------- analysis
def pcr_reading(pcr: float | None) -> str:
    if pcr is None:
        return "n/a"
    if pcr >= 1.3:
        return "High PCR: heavy put writing, supportive (bullish-leaning)"
    if pcr <= 0.7:
        return "Low PCR: heavy call writing, capping (bearish-leaning)"
    return "Balanced PCR"


def display_table(snap: ChainSnapshot, cfg: AppConfig, width: int = 8) -> pd.DataFrame:
    """Strikes around ATM laid out like a standard chain, with ITM/ATM/OTM tags."""
    c, p = cfg.data.call_label.title(), cfg.data.put_label.title()
    df = snap.df
    keep = df[(df.index >= snap.atm - width * snap.step) & (df.index <= snap.atm + width * snap.step)]
    out = pd.DataFrame({
        f"{c} type": [moneyness(k, snap.atm, "CE") for k in keep.index],
        f"{c} OI": keep["ce_oi"], f"{c} ΔOI": keep["ce_oi_chg"], f"{c} Vol": keep["ce_vol"], f"{c} IV": keep["ce_iv"],
        f"{c} Price": keep["ce_ltp"], "Strike": keep.index,
        f"{p} Price": keep["pe_ltp"], f"{p} IV": keep["pe_iv"], f"{p} Vol": keep["pe_vol"], f"{p} ΔOI": keep["pe_oi_chg"],
        f"{p} OI": keep["pe_oi"], f"{p} type": [moneyness(k, snap.atm, "PE") for k in keep.index],
    })
    return out.reset_index(drop=True)


def recommend_strike(snap: ChainSnapshot | None, direction: str, plan: TradePlan, spot: float,
                     cfg: AppConfig, score: float | None = None) -> tuple[Recommendation | None, str]:
    """(recommendation, "") or (None, why not). Only for reliable, fresh, consistent chain data."""
    oc: OptionsConfig = cfg.options
    if snap is None:
        return None, "Options chain unavailable. No strike recommended."
    if not snap.reliable:
        return None, "Options chain failed validation: " + "; ".join(snap.problems)
    age = (now_local(cfg.data) - snap.fetched_at).total_seconds()
    if age > oc.max_chain_age_s:
        return None, f"Options chain is {age:.0f}s old (limit {oc.max_chain_age_s}s)"
    if abs(snap.spot / spot - 1) * 100 > oc.max_spot_diff_pct:
        return None, f"Chain underlying {snap.spot:,.2f} disagrees with chart price {spot:,.2f}"

    kind, p = direction, direction.lower()
    rate = 0.045 if cfg.data.market == "US" else 0.065
    expiry_dt = datetime.combine(snap.expiry, datetime.min.time()) + timedelta(minutes=close_minutes(cfg.data))
    years = max((expiry_dt - now_local(cfg.data)).total_seconds(), 0) / (365 * 86400)
    # Moneyness by |delta|: in the money 0.60–1.00, at the money about 0.50, out of the money 0.40 or less.
    # A strong setup buys in the money, near 0.70. Anything else buys at the money.
    strong = score is not None and score >= cfg.signal.strong_threshold
    rows = []
    for off in range(-3, 4):
        k = round(snap.atm + off * snap.step, 4)
        if k not in snap.df.index:
            continue
        r = snap.df.loc[k]
        ltp, oi, vol = r[f"{p}_ltp"], int(r[f"{p}_oi"]), int(r[f"{p}_vol"])
        if not ltp or ltp < oc.min_premium or oi < oc.min_oi or vol < oc.min_volume:
            continue
        bid, ask = r[f"{p}_bid"], r[f"{p}_ask"]
        if bid and ask and bid > 0 and (ask - bid) / ((ask + bid) / 2) * 100 > oc.max_spread_pct:
            continue
        delta = r[f"{p}_delta"]
        if delta is None or pd.isna(delta):
            delta = bs_delta(snap.spot, k, years, r[f"{p}_iv"], kind, rate)
        if pd.isna(delta):
            continue
        rows.append((k, {"ltp": float(ltp), "oi": oi, "vol": vol, "delta": abs(float(delta)), "iv": r[f"{p}_iv"]}))
    if not rows:
        return None, "No strike passes the liquidity filters (premium, OI, volume, spread)"
    itm = [row for row in rows if 0.60 <= row[1]["delta"] <= 1.0]
    if strong and itm:
        aim, pool = 0.70, itm
    else:
        aim, pool = oc.target_delta, rows
    k, v = min(pool, key=lambda row: (abs(row[1]["delta"] - aim), -row[1]["vol"]))
    d = v["delta"]
    band = "In the money" if d >= 0.60 else "Out of the money" if d <= 0.40 else "At the money"
    sl = max(v["ltp"] - d * plan.risk_pts, 0.01)
    rec = Recommendation(
        kind=kind, strike=k, moneyness=moneyness(k, snap.atm, kind), ltp=v["ltp"], delta=d,
        iv=None if v["iv"] is None or pd.isna(v["iv"]) else float(v["iv"]), oi=v["oi"], volume=v["vol"],
        lot_cost=v["ltp"] * cfg.risk.lot_size, sl_premium=round(sl, 2),
        t1_premium=round(v["ltp"] + d * abs(plan.t1 - plan.entry), 2), t2_premium=round(v["ltp"] + d * abs(plan.t2 - plan.entry), 2),
        reasons=[f"{band}. Delta {d:.2f} is the closest to {aim:.2f}.", f"OI {v['oi']:,} and volume {v['vol']:,} pass liquidity filters",
                 "Premium levels are delta-based estimates (ignore gamma/theta/IV changes)"]
        + (["Data is delayed - treat prices as indicative"] if snap.delayed else []))
    return rec, ""
