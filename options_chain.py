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
from mi_http import SourceError, nse_json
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
        if nse_supported(cfg):
            return _nse_expiries(cfg, today, n)
        raise DataUnavailable("Log in to Groww to load the options chain")
    found: set[date] = set()
    try:
        for k in range(2):
            y, m = divmod(today.month - 1 + k, 12)
            resp = client.get_expiries(exchange=cfg.data.groww_exchange, underlying_symbol=cfg.data.groww_trading_symbol,
                                       year=today.year + y, month=m + 1)
            found |= {date.fromisoformat(e) for e in (resp or {}).get("expiries", [])}
    except Exception as exc:
        if not is_forbidden(exc):
            raise
    if not found:                                       # this API key cannot read Groww's expiry endpoint: use the public instruments list
        try:
            return fo_contracts.expiries(cfg.data.groww_trading_symbol, today, n, cfg.data.groww_exchange)
        except fo_contracts.ContractsUnavailable as exc:
            raise DataUnavailable(str(exc)) from exc
    return sorted(e for e in found if e >= today)[:n]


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
    return {"oi_chg": q.get("oi_day_change"), "bid": q.get("bid_price"), "ask": q.get("offer_price")}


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
                        f"{p}_oi_chg": None, f"{p}_bid": None, f"{p}_ask": None, f"{p}_sym": leg.get("trading_symbol")})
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
            f"{kind}_iv": iv, f"{kind}_bid": bid.replace(0, np.nan), f"{kind}_ask": ask.replace(0, np.nan), f"{kind}_oi_chg": np.nan},
            index=f.index)
        out[kind][f"{kind}_delta"] = [bs_delta(spot, k, years, v, kind.upper(), rate=0.045) for k, v in zip(f.index, iv)]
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


# ----------------------------------------------------------------------------- NSE public website (India, no login)
NSE_OPTION_SYMBOLS = {"NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY"}


def nse_supported(cfg: AppConfig) -> bool:
    """NSE's public option chain covers the NSE index options (not BSE Sensex, not stocks here)."""
    return cfg.data.market == "IN" and cfg.data.groww_exchange == "NSE" and (cfg.data.groww_trading_symbol or "") in NSE_OPTION_SYMBOLS


def _nse_expiries(cfg: AppConfig, today: date, n: int) -> list[date]:
    try:
        j = nse_json("/api/option-chain-contract-info", {"symbol": cfg.data.groww_trading_symbol})
    except SourceError as exc:
        raise DataUnavailable(str(exc)) from exc
    exps = sorted({datetime.strptime(x, "%d-%b-%Y").date() for x in j.get("expiryDates", [])})
    return [e for e in exps if e >= today][:n]


def _fetch_nse(cfg: AppConfig, expiry: date) -> ChainSnapshot:
    try:
        j = nse_json("/api/option-chain-v3", {"type": "Indices", "symbol": cfg.data.groww_trading_symbol, "expiry": expiry.strftime("%d-%b-%Y")})
    except SourceError as exc:
        raise DataUnavailable(str(exc)) from exc
    rec = j.get("records") or {}
    spot = rec.get("underlyingValue")
    data = [r for r in rec.get("data", []) if r.get("expiryDates") in (None, expiry.strftime("%d-%b-%Y"))]
    if not data or not spot:
        raise DataUnavailable("NSE option chain response was empty")
    spot = float(spot)
    now = now_local(cfg.data)
    years = max((datetime.combine(expiry, datetime.min.time()) + timedelta(minutes=close_minutes(cfg.data)) - now).total_seconds(), 0) / (365 * 86400)
    rows = []
    for r in data:
        row = {"strike": round(float(r["strikePrice"]), 4)}
        for kind in ("CE", "PE"):
            leg, p = r.get(kind) or {}, kind.lower()
            iv = leg.get("impliedVolatility") or None            # NSE sends 0 for contracts with no meaningful IV
            bid, ask = leg.get("buyPrice1") or None, leg.get("sellPrice1") or None
            row.update({f"{p}_ltp": leg.get("lastPrice"), f"{p}_oi": int(leg.get("openInterest") or 0), f"{p}_vol": int(leg.get("totalTradedVolume") or 0),
                        f"{p}_iv": iv, f"{p}_oi_chg": leg.get("changeinOpenInterest"), f"{p}_bid": bid, f"{p}_ask": ask,
                        f"{p}_delta": bs_delta(spot, row["strike"], years, iv, kind, rate=0.065) if iv else None})
        rows.append(row)
    df = pd.DataFrame(rows).drop_duplicates("strike").set_index("strike").sort_index()
    near = df.index[(df.index > spot * 0.9) & (df.index < spot * 1.1)].to_numpy(dtype=float)
    step = float(np.min(np.diff(near))) if len(near) > 1 else cfg.data.strike_step
    notes = [f"NSE public website feed (timestamp {rec.get('timestamp', 'n/a')}). It is unofficial and may lag the exchange; "
             "log in to Groww for broker-grade data.", "Greeks are estimated from the implied volatility (Black-Scholes)."]
    return _finish(df, spot, expiry, cfg, step, "NSE", True, notes, [])


def _attach_symbols(df: pd.DataFrame, cfg: AppConfig, expiry: date) -> bool:
    """Add Groww trading symbols (ce_sym / pe_sym) to a chain that came from another source, so its contracts can be ordered."""
    try:
        m = fo_contracts.symbols(cfg.data.groww_trading_symbol, expiry, now_local(cfg.data).date(), cfg.data.groww_exchange)
    except fo_contracts.ContractsUnavailable:
        return False
    for kind in ("CE", "PE"):
        df[f"{kind.lower()}_sym"] = [m.get((float(k), kind)) for k in df.index]
    return True


def fetch_chain(client, cfg: AppConfig, expiry: date) -> ChainSnapshot:
    if cfg.data.options_source == "yahoo":
        return _fetch_yahoo(cfg, expiry)
    if cfg.data.options_source == "groww" and client is not None:
        try:
            return _fetch_groww(client, cfg, expiry)
        except DataUnavailable as exc:
            if not (is_forbidden(exc) and nse_supported(cfg)):
                raise
            snap = _fetch_nse(cfg, expiry)               # Groww refused the chain endpoint (403): NSE's public chain + Groww's symbols
            if _attach_symbols(snap.df, cfg, expiry):
                snap.notes.insert(0, "Groww denied access to its option-chain endpoint (HTTP 403), so prices come from NSE's public feed (delayed). "
                                     "Contract symbols come from Groww's instruments list; order prices use Groww live quotes.")
            return snap
    if cfg.data.options_source == "groww" and nse_supported(cfg):
        return _fetch_nse(cfg, expiry)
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
                     cfg: AppConfig) -> tuple[Recommendation | None, str]:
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
    best, best_gap = None, 9.0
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
        gap = abs(abs(float(delta)) - oc.target_delta)
        if gap < best_gap or (gap == best_gap and best and vol > best[1]["vol"]):
            best, best_gap = (k, {"ltp": float(ltp), "oi": oi, "vol": vol, "delta": abs(float(delta)), "iv": r[f"{p}_iv"]}), gap
    if best is None:
        return None, "No strike passes the liquidity filters (premium, OI, volume, spread)"
    k, v = best
    d = v["delta"]
    sl = max(v["ltp"] - d * plan.risk_pts, 0.01)
    rec = Recommendation(
        kind=kind, strike=k, moneyness=moneyness(k, snap.atm, kind), ltp=v["ltp"], delta=d,
        iv=None if v["iv"] is None or pd.isna(v["iv"]) else float(v["iv"]), oi=v["oi"], volume=v["vol"],
        lot_cost=v["ltp"] * cfg.risk.lot_size, sl_premium=round(sl, 2),
        t1_premium=round(v["ltp"] + d * abs(plan.t1 - plan.entry), 2), t2_premium=round(v["ltp"] + d * abs(plan.t2 - plan.entry), 2),
        reasons=[f"Delta {d:.2f} is closest to the {oc.target_delta:.2f} target", f"OI {v['oi']:,} and volume {v['vol']:,} pass liquidity filters",
                 "Premium levels are delta-based estimates (ignore gamma/theta/IV changes)"]
        + (["Data is delayed - treat prices as indicative"] if snap.delayed else []))
    return rec, ""
