"""Live Market Intelligence: load every source (in parallel, with per-source caching) and turn the data into scored readings.

No Streamlit here. The page calls `load_all()` then `build_readings()`; both are pure Python so they can be tested.
Each reading carries its source, data timestamp and a status (ok / stale / missing); stale or missing readings score neutral.
"""
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import numpy as np
import pandas as pd

import mi_data as md
import mi_events as ev
import mi_news as news
import mi_scoring as sc
from mi_config import MIConfig
from mi_data import IST, Fetched
from mi_scoring import Context, Prov, Reading

# name -> (function, cache seconds)
SOURCES = {
    "global": (md.global_quotes, 60), "gift": (md.gift_nifty, 30), "india": (md.india_snapshot, 30),
    "nifty_daily": (lambda: md.daily_candles("^NSEI", "2y"), 600), "vix_daily": (lambda: md.daily_candles("^INDIAVIX", "1y"), 3600),
    "fii": (md.fii_dii_cash, 900), "fii_pos": (md.fii_positions, 3600), "macro": (md.market_macro, 120),
    "us_macro": (md.us_macro, 3600), "india_macro": (md.india_macro, 3600), "news": (news.fetch_news, 300),
    "calendar": (ev.calendar, 600), "next_fomc": (ev.next_fomc, 3600),
}
_cache: dict = {}
_lock = threading.Lock()


def _get(name: str, force: bool) -> Fetched:
    fn, ttl = SOURCES[name]
    with _lock:
        hit = _cache.get(name)
    if hit and not force and time.time() - hit[0] < ttl:
        return hit[1]
    try:
        res = fn()
    except Exception as exc:                                    # a source must never take the page down
        res = Fetched(False, None, name, None, error=f"{type(exc).__name__}: {str(exc)[:100]}")
    with _lock:
        _cache[name] = (time.time(), res)
    return res


def get(name: str, force: bool = False) -> Fetched:
    """One source, with the same per-source caching as `load_all` (for pages that need only a few of them)."""
    return _get(name, force)


def load_all(force: bool = False) -> dict[str, Fetched]:
    with ThreadPoolExecutor(max_workers=8) as pool:
        return dict(zip(SOURCES, pool.map(lambda n: _get(n, force), SOURCES)))


def clear_cache() -> None:
    with _lock:
        _cache.clear()


# ----------------------------------------------------------------------------- helpers
def _prov(f: Fetched, max_hours: float) -> Prov:
    return Prov(f.source, f.asof, f.status(max_hours))


def _avg(qs: list) -> float | None:
    v = [q.change_pct for q in qs if q.ok and q.change_pct is not None]
    return sum(v) / len(v) if v else None


def daily_trend(df: pd.DataFrame) -> tuple[float, str]:
    """Trend of the daily candles: price vs 20-day average, 20 vs 50, MACD histogram, RSI. Score -1..+1."""
    c = df["Close"]
    sma20, sma50 = c.rolling(20).mean(), c.rolling(50).mean()
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    hist = macd - macd.ewm(span=9, adjust=False).mean()
    d = c.diff()
    rs = d.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean() / (-d.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean().replace(0, np.nan)
    rsi = float((100 - 100 / (1 + rs)).iloc[-1])
    votes = [np.sign(c.iloc[-1] - sma20.iloc[-1]), np.sign(sma20.iloc[-1] - sma50.iloc[-1]), np.sign(hist.iloc[-1]), np.sign(rsi - 50)]
    score = float(np.mean(votes)) + (-0.25 if rsi > 75 else 0.25 if rsi < 25 else 0.0)
    txt = (f"close {'above' if votes[0] > 0 else 'below'} the 20-day average, 20-day {'above' if votes[1] > 0 else 'below'} 50-day, "
           f"MACD {'positive' if votes[2] > 0 else 'negative'}, RSI {rsi:.0f}")
    return sc.clip(score), txt


def previous_day(df: pd.DataFrame) -> dict | None:
    """Last session and the one before it (O/H/L/C) from the daily candles."""
    if df is None or len(df) < 3:
        return None
    last, prev = df.iloc[-1], df.iloc[-2]
    return {"last_date": df.index[-1], "last": last, "prev_date": df.index[-2], "prev": prev,
            "pos": float((last["Close"] - prev["Low"]) / max(prev["High"] - prev["Low"], 1e-9))}


def _chain_asof(snap) -> datetime | None:
    for n in snap.notes:
        m = re.search(r"timestamp (\d{2}-\w{3}-\d{4}[ \d:]*)", n)
        if m:
            return md._parse_nse_time(m.group(1).strip())
    return snap.fetched_at.replace(tzinfo=IST) if snap.fetched_at.tzinfo is None else snap.fetched_at


def chain_features(snap, window: int = 6) -> dict:
    """PCR, near-the-money OI change, walls and max pain from an option-chain snapshot."""
    df = snap.df
    near = df[(df.index >= snap.atm - window * snap.step) & (df.index <= snap.atm + window * snap.step)]
    d_put = float(pd.to_numeric(near["pe_oi_chg"], errors="coerce").sum(skipna=True)) if near["pe_oi_chg"].notna().any() else None
    d_call = float(pd.to_numeric(near["ce_oi_chg"], errors="coerce").sum(skipna=True)) if near["ce_oi_chg"].notna().any() else None
    atm = df.loc[snap.atm]
    ivs = [v for v in (atm.get("ce_iv"), atm.get("pe_iv")) if v is not None and v == v and v > 0]
    return {"pcr": snap.pcr_oi, "pcr_vol": snap.pcr_volume, "d_put": d_put, "d_call": d_call, "put_wall": snap.put_wall, "call_wall": snap.call_wall,
            "max_pain": snap.max_pain, "atm_iv": float(np.mean(ivs)) if ivs else None, "spot": snap.spot}


# ----------------------------------------------------------------------------- readings
def build_readings(parts: dict[str, Fetched], analysis, snap, cfg: MIConfig) -> tuple[list[Reading], Context]:
    """Turn the loaded sources, the app's live technical analysis and the option chain into scored readings."""
    age = cfg.max_age_hours
    R: list[Reading] = []

    def add(group, sub, res, prov, why=""):
        score, detail = res if res and res[0] is not None else (None, why)
        R.append(Reading(group, sub, score, detail, prov) if score is not None else sc.missing(group, sub, why or detail, prov.source))

    # ---- global
    g, gift = parts["global"], parts["gift"]
    if gift.ok and gift.data.gap_pct is not None:
        add("global", "gift", sc.s_gift(gift.data.gap_pct), _prov(gift, age["gift"]))
    else:
        R.append(sc.missing("global", "gift", gift.error or "no GIFT Nifty price", gift.source))
    for sub, label, grp in (("us", "US markets", "us"), ("europe", "European markets", "europe"), ("asia", "Asian markets", "asia")):
        if not g.ok:
            R.append(sc.missing("global", sub, g.error, g.source))
            continue
        qs = [q for q in g.data if q.group == grp]
        if sub == "us":                                      # futures include the after-hours move; use them when fresh
            fut = [q for q in g.data if q.group == "us_futures" and q.fresh(age["quotes"])]
            qs = fut or qs
            label = "US index futures" if fut else "US markets"
        fresh = [q for q in qs if q.fresh(age["quotes"])]
        chg = _avg(fresh)
        asof = max((q.asof for q in fresh), default=None)
        if chg is None:
            R.append(sc.missing("global", sub, "no fresh quotes", "Yahoo Finance"))
        else:
            add("global", sub, sc.s_region(label, chg), Prov("Yahoo Finance", asof, "ok"))

    # ---- India trend, volatility, breadth
    ind, nd, vd = parts["india"], parts["nifty_daily"], parts["vix_daily"]
    if ind.ok:
        s = ind.data
        add("india", "momentum", sc.s_momentum(s.nifty.change_pct, s.banknifty.change_pct if s.banknifty else None), _prov(ind, age["quotes"]))
        if s.vix:
            add("volatility", "change", sc.s_vix_change(s.vix.change_pct), _prov(ind, age["quotes"]))
        else:
            R.append(sc.missing("volatility", "change", "India VIX not in the NSE feed", ind.source))
        if s.nifty.advances is not None:
            add("breadth", "advance_decline", sc.s_advance_decline(s.nifty.advances, s.nifty.declines), _prov(ind, age["quotes"]))
        else:
            R.append(sc.missing("breadth", "advance_decline", "no advance/decline counts", ind.source))
        secs = [x for x in s.sectors if x.name in md.SCORING_SECTORS]
        if secs:
            add("breadth", "sectors", sc.s_sectors(sum(x.change_pct > 0 for x in secs), sum(x.change_pct < 0 for x in secs)), _prov(ind, age["quotes"]))
        else:
            R.append(sc.missing("breadth", "sectors", "no sector indices", ind.source))
    else:
        for grp, sub in (("india", "momentum"), ("volatility", "change"), ("breadth", "advance_decline"), ("breadth", "sectors")):
            R.append(sc.missing(grp, sub, ind.error, ind.source))
    pd_ = previous_day(nd.data) if nd.ok else None
    if pd_ and ind.ok:
        pos = float((ind.data.nifty.last - pd_["prev"]["Low"]) / max(pd_["prev"]["High"] - pd_["prev"]["Low"], 1e-9)) if pd_["last_date"].date() == (ind.data.timestamp or md.now_ist()).date() else pd_["pos"]
        add("india", "structure", sc.s_structure(pos), _prov(nd, age["quotes"]))
    else:
        R.append(sc.missing("india", "structure", nd.error or "no daily candles", nd.source))
    vix_level = ind.data.vix.last if ind.ok and ind.data.vix else None
    vix_p = float((vd.data["Close"] < vix_level).mean()) if vd.ok and vix_level is not None else None
    if vix_p is not None:
        add("volatility", "level", sc.s_vix_level(vix_p, vix_level), _prov(vd, age["quotes"]) if ind.ok is False else _prov(ind, age["quotes"]))
    else:
        R.append(sc.missing("volatility", "level", vd.error or "no India VIX history", vd.source))

    # ---- institutions
    fii, pos = parts["fii"], parts["fii_pos"]
    if fii.ok and pd.notna(fii.data["fii_net"].iloc[-1]):
        last = fii.data.iloc[-1]
        add("institutional", "fii_cash", sc.s_fii_cash(float(last["fii_net"])), _prov(fii, age["institutional"]))
        add("institutional", "dii_cash", sc.s_dii_cash(float(last["dii_net"])), _prov(fii, age["institutional"]))
    else:
        for sub in ("fii_cash", "dii_cash"):
            R.append(sc.missing("institutional", sub, fii.error or "no FII/DII data", fii.source))
    if pos.ok:
        df = pos.data
        trend = float(df["net"].iloc[-1] - df["net"].iloc[max(0, len(df) - 6)]) if len(df) >= 3 else None
        add("institutional", "fii_futures", sc.s_fii_futures(float(df["long_pct"].iloc[-1]), trend), _prov(pos, age["institutional"]))
    else:
        R.append(sc.missing("institutional", "fii_futures", pos.error, pos.source))

    # ---- macro
    mac = parts["macro"]
    if mac.ok:
        q = mac.data["quotes"]
        p = _prov(mac, age["quotes"])
        if q["INR=X"].ok and q["INR=X"].change_pct is not None:
            add("macro", "usdinr", sc.s_usdinr(q["INR=X"].change_pct), p)
        else:
            R.append(sc.missing("macro", "usdinr", "USD/INR unavailable", mac.source))
        dxy = q["DX-Y.NYB"].change_pct if q["DX-Y.NYB"].ok else None
        y = q["^TNX"]
        dy = (y.price - y.prev_close) * 100 if y.ok and y.prev_close else None
        res = sc.s_dollar_yields(dxy, dy)
        if res[0] is not None:
            add("macro", "dollar_yields", res, p)
        else:
            R.append(sc.missing("macro", "dollar_yields", "dollar index and yields unavailable", mac.source))
        oil = [q[s].change_pct for s in ("CL=F", "BZ=F") if q[s].ok and q[s].change_pct is not None]
        if oil:
            add("macro", "crude", sc.s_crude(sum(oil) / len(oil)), p)
        else:
            R.append(sc.missing("macro", "crude", "crude unavailable", mac.source))
    else:
        for sub in ("usdinr", "dollar_yields", "crude"):
            R.append(sc.missing("macro", sub, mac.error, mac.source))

    # ---- options
    if snap is not None:
        f = chain_features(snap)
        p = Prov(f"{snap.source} option chain", _chain_asof(snap), "ok" if (md.now_ist() - _chain_asof(snap)).total_seconds() / 3600 <= age["options"] else "stale")
        if f["pcr"]:
            add("options", "pcr", sc.s_pcr(f["pcr"]), p)
        else:
            R.append(sc.missing("options", "pcr", "no open interest", p.source))
        if f["d_put"] is not None and f["d_call"] is not None:
            add("options", "oi_change", sc.s_oi_change(f["d_put"], f["d_call"]), p)
        else:
            R.append(sc.missing("options", "oi_change", "this source does not provide change in OI", p.source))
        add("options", "walls", sc.s_walls(f["spot"], f["put_wall"], f["call_wall"]) if f["put_wall"] and f["call_wall"] else (None, ""), p, "no OI walls")
        if f["max_pain"]:
            add("options", "max_pain", sc.s_max_pain(f["spot"], f["max_pain"]), p)
        else:
            R.append(sc.missing("options", "max_pain", "no max pain", p.source))
    else:
        for sub in ("pcr", "oi_change", "walls", "max_pain"):
            R.append(sc.missing("options", sub, "option chain unavailable", "NSE"))

    # ---- technical
    if analysis is not None:
        d = analysis.decision
        add("technical", "intraday", ((d.bull_score - d.bear_score) / 100, f"signal engine: bullish {d.bull_score:.0f} vs bearish {d.bear_score:.0f}"
                                      + (" (last session)" if analysis.md.status == "HISTORICAL" else "")),
            Prov("Signal engine", md.now_ist(), "ok"))
    else:
        R.append(sc.missing("technical", "intraday", "live candle analysis unavailable", "Signal engine"))
    if nd.ok and len(nd.data) > 60:
        add("technical", "daily", daily_trend(nd.data), _prov(nd, age["quotes"]))
    else:
        R.append(sc.missing("technical", "daily", nd.error or "not enough daily candles", nd.source))

    # ---- news
    nw = parts["news"]
    if nw.ok:
        s = news.summarize(nw.data)
        if s["enough"]:
            add("news", "sentiment", sc.s_news(s["net"]), _prov(nw, age["news"]))
        else:
            R.append(sc.missing("news", "sentiment", "too few opinionated headlines", nw.source))
    else:
        R.append(sc.missing("news", "sentiment", nw.error, nw.source))

    # ---- context: event risk + volatility facts
    cal = parts["calendar"]
    soon = ev.high_impact_soon(cal.data, 24) if cal.ok else []
    hrs = min(((e.when - md.now_ist()).total_seconds() / 3600 for e in soon), default=None)
    atr_pct = None
    if nd.ok and len(nd.data) > 15:
        h = nd.data
        tr = pd.concat([h["High"] - h["Low"], (h["High"] - h["Close"].shift()).abs(), (h["Low"] - h["Close"].shift()).abs()], axis=1).max(axis=1)
        atr_pct = float(tr.rolling(14).mean().iloc[-1] / h["Close"].iloc[-1] * 100)
    ctx = Context(hrs, soon[0].title if soon else "", vix_level, vix_p, gift.data.gap_pct if gift.ok else None, atr_pct)
    return R, ctx
