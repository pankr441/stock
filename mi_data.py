"""Market Intelligence data layer: one function per source, all returning `Fetched` (value + source + timestamp + status).

Nothing here is simulated. If a source cannot be read the result carries `ok=False` and a reason; the scoring engine then
treats that factor as neutral and the page says exactly what is missing and why.

Sources: Yahoo Finance (global indices, futures, FX, crude, yields), NSE public website API (GIFT Nifty, indices, breadth,
sectors, India VIX, FII/DII cash, option chain, participant-wise OI), NY Fed (Fed funds), BLS (US CPI / jobs),
World Bank (India GDP / CPI, annual), RBI website (policy repo rate).
"""
import io
import json
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import requests
import yfinance as yf

from mi_http import SourceError, UA, get_json, get_text, nse_json, nse_text

IST = ZoneInfo("Asia/Kolkata")


def now_ist() -> datetime:
    return datetime.now(IST)


@dataclass
class Fetched:
    """What a source returned, and how far it can be trusted."""
    ok: bool
    data: object = None
    source: str = ""
    asof: datetime | None = None          # when the DATA is from (tz-aware, IST)
    fetched: datetime = field(default_factory=now_ist)
    error: str = ""
    note: str = ""

    def age_hours(self) -> float | None:
        return None if self.asof is None else (now_ist() - self.asof).total_seconds() / 3600

    def fresh(self, max_hours: float) -> bool:
        a = self.age_hours()
        return self.ok and a is not None and a <= max_hours

    def status(self, max_hours: float) -> str:
        if not self.ok:
            return "missing"
        return "ok" if self.fresh(max_hours) else "stale"


def _fail(source: str, exc: Exception | str) -> Fetched:
    return Fetched(False, None, source, None, error=str(exc))


def _ist(ts) -> datetime | None:
    if ts is None:
        return None
    t = pd.Timestamp(ts)
    t = t.tz_localize(IST) if t.tzinfo is None else t.tz_convert(IST)
    return t.to_pydatetime()


def _parse_nse_time(s: str) -> datetime | None:
    for fmt in ("%d-%b-%Y %H:%M", "%d-%b-%Y %H:%M:%S", "%d-%b-%Y"):
        try:
            return datetime.strptime(s.strip(), fmt).replace(tzinfo=IST)
        except (ValueError, AttributeError):
            continue
    return None


# ----------------------------------------------------------------------------- quotes (Yahoo)
@dataclass
class Quote:
    symbol: str
    label: str
    group: str
    price: float | None
    prev_close: float | None
    change_pct: float | None
    asof: datetime | None
    source: str
    ok: bool = True
    error: str = ""

    def fresh(self, max_hours: float) -> bool:
        return self.ok and self.asof is not None and (now_ist() - self.asof).total_seconds() / 3600 <= max_hours


GLOBAL_GROUPS = {
    "us": [("^GSPC", "S&P 500"), ("^IXIC", "Nasdaq Composite"), ("^DJI", "Dow Jones")],
    "us_futures": [("ES=F", "S&P 500 futures"), ("NQ=F", "Nasdaq futures"), ("YM=F", "Dow futures")],
    "europe": [("^FTSE", "FTSE 100"), ("^GDAXI", "DAX"), ("^FCHI", "CAC 40")],
    "asia": [("^N225", "Nikkei 225"), ("^HSI", "Hang Seng"), ("^KS11", "Kospi"), ("^AXJO", "ASX 200"), ("000001.SS", "Shanghai Composite")],
}
MACRO_QUOTES = [("INR=X", "USD/INR", "fx"), ("CL=F", "Crude oil (WTI)", "crude"), ("BZ=F", "Brent crude", "crude"),
                ("DX-Y.NYB", "US dollar index", "dollar"), ("^TNX", "US 10-year yield", "yield"), ("GC=F", "Gold", "gold")]


def yahoo_quote(symbol: str, label: str = "", group: str = "") -> Quote:
    """Latest price, previous close and % change for any Yahoo symbol.

    The previous close comes from the daily history, matched against the quote's own date, so it is right even when
    Yahoo's daily bars lag a day (as they do for Asian indices)."""
    label = label or symbol
    try:
        t = yf.Ticker(symbol)
        h = t.history(period="5d", interval="1d", auto_adjust=False)
        md = t.history_metadata or {}
        closes = h["Close"].dropna() if h is not None and not h.empty else pd.Series(dtype=float)
        if closes.empty:
            return Quote(symbol, label, group, None, None, None, None, "Yahoo Finance", False, "no price data")
        rt = md.get("regularMarketTime")
        q_time = _ist(rt) if rt is not None else _ist(closes.index[-1])
        price = md.get("regularMarketPrice") or float(closes.iloc[-1])
        q_date = pd.Timestamp(rt).date() if rt is not None else closes.index[-1].date()
        prev = float(closes.iloc[-2]) if (closes.index[-1].date() == q_date and len(closes) > 1) else float(closes.iloc[-1])
        chg = (price / prev - 1) * 100 if prev else None
        if chg is not None and abs(chg) > 30:       # almost certainly a bad tick
            return Quote(symbol, label, group, float(price), prev, None, q_time, "Yahoo Finance", False, f"implausible change {chg:.0f}%")
        return Quote(symbol, label, group, float(price), prev, chg, q_time, "Yahoo Finance")
    except Exception as exc:
        return Quote(symbol, label, group, None, None, None, None, "Yahoo Finance", False, f"{type(exc).__name__}: {str(exc)[:80]}")


def yahoo_quotes(items: list[tuple]) -> list[Quote]:
    """items = [(symbol, label, group), ...] fetched in parallel, order preserved."""
    with ThreadPoolExecutor(max_workers=8) as pool:
        return list(pool.map(lambda it: yahoo_quote(it[0], it[1], it[2]), items))


def global_quotes() -> Fetched:
    """US, US futures, Europe and Asia as a flat list of Quotes."""
    items = [(s, name, grp) for grp, lst in GLOBAL_GROUPS.items() for s, name in lst]
    qs = yahoo_quotes(items)
    ok = [q for q in qs if q.ok]
    if not ok:
        return _fail("Yahoo Finance", "no global index data could be read")
    return Fetched(True, qs, "Yahoo Finance", max(q.asof for q in ok if q.asof), note=f"{len(ok)} of {len(qs)} symbols read")


# ----------------------------------------------------------------------------- GIFT Nifty + market status (NSE)
@dataclass
class GiftNifty:
    price: float
    day_change: float
    change_pct: float
    expiry: str
    nifty_close: float | None          # NIFTY 50's latest official close (from the same NSE payload)
    gap_pct: float | None              # GIFT Nifty vs that close
    nifty_state: str


def gift_nifty() -> Fetched:
    try:
        j = nse_json("/api/marketStatus")
        g = j.get("giftnifty") or {}
        if not g.get("LASTPRICE"):
            return _fail("NSE (marketStatus)", "GIFT Nifty is not present in NSE's market-status feed")
        cash = next((m for m in j.get("marketState", []) if m.get("market") == "Capital Market"), {})
        nclose = float(cash["last"]) if cash.get("last") not in (None, "") else None
        price = float(g["LASTPRICE"])
        gap = (price / nclose - 1) * 100 if nclose else None
        return Fetched(True, GiftNifty(price, float(g.get("DAYCHANGE") or 0), float(g.get("PERCHANGE") or 0), str(g.get("EXPIRYDATE", "")),
                                       nclose, gap, str(cash.get("marketStatus", ""))),
                       "NSE (GIFT Nifty futures)", _parse_nse_time(g.get("TIMESTMP", "")))
    except SourceError as exc:
        return _fail("NSE (marketStatus)", exc)


# ----------------------------------------------------------------------------- Indian indices, breadth, sectors, VIX (NSE)
SECTORS = ["NIFTY BANK", "NIFTY FINANCIAL SERVICES", "NIFTY IT", "NIFTY AUTO", "NIFTY FMCG", "NIFTY PHARMA", "NIFTY METAL", "NIFTY ENERGY",
           "NIFTY REALTY", "NIFTY PSU BANK", "NIFTY PRIVATE BANK", "NIFTY MEDIA", "NIFTY OIL & GAS", "NIFTY HEALTHCARE INDEX",
           "NIFTY CONSUMER DURABLES"]
SCORING_SECTORS = ["NIFTY BANK", "NIFTY IT", "NIFTY AUTO", "NIFTY FMCG", "NIFTY PHARMA", "NIFTY METAL", "NIFTY ENERGY", "NIFTY REALTY"]


@dataclass
class IndexRow:
    name: str
    last: float
    prev_close: float
    change_pct: float
    open: float | None = None
    high: float | None = None
    low: float | None = None
    advances: int | None = None
    declines: int | None = None
    unchanged: int | None = None
    pe: float | None = None
    year_high: float | None = None
    year_low: float | None = None


@dataclass
class IndiaSnapshot:
    nifty: IndexRow
    banknifty: IndexRow | None
    vix: IndexRow | None
    sectors: list[IndexRow]
    timestamp: datetime | None
    mkt_adv: int | None = None          # advancing / declining stocks across the whole NSE market
    mkt_dec: int | None = None


def _num(x):
    try:
        return None if x in (None, "", "-") else float(x)
    except (TypeError, ValueError):
        return None


def india_snapshot() -> Fetched:
    try:
        j = nse_json("/api/allIndices")
        rows = {r["index"]: r for r in j.get("data", [])}
        if "NIFTY 50" not in rows:
            return _fail("NSE (allIndices)", "NIFTY 50 missing from NSE's all-indices feed")

        def mk(name):
            r = rows.get(name)
            if not r or _num(r.get("last")) is None:
                return None
            return IndexRow(name, float(r["last"]), _num(r.get("previousClose")) or float(r["last"]), _num(r.get("percentChange")) or 0.0,
                            _num(r.get("open")), _num(r.get("high")), _num(r.get("low")),
                            int(r["advances"]) if r.get("advances") not in (None, "") else None,
                            int(r["declines"]) if r.get("declines") not in (None, "") else None,
                            int(r["unchanged"]) if r.get("unchanged") not in (None, "") else None, _num(r.get("pe")),
                            _num(r.get("yearHigh")), _num(r.get("yearLow")))
        snap = IndiaSnapshot(mk("NIFTY 50"), mk("NIFTY BANK"), mk("INDIA VIX"), [x for x in (mk(n) for n in SECTORS) if x], None)
        snap.timestamp = _parse_nse_time(j.get("timestamp", ""))
        snap.mkt_adv = int(j["advances"]) if str(j.get("advances", "")).isdigit() else None
        snap.mkt_dec = int(j["declines"]) if str(j.get("declines", "")).isdigit() else None
        return Fetched(True, snap, "NSE (all indices)", snap.timestamp)
    except SourceError as exc:
        return _fail("NSE (allIndices)", exc)


def daily_candles(symbol: str, period: str = "2y") -> Fetched:
    """Daily OHLC (previous-day levels, daily trend, India VIX percentile). Goes through the app's `fetch_history`, which
    rebuilds the newest session from intraday bars because Yahoo's daily feed lags a day for Indian indices."""
    try:
        from data import fetch_history
        h = fetch_history(symbol, period)
        if h is None or h.empty:
            return _fail("Yahoo Finance", f"no daily data for {symbol}")
        h = h.dropna(subset=["Close"])
        idx = pd.DatetimeIndex(h.index)
        h.index = idx.tz_localize(None) if idx.tz is None else idx.tz_convert(IST).tz_localize(None)
        return Fetched(True, h, "Yahoo Finance", _ist(h.index[-1]))
    except Exception as exc:
        return _fail("Yahoo Finance", exc)


# ----------------------------------------------------------------------------- FII / DII cash flows (NSE) + local history
_STORE = Path("data") / "mi"


def _load_flow_history() -> dict:
    p = _STORE / "fii_dii.json"
    try:
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    except (OSError, ValueError):
        return {}


def _save_flow_history(h: dict) -> None:
    try:
        _STORE.mkdir(parents=True, exist_ok=True)
        (_STORE / "fii_dii.json").write_text(json.dumps(h, indent=0), encoding="utf-8")
    except OSError:
        pass


def fii_dii_cash() -> Fetched:
    """Latest FII/FPI and DII cash-market buy / sell / net (Rs crore). NSE publishes one day at a time, so each day seen is
    kept locally and the trend builds up as the app is used."""
    try:
        rows = nse_json("/api/fiidiiTradeReact")
        if not isinstance(rows, list) or not rows:
            return _fail("NSE (FII/DII)", "empty response")
        hist = _load_flow_history()
        day = None
        for r in rows:
            d = datetime.strptime(r["date"], "%d-%b-%Y").date().isoformat()
            day = day or d
            hist.setdefault(d, {})["FII" if "FII" in r["category"] else "DII"] = {
                "buy": float(r["buyValue"]), "sell": float(r["sellValue"]), "net": float(r["netValue"])}
        _save_flow_history(hist)
        frame = pd.DataFrame([{"date": pd.Timestamp(d), "fii_net": v.get("FII", {}).get("net"), "fii_buy": v.get("FII", {}).get("buy"),
                               "fii_sell": v.get("FII", {}).get("sell"), "dii_net": v.get("DII", {}).get("net"),
                               "dii_buy": v.get("DII", {}).get("buy"), "dii_sell": v.get("DII", {}).get("sell")}
                              for d, v in sorted(hist.items())]).set_index("date")
        asof = datetime.fromisoformat(day).replace(hour=18, tzinfo=IST)       # published after the close
        return Fetched(True, frame, "NSE (FII/DII provisional)", asof,
                       note=f"{len(frame)} day(s) on record" + (" - history builds up as days are fetched" if len(frame) < 5 else ""))
    except (SourceError, KeyError, ValueError) as exc:
        return _fail("NSE (FII/DII)", exc)


# ----------------------------------------------------------------------------- FII index-futures positioning (NSE participant OI)
def _participant_day(day: datetime) -> dict | None:
    url = f"https://nsearchives.nseindia.com/content/nsccl/fao_participant_oi_{day:%d%m%Y}.csv"
    try:
        txt = nse_text(url, timeout=40)
    except SourceError:
        return None
    try:
        df = pd.read_csv(io.StringIO(txt), skiprows=1)
        df.columns = [str(c).strip() for c in df.columns]
        df = df.dropna(subset=["Client Type"])
        row = df[df["Client Type"].astype(str).str.strip() == "FII"].iloc[0]
        return {"date": pd.Timestamp(day.date()), "fut_long": float(row["Future Index Long"]), "fut_short": float(row["Future Index Short"]),
                "call_long": float(row["Option Index Call Long"]), "call_short": float(row["Option Index Call Short"]),
                "put_long": float(row["Option Index Put Long"]), "put_short": float(row["Option Index Put Short"])}
    except (KeyError, IndexError, ValueError):
        return None


def fii_positions(trading_days: int = 8) -> Fetched:
    """FII index-futures long/short open interest for the latest sessions (participant-wise OI, NSE archives)."""
    today = now_ist()
    days = [today - timedelta(days=k) for k in range(0, 16) if (today - timedelta(days=k)).weekday() < 5]
    with ThreadPoolExecutor(max_workers=6) as pool:
        got = [r for r in pool.map(_participant_day, days) if r]
    if not got:
        return _fail("NSE (participant-wise OI)", "no participant OI files could be read")
    df = pd.DataFrame(got).set_index("date").sort_index().tail(trading_days)
    df["net"] = df["fut_long"] - df["fut_short"]
    df["long_pct"] = df["fut_long"] / (df["fut_long"] + df["fut_short"]) * 100
    df["option_bias"] = (df["call_long"] - df["call_short"]) - (df["put_long"] - df["put_short"])     # net long calls minus net long puts
    return Fetched(True, df, "NSE (participant-wise OI)", df.index[-1].to_pydatetime().replace(hour=18, tzinfo=IST))


# ----------------------------------------------------------------------------- macro
@dataclass
class MacroItem:
    label: str
    value: float | None
    text: str
    sub: str
    asof: datetime | None
    source: str
    ok: bool = True
    error: str = ""
    kind: str = ""                     # fx | crude | dollar | yield | gold | policy | inflation | jobs | gdp


def _from_quote(q: Quote, kind: str) -> MacroItem:
    if not q.ok:
        return MacroItem(q.label, None, "n/a", "", None, q.source, False, q.error, kind)
    suffix = " %" if kind == "yield" else ""
    return MacroItem(q.label, q.price, f"{q.price:,.2f}{suffix}", f"{q.change_pct:+.2f}% vs previous close" if q.change_pct is not None else "", q.asof,
                     q.source, True, "", kind)


def market_macro() -> Fetched:
    qs = yahoo_quotes([(s, n, k) for s, n, k in MACRO_QUOTES])
    items = [_from_quote(q, q.group) for q in qs]
    ok = [q for q in qs if q.ok]
    if not ok:
        return _fail("Yahoo Finance", "no currency / commodity data could be read")
    return Fetched(True, {"items": items, "quotes": {q.symbol: q for q in qs}}, "Yahoo Finance", max(q.asof for q in ok if q.asof))


def _bls() -> dict:
    series = {"CUUR0000SA0": "cpi", "LNS14000000": "unemployment", "CES0000000001": "payrolls"}
    try:
        r = requests.post("https://api.bls.gov/publicAPI/v1/timeseries/data/", json={"seriesid": list(series)}, headers={"User-Agent": UA}, timeout=25)
        j = r.json()
    except Exception as exc:
        raise SourceError(f"BLS not reachable ({type(exc).__name__})") from exc
    if j.get("status") != "REQUEST_SUCCEEDED":
        raise SourceError("BLS request was not accepted: " + "; ".join(j.get("message", []))[:100])
    out = {}
    for s in j["Results"]["series"]:
        pts = [(int(d["year"]), int(d["period"][1:]), float(d["value"])) for d in s["data"]
               if d["period"].startswith("M") and d["period"] != "M13" and re.fullmatch(r"-?\d+(\.\d+)?", str(d["value"]).strip())]
        out[series[s["seriesID"]]] = sorted(pts)
    return out


def us_macro() -> Fetched:
    """Fed funds (NY Fed), US CPI inflation, unemployment and payroll change (BLS). Each carries its own date."""
    items: list[MacroItem] = []
    newest = None
    try:
        j = get_json("https://markets.newyorkfed.org/api/rates/unsecured/effr/last/1.json")
        r = j["refRates"][0]
        d = datetime.fromisoformat(r["effectiveDate"]).replace(hour=18, tzinfo=IST)
        items.append(MacroItem("Fed funds (effective)", float(r["percentRate"]), f"{r['percentRate']:.2f}%",
                               f"target range {r['targetRateFrom']:.2f}-{r['targetRateTo']:.2f}%", d, "NY Fed", True, "", "policy"))
        newest = d
    except (SourceError, KeyError, IndexError, ValueError) as exc:
        items.append(MacroItem("Fed funds (effective)", None, "n/a", "", None, "NY Fed", False, str(exc), "policy"))
    try:
        b = _bls()
        cpi, un, nfp = b["cpi"], b["unemployment"], b["payrolls"]
        y, m, v = cpi[-1]
        prev = next((x for x in cpi if x[0] == y - 1 and x[1] == m), None)
        if prev:
            items.append(MacroItem("US CPI inflation (y/y)", (v / prev[2] - 1) * 100, f"{(v / prev[2] - 1) * 100:.1f}%", f"{datetime(y, m, 1):%b %Y}",
                                   datetime(y, m, 28, tzinfo=IST), "BLS", True, "", "inflation"))
        y, m, v = un[-1]
        items.append(MacroItem("US unemployment rate", v, f"{v:.1f}%", f"{datetime(y, m, 1):%b %Y}", datetime(y, m, 28, tzinfo=IST), "BLS", True, "", "jobs"))
        y, m, v = nfp[-1]
        chg = v - nfp[-2][2]
        items.append(MacroItem("US nonfarm payroll change", chg, f"{chg:+,.0f}k", f"{datetime(y, m, 1):%b %Y}", datetime(y, m, 28, tzinfo=IST), "BLS", True, "", "jobs"))
    except (SourceError, KeyError, IndexError, ValueError) as exc:
        items.append(MacroItem("US CPI / jobs", None, "n/a", "", None, "BLS", False, str(exc), "inflation"))
    ok = [i for i in items if i.ok]
    return Fetched(True, items, "NY Fed / BLS", newest or (ok[0].asof if ok else None)) if ok else _fail("NY Fed / BLS", items[0].error)


def india_macro() -> Fetched:
    """RBI policy repo rate (RBI website) and India GDP growth / CPI inflation (World Bank, annual)."""
    items: list[MacroItem] = []
    try:
        txt = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", get_text("https://www.rbi.org.in/")).replace("&nbsp;", " "))
        m = re.search(r"Policy Repo Rate\s*:\s*([\d.]+)\s*%", txt)
        s = re.search(r"Standing Deposit Facility Rate\s*:\s*([\d.]+)\s*%", txt)
        if not m:
            raise SourceError("repo rate not found on the RBI page")
        items.append(MacroItem("RBI policy repo rate", float(m.group(1)), f"{m.group(1)}%", f"SDF {s.group(1)}%" if s else "", now_ist(),
                               "RBI website (as displayed today)", True, "", "policy"))
    except SourceError as exc:
        items.append(MacroItem("RBI policy repo rate", None, "n/a", "", None, "RBI website", False, str(exc), "policy"))
    for code, label, kind in (("NY.GDP.MKTP.KD.ZG", "India GDP growth (annual)", "gdp"), ("FP.CPI.TOTL.ZG", "India CPI inflation (annual)", "inflation")):
        try:
            j = get_json(f"https://api.worldbank.org/v2/country/IND/indicator/{code}?format=json&mrnev=1")
            rec = j[1][0]
            items.append(MacroItem(label, float(rec["value"]), f"{float(rec['value']):.1f}%", f"calendar year {rec['date']}",
                                   datetime(int(rec["date"]), 12, 31, tzinfo=IST), "World Bank", True, "", kind))
        except (SourceError, KeyError, IndexError, TypeError, ValueError) as exc:
            items.append(MacroItem(label, None, "n/a", "", None, "World Bank", False, str(exc), kind))
    ok = [i for i in items if i.ok]
    return Fetched(True, items, "RBI / World Bank", max(i.asof for i in ok)) if ok else _fail("RBI / World Bank", "none reachable")
