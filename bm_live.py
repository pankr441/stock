"""Live snapshot for the benchmark checklist (pure logic): turns NSE live data, daily candles and the app's candle analysis into the
dict that `bm_rules.evaluate` expects. Each benchmark keeps its own source label so the page can show where it came from."""
import pandas as pd


def build_snapshot(india, daily, analysis, market_is_open: bool) -> tuple[dict, dict]:
    """india / daily: `Fetched` from mi_data. analysis: the app's `Analysis` (or None). Returns (snap, extras)."""
    s = india.data
    n = s.nifty
    today = (s.timestamp or pd.Timestamp.now()).date()
    d = daily.data if daily is not None and daily.ok else None
    before = d[d.index.date < today] if d is not None else None
    snap = {"ltp": n.last, "open": n.open, "prev_close": n.prev_close, "year_high": n.year_high, "year_low": n.year_low,
            "adv": s.mkt_adv if s.mkt_adv is not None else n.advances, "dec": s.mkt_dec if s.mkt_dec is not None else n.declines}
    src = {k: "NSE (all indices)" for k in ("change", "gap", "w52", "breadth")}
    extras = {"breadth_scope": "all NSE stocks" if s.mkt_adv is not None else "Nifty 50 stocks", "nifty_adv": n.advances, "nifty_dec": n.declines}
    if before is not None and len(before) > 2:
        prev = before.iloc[-1]
        snap["prev_high"], snap["prev_low"] = float(prev["High"]), float(prev["Low"])
        # While the market is open the averages and swings use completed sessions only; after the close today's session is complete and counts.
        snap["daily_before"] = before if market_is_open else d[d.index.date <= today]
        for k in ("prev_hl", "trend_daily", "ema20", "sma50", "sma200"):
            src[k] = daily.source
        extras["prev_date"] = before.index[-1]
    if analysis is not None and len(analysis.d):
        a = analysis.d
        snap["vwap"] = float(a["vwap"].iloc[-1])
        has_vol = bool(a.attrs.get("has_volume"))
        snap["vwap_note"] = "volume-weighted" if has_vol else "price-only proxy: the index itself has no volume"
        session = a[a.index.date == a.index[-1].date()]
        snap["intraday"] = session[["High", "Low"]]
        src["vwap"] = src["trend_intraday"] = f"{analysis.md.source} candles ({analysis.interval})"
    snap["src"] = src
    return snap, extras
