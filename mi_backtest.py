"""Backtest of the combined Market Intelligence strategy (daily, pre-market decision, next-day open to close).

What is tested: the SAME scoring and decision rules the live page uses, applied each morning to the data that was available
BEFORE that day's open, then traded with a stop-loss and two targets through the app's own trade simulator (so brokerage,
slippage, STT / exchange charges and the option-premium approximation are identical to every other backtest here).

Honest limits (shown on the page too):
  * only factors with free historical data can be tested: global markets, currency / crude / yields, India trend, India VIX,
    sector breadth and the daily technical trend. FII/DII flows, option-chain OI, GIFT Nifty and news have no free history,
    so they are left out of the test (weights are re-scaled over what is tested);
  * no parameters are fitted to the results. The decision thresholds are fixed in advance and the test reports what happened;
  * option P&L is approximated from index points (delta + theta), exactly as in the intraday backtest.
"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import yfinance as yf

import mi_scoring as sc
from backtesting import simulate_trade, trade_stats
from config import AppConfig
from mi_config import MIConfig
from mi_scoring import Prov, Reading
from risk_management import TradePlan, estimate_premium
from track_record import COLUMNS, outcome_label

SYMBOLS = {
    "nifty": "^NSEI", "bank": "^NSEBANK", "vix": "^INDIAVIX",
    "spx": "^GSPC", "ndx": "^IXIC", "dji": "^DJI", "ftse": "^FTSE", "dax": "^GDAXI", "cac": "^FCHI",
    "n225": "^N225", "hsi": "^HSI", "kospi": "^KS11", "asx": "^AXJO", "sse": "000001.SS",
    "usdinr": "INR=X", "wti": "CL=F", "brent": "BZ=F", "dxy": "DX-Y.NYB", "us10y": "^TNX",
    "s_it": "^CNXIT", "s_auto": "^CNXAUTO", "s_fmcg": "^CNXFMCG", "s_pharma": "^CNXPHARMA", "s_metal": "^CNXMETAL",
    "s_energy": "^CNXENERGY", "s_realty": "^CNXREALTY",
}
SECTOR_KEYS = ["bank", "s_it", "s_auto", "s_fmcg", "s_pharma", "s_metal", "s_energy", "s_realty"]
TESTED_GROUPS = {"global", "india", "volatility", "breadth", "macro", "technical"}
UNTESTED = ["GIFT Nifty (no free history)", "FII / DII flows (no free history)", "Option-chain OI, PCR, max pain (no free history)",
            "News sentiment (no free history)", "Nifty 50 advance / decline counts (no free history; sector breadth is used instead)",
            "Intraday signal engine (the test is daily)"]
SQUARE_OFF_MIN = 375          # one trading day in minutes: gives the option model ~6.25h of time decay


def _fetch(sym: str, years: int) -> pd.DataFrame | None:
    try:
        h = yf.Ticker(sym).history(period=f"{years + 2}y", interval="1d", auto_adjust=False)
        h = h.dropna(subset=["Close"])
        if h.empty:
            return None
        idx = pd.DatetimeIndex(h.index)
        h.index = (idx.tz_localize(None) if idx.tz is None else idx.tz_convert(None)).normalize()
        return h[~h.index.duplicated(keep="last")]
    except Exception:
        return None


def load_history(years: int = 5) -> dict[str, pd.DataFrame]:
    with ThreadPoolExecutor(max_workers=8) as pool:
        got = list(pool.map(lambda kv: (kv[0], _fetch(kv[1], years)), SYMBOLS.items()))
    return {k: v for k, v in got if v is not None}


def _next_day(values: pd.Series, idx: pd.DatetimeIndex) -> pd.Series:
    """Map each observation to the FIRST Indian trading day strictly after its date (so it is known before that day's open)."""
    obs = pd.DataFrame({"d": values.index, "v": values.to_numpy()}).dropna()
    days = pd.DataFrame({"t": idx})
    m = pd.merge_asof(obs.sort_values("d"), days, left_on="d", right_on="t", direction="forward", allow_exact_matches=False).dropna(subset=["t"])
    return m.groupby("t")["v"].last().reindex(idx)


def _features(hist: dict[str, pd.DataFrame]) -> pd.DataFrame:
    nifty = hist["nifty"]
    idx = nifty.index
    f = pd.DataFrame(index=idx)
    pct = lambda k: hist[k]["Close"].pct_change() * 100
    own = lambda k: pct(k).reindex(idx).shift(1)                       # India's own series: the previous session
    ext = lambda ks: pd.concat([_next_day(pct(k), idx) for k in ks if k in hist], axis=1).mean(axis=1) if any(k in hist for k in ks) else pd.Series(np.nan, idx)
    f["us"], f["europe"], f["asia"] = ext(["spx", "ndx", "dji"]), ext(["ftse", "dax", "cac"]), ext(["n225", "hsi", "kospi", "asx", "sse"])
    f["usdinr"] = _next_day(pct("usdinr"), idx) if "usdinr" in hist else np.nan
    f["dxy"] = _next_day(pct("dxy"), idx) if "dxy" in hist else np.nan
    f["dy_bp"] = _next_day(hist["us10y"]["Close"].diff() * 100, idx) if "us10y" in hist else np.nan
    f["crude"] = ext(["wti", "brent"])
    f["nifty_chg"], f["bank_chg"] = own("nifty"), own("bank") if "bank" in hist else np.nan
    prev_hi, prev_lo, last_c = nifty["High"].shift(2), nifty["Low"].shift(2), nifty["Close"].shift(1)
    f["pos"] = (last_c - prev_lo) / (prev_hi - prev_lo).replace(0, np.nan)
    if "vix" in hist:
        v = hist["vix"]["Close"].reindex(idx).ffill()
        f["vix_chg"] = (v.pct_change() * 100).shift(1)
        f["vix_p"] = v.rolling(252, min_periods=120).apply(lambda x: (x[:-1] < x[-1]).mean(), raw=True).shift(1)
        f["vix"] = v.shift(1)
    secs = pd.concat([own(k) for k in SECTOR_KEYS if k in hist], axis=1)
    f["sec_up"], f["sec_down"], f["sec_n"] = (secs > 0).sum(axis=1), (secs < 0).sum(axis=1), secs.notna().sum(axis=1)
    c = nifty["Close"]
    sma20, sma50 = c.rolling(20).mean(), c.rolling(50).mean()
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    hist_ = macd - macd.ewm(span=9, adjust=False).mean()
    d = c.diff()
    rs = d.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean() / (-d.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean().replace(0, np.nan)
    rsi = 100 - 100 / (1 + rs)
    votes = (np.sign(c - sma20) + np.sign(sma20 - sma50) + np.sign(hist_) + np.sign(rsi - 50)) / 4
    f["tech"] = (votes + np.where(rsi > 75, -0.25, np.where(rsi < 25, 0.25, 0.0))).clip(-1, 1).shift(1)
    tr = pd.concat([nifty["High"] - nifty["Low"], (nifty["High"] - c.shift()).abs(), (nifty["Low"] - c.shift()).abs()], axis=1).max(axis=1)
    f["atr"] = tr.rolling(14).mean().shift(1)
    return f


def _readings(r: pd.Series) -> list[Reading]:
    p = Prov("history", None, "ok")
    R: list[Reading] = []
    ok = lambda x: x is not None and x == x
    for sub, key, name in (("us", "us", "US markets"), ("europe", "europe", "European markets"), ("asia", "asia", "Asian markets")):
        if ok(r[key]):
            R.append(Reading("global", sub, *sc.s_region(name, r[key]), p))
    if ok(r["nifty_chg"]):
        R.append(Reading("india", "momentum", *sc.s_momentum(r["nifty_chg"], r["bank_chg"] if ok(r["bank_chg"]) else None), p))
    if ok(r["pos"]):
        R.append(Reading("india", "structure", *sc.s_structure(float(r["pos"])), p))
    if "vix_chg" in r and ok(r["vix_chg"]):
        R.append(Reading("volatility", "change", *sc.s_vix_change(r["vix_chg"]), p))
    if "vix_p" in r and ok(r["vix_p"]):
        R.append(Reading("volatility", "level", *sc.s_vix_level(float(r["vix_p"]), float(r["vix"])), p))
    if r["sec_n"] >= 4:
        R.append(Reading("breadth", "sectors", *sc.s_sectors(int(r["sec_up"]), int(r["sec_down"])), p))
    if ok(r["usdinr"]):
        R.append(Reading("macro", "usdinr", *sc.s_usdinr(r["usdinr"]), p))
    dy = sc.s_dollar_yields(r["dxy"] if ok(r["dxy"]) else None, r["dy_bp"] if ok(r["dy_bp"]) else None)
    if dy[0] is not None:
        R.append(Reading("macro", "dollar_yields", *dy, p))
    if ok(r["crude"]):
        R.append(Reading("macro", "crude", *sc.s_crude(r["crude"]), p))
    if ok(r["tech"]):
        R.append(Reading("technical", "daily", float(r["tech"]), "daily trend votes", p))
    return R


def score_history(hist: dict[str, pd.DataFrame], cfg: MIConfig) -> pd.DataFrame:
    """Bullish / bearish scores and the decision for every trading day, using only data available before that day's open."""
    f = _features(hist)
    rows = []
    only = TESTED_GROUPS if cfg.bt_normalize else None
    for t, r in f.iterrows():
        R = _readings(r)
        if len({x.group for x in R}) < 4:                    # need most groups to have data
            continue
        a = sc.assess(R, cfg, None, only)
        rows.append({"date": t, "bullish": a.bullish, "bearish": a.bearish, "net": a.net, "confidence": a.confidence, "action": a.action,
                     "groups": len({x.group for x in R}), "atr": r["atr"]})
    return pd.DataFrame(rows).set_index("date")


# ----------------------------------------------------------------------------- trading the decisions
@dataclass
class MIBacktest:
    trades: pd.DataFrame               # track-record schema (feeds ui_track.render_track)
    sims: pd.DataFrame                 # raw simulator output incl. charges and net P&L
    stats: dict
    baseline: tuple[int, int]          # (target-1 hits, trades) for random-direction trades on the same days
    scores: pd.DataFrame
    buy_hold_pct: float
    period: tuple
    direction: pd.DataFrame = field(default_factory=pd.DataFrame)   # next-day open->close direction accuracy of the candidates
    untested: list[str] = field(default_factory=lambda: list(UNTESTED))
    candidate_share: float = 0.0


def direction_table(scores: pd.DataFrame, nifty: pd.DataFrame, cfg: MIConfig, gap_view: bool = True) -> pd.DataFrame:
    """How often the candidate side was right about the day's direction, against how often that side is right on ANY day.

    Two views of the same signals: open -> close (what an entry at the open earns) and previous close -> close (also includes the
    opening gap, where overnight global news is mostly priced in). Most one-day trades end at the close rather than at a target,
    so this is the fairer read of a daily bias than target hits. `gap_view=False` drops the second view, which is only fair for
    signals read BEFORE the open (a signal that uses the open itself already knows the gap)."""
    from track_record import wilson
    oc_day = ((nifty["Close"] / nifty["Open"] - 1) * 100).reindex(scores.index)
    cc_day = (nifty["Close"].pct_change() * 100).reindex(scores.index)
    rows = []

    def measure(day: pd.Series, sel: pd.DataFrame, side: str | None):
        sign = np.where(sel["action"] == "CE", 1.0, -1.0)
        mv = day.reindex(sel.index).to_numpy() * sign
        mv = mv[~np.isnan(mv)]
        k, n = int((mv > 0).sum()), len(mv)
        if side == "CE":
            base = float((day > 0).mean())
        elif side == "PE":
            base = float((day < 0).mean())
        else:
            base = float(np.mean([(day > 0).mean() if a == "CE" else (day < 0).mean() for a in sel["action"]]))
        return k, n, base, float(mv.mean()) if n else float("nan")

    def row(label: str, mask: pd.Series, side: str | None):
        sel = scores[mask]
        if sel.empty:
            return
        k, n, base, avg = measure(oc_day, sel, side)
        lo, hi = wilson(k, n)
        rec = {"Group": label, "Days": n, "Open to close: right %": k / n * 100, "95% range": f"{lo * 100:.0f}-{hi * 100:.0f}%",
               "Base rate %": base * 100, "Edge (pts)": (k / n - base) * 100, "Avg move % (called direction)": avg}
        if gap_view:
            kc, nc, basec, _ = measure(cc_day, sel, side)
            rec.update({"Prev close to close: right %": kc / nc * 100, "Base rate % ": basec * 100, "Edge (pts) ": (kc / nc - basec) * 100})
        rows.append(rec)

    cand = scores["action"].isin(["CE", "PE"])
    row("All candidates", cand, None)
    row("BUY CE candidates", scores["action"] == "CE", "CE")
    row("BUY PE candidates", scores["action"] == "PE", "PE")
    strong = scores["net"].abs() >= cfg.strong_net
    row("Strong lean (|net| above the strong level)", cand & strong, None)
    row("Moderate lean", cand & ~strong, None)
    return pd.DataFrame(rows)


def make_plan(side: str, entry: float, atr: float, cfg: MIConfig) -> TradePlan | None:
    """Stop-loss and two targets from the daily ATR (a trade plan cannot exist without a stop)."""
    if not (atr and atr == atr and atr > 0):
        return None
    sign = 1 if side == "CE" else -1
    dist = cfg.bt_stop_atr * atr
    return TradePlan(side, round(entry, 2), round(entry - sign * dist, 2), round(entry + sign * cfg.bt_t1_r * dist, 2),
                     round(entry + sign * cfg.bt_t2_r * dist, 2), float(atr))


def run_backtest(hist: dict[str, pd.DataFrame], app: AppConfig, cfg: MIConfig, years: int | None = None) -> MIBacktest:
    nifty = hist["nifty"][["Open", "High", "Low", "Close"]].copy()
    scores = score_history(hist, cfg)
    years = years or cfg.bt_years
    start = nifty.index[-1] - pd.DateOffset(years=years)
    return trade_scores(scores[scores.index >= start], nifty, app, cfg)


def trade_scores(scores: pd.DataFrame, nifty: pd.DataFrame, app: AppConfig, cfg: MIConfig) -> MIBacktest:
    """Trade a table of daily calls (columns: bullish, bearish, net, action, atr; index = trading day) at the next open with a stop and
    two targets, through the app's simulator. Used by both the Market Intelligence and the Benchmark backtests."""
    pos_of = {d: i for i, d in enumerate(nifty.index)}
    rows, sims = [], []
    for t, s in scores.iterrows():
        if s["action"] not in ("CE", "PE"):
            continue
        i = pos_of[t]
        plan = make_plan(s["action"], float(nifty["Open"].iat[i]), s["atr"], cfg)
        if plan is None:
            continue
        res = simulate_trade(nifty, i, plan, 1, estimate_premium(plan.entry, app.risk), app, SQUARE_OFF_MIN, force_eod=True)
        sims.append({**res, "date": t})
        win = s["bullish"] if s["action"] == "CE" else s["bearish"]
        rows.append({"signal_time": t + pd.Timedelta(hours=9), "direction": s["action"], "score": round(float(win), 1),
                     "strength": "Strong" if abs(s["net"]) >= cfg.strong_net else "Moderate", "entry": plan.entry, "stop": plan.stop, "t1": plan.t1,
                     "t2": plan.t2, "outcome": outcome_label(res["exit_reason"], res["t1_hit"]), "correct": bool(res["t1_hit"]), "points": res["points"],
                     "r_multiple": round(res["points"] / plan.risk_pts, 2) if plan.risk_pts else 0.0, "exit_time": t + pd.Timedelta(hours=15, minutes=30)})
    trades = pd.DataFrame(rows, columns=COLUMNS)
    sim_df = pd.DataFrame(sims)

    # random-direction baseline on the same kind of days (same stops / targets / costs)
    rng = np.random.default_rng(11)
    days = scores.index[scores["atr"].notna()]
    pick = rng.choice(len(days), size=min(400, len(days)), replace=False) if len(days) else []
    hits = total = 0
    for k in pick:
        t = days[k]
        side = "CE" if rng.random() < 0.5 else "PE"
        plan = make_plan(side, float(nifty["Open"].iat[pos_of[t]]), scores.loc[t, "atr"], cfg)
        if plan is None:
            continue
        res = simulate_trade(nifty, pos_of[t], plan, 1, estimate_premium(plan.entry, app.risk), app, SQUARE_OFF_MIN, force_eod=True)
        hits += int(res["t1_hit"])
        total += 1

    seg = nifty[nifty.index >= scores.index[0]] if len(scores) else nifty
    bh = (seg["Close"].iloc[-1] / seg["Open"].iloc[0] - 1) * 100 if len(seg) else 0.0
    stats = trade_stats(sim_df, app.risk.capital) if len(sim_df) else {"Total trades": 0}
    return MIBacktest(trades, sim_df, stats, (hits, total), scores, float(bh), (scores.index[0], scores.index[-1]) if len(scores) else (None, None),
                      direction_table(scores, nifty, cfg) if len(scores) else pd.DataFrame(),
                      candidate_share=float((scores["action"] != "NO TRADE").mean()) if len(scores) else 0.0)
