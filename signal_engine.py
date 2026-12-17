"""CE/PE signal engine: weighted multi-factor scoring with confirmation gating.

Scores (0-100) measure SETUP STRENGTH under configurable rules - they are not win probabilities.
Everything here is causal: the value on bar t only uses bars <= t, so a signal evaluated on a
completed candle is identical live and in a backtest.
"""
import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from candlestick_patterns import active_patterns, confirmed_flags, detect_patterns, pattern_strength
from chart_patterns import CHART_PATTERNS, detect_chart_patterns
from config import AppConfig
from context_filters import context_veto
from risk_management import TradePlan, build_trade_plan
from support_resistance import analyze_sr
from technical_indicators import compute_indicators

FACTORS = ["vwap", "ema", "rsi", "macd", "pattern", "breakout", "volume"]
FACTOR_LABEL = {"vwap": "Price vs VWAP", "ema": "EMA trend", "rsi": "RSI", "macd": "MACD momentum",
                "pattern": "Candlestick pattern", "breakout": "S/R breakout", "volume": "Volume confirmation"}


OPTIONS_LABEL = "Option chain (OI, change in OI, PCR)"
STRATEGY_LABEL = "Strategy consensus (18 intraday strategies)"
STRAT_TAG_SCORE = 15.0          # one strategy (base confidence ~17) is enough. Waiting for 50 printed the tag after the move had turned.
log = logging.getLogger(__name__)


def strat_cross(prev: float, cur: float, level: float = STRAT_TAG_SCORE) -> str:
    """'CE' when the strategy consensus first reaches +level, 'PE' when it first reaches -level, else ''."""
    if cur >= level and prev < level:
        return "CE"
    if cur <= -level and prev > -level:
        return "PE"
    return ""


def _strategy_columns(raw: pd.DataFrame, cfg: AppConfig, index: pd.DatetimeIndex) -> pd.DataFrame:
    """Consensus of the 18 intraday strategies per bar: counts, a -100..+100 score and the bull/bear fractions used as a scoring factor."""
    from strategies import StrategyConfig, StrategyEngine
    cols = ["strat_buy_n", "strat_sell_n", "strat_score"]
    try:
        o = raw.rename(columns=str.lower)
        o = o[[c for c in ("open", "high", "low", "close", "volume") if c in o.columns]]
        eng = StrategyEngine(StrategyConfig(tz=cfg.data.tz, session_open=cfg.data.session_open))
        cons = eng.consensus_frame(o)
        cons.index = cons.index.tz_localize(None)
        out = cons.rename(columns={"buy_count": "strat_buy_n", "sell_count": "strat_sell_n", "consensus_score": "strat_score"})[cols]
        out = out.reindex(index)
        if eng.errors:
            log.warning("strategy errors: %s", eng.errors)
    except Exception:
        log.exception("strategy consensus unavailable")
        out = pd.DataFrame(0.0, index=index, columns=cols)
    out = out.fillna(0.0)
    out["strat_bull"] = (out["strat_score"].clip(lower=0) / 100).clip(0, 1)
    out["strat_bear"] = ((-out["strat_score"]).clip(lower=0) / 100).clip(0, 1)
    return out


def prepare(raw: pd.DataFrame, cfg: AppConfig) -> pd.DataFrame:
    """OHLCV -> frame with indicators, pattern flags (p_<name>), S/R state and the strategy-consensus columns."""
    d = compute_indicators(raw, cfg.indicators)
    has_vol = d.attrs.get("has_volume", False)
    pats = detect_patterns(d, d["atr"], cfg.patterns)
    charts = detect_chart_patterns(d)
    scored = confirmed_flags(d, pats).join(charts)
    d = d.join(pattern_strength(scored, active_patterns(cfg.patterns) + list(CHART_PATTERNS)))
    d = d.join(pats.add_prefix("p_")).join(charts.add_prefix("p_"))
    d = d.join(analyze_sr(d, d["atr"], cfg.sr))
    if cfg.signal.strategy_weight > 0:
        d = d.join(_strategy_columns(raw, cfg, d.index))
    d.attrs["has_volume"] = has_vol
    return d


def _factor_fractions(d: pd.DataFrame, cfg: AppConfig) -> dict[str, dict[str, pd.Series]]:
    s, ind = cfg.signal, cfg.indicators
    c, o = d["Close"], d["Open"]
    p = ind.ema_periods
    fast, slow = d[f"ema_{p[0]}"], d[f"ema_{p[1]}"]
    long_ = d[f"ema_{p[2]}"] if len(p) > 2 else None

    def ema_frac(sign):
        a = ((fast - slow) * sign > 0).astype(float)
        if long_ is None:
            return a
        return 0.6 * a + 0.4 * ((slow - long_) * sign > 0).astype(float)

    hist = d["macd_hist"]

    def macd_frac(sign):
        moving = ((hist - hist.shift(1)) * sign > 0)
        return np.where(hist * sign > 0, np.where(moving, 1.0, 0.5), 0.0)

    def pattern_frac(side):
        st = d[f"pat_{side}_strength"]
        return pd.concat([st.shift(k) * (1 - 0.25 * k) for k in range(s.pattern_lookback)], axis=1).max(axis=1).fillna(0)

    def breakout_frac(col):
        age = d[col]
        return pd.Series(np.where(age.isna(), 0.0, np.where(age < 1, 0.6, 1.0)), index=d.index)

    out = {
        "bull": {
            "vwap": (c > d["vwap"]).astype(float),
            "ema": ema_frac(1),
            "rsi": ((d["rsi"] >= s.rsi_bull) & (d["rsi"] < s.rsi_overbought)).astype(float),
            "macd": pd.Series(macd_frac(1), index=d.index),
            "pattern": pattern_frac("bull"),
            "breakout": breakout_frac("brk_up_age"),
        },
        "bear": {
            "vwap": (c < d["vwap"]).astype(float),
            "ema": ema_frac(-1),
            "rsi": ((d["rsi"] <= s.rsi_bear) & (d["rsi"] > s.rsi_oversold)).astype(float),
            "macd": pd.Series(macd_frac(-1), index=d.index),
            "pattern": pattern_frac("bear"),
            "breakout": breakout_frac("brk_dn_age"),
        },
    }
    if d.attrs.get("has_volume"):
        rv = d["rel_vol"]
        out["bull"]["volume"] = pd.Series(np.where((rv >= s.volume_mult) & (c > o), 1.0, np.where((rv >= 1) & (c > o), 0.5, 0.0)), index=d.index)
        out["bear"]["volume"] = pd.Series(np.where((rv >= s.volume_mult) & (c < o), 1.0, np.where((rv >= 1) & (c < o), 0.5, 0.0)), index=d.index)
    return out


def _time_ok(index: pd.DatetimeIndex, interval_min: int, cfg: AppConfig) -> pd.Series:
    close_min = index.hour * 60 + index.minute + interval_min
    open_min = cfg.data.session_open[0] * 60 + cfg.data.session_open[1]
    end_min = cfg.data.session_close[0] * 60 + cfg.data.session_close[1]
    ok = (close_min >= open_min + cfg.signal.avoid_open_minutes) & (close_min <= end_min - cfg.signal.avoid_close_minutes)
    return pd.Series(ok, index=index)


def _reversal(d: pd.DataFrame, cfg: AppConfig, sign: int) -> pd.Series:
    """Counter-trend turn the trend-following factors only confirm late.

    1) Washout bounce: a sharp move away from the recent extreme (>= reversal_drop_atr ATR) is rejected, and the
       latest candle closes back by >= reversal_bounce_atr ATR in the new direction with RSI turning.
    2) EMA reclaim: price closes back through the slow EMA after being on the other side, with RSI and MACD agreeing.
    """
    s = cfg.signal
    p = cfg.indicators.ema_periods
    slow = d[f"ema_{p[1]}"]
    c, o, atr, rsi = d["Close"], d["Open"], d["atr"], d["rsi"]
    if sign > 0:
        extreme = d["Low"].rolling(3).min()
        run = d["High"].rolling(8).max() - extreme
        bounce = c - extreme
        turn = (c > o) & (c > c.shift(1)) & (rsi > rsi.shift(1)) & (rsi.rolling(3).min() < 45)
        reclaim = (c > slow) & (c.shift(1) <= slow.shift(1)) & (c > o) & (rsi >= 50) & (d["macd_hist"] > d["macd_hist"].shift(1))
    else:
        extreme = d["High"].rolling(3).max()
        run = extreme - d["Low"].rolling(8).min()
        bounce = extreme - c
        turn = (c < o) & (c < c.shift(1)) & (rsi < rsi.shift(1)) & (rsi.rolling(3).max() > 55)
        reclaim = (c < slow) & (c.shift(1) >= slow.shift(1)) & (c < o) & (rsi <= 50) & (d["macd_hist"] < d["macd_hist"].shift(1))
    washout = (run >= s.reversal_drop_atr * atr) & (bounce >= s.reversal_bounce_atr * atr) & turn
    if not s.reversal_strict:
        return (washout | reclaim).fillna(False)
    h, l, po, pc = d["High"], d["Low"], o.shift(1), c.shift(1)
    rng = (h - l).replace(0, np.nan)
    if sign > 0:
        wick = (np.minimum(o, c) - l) / rng >= 0.5
        engulf = (pc < po) & (c > po) & (o <= pc)
    else:
        wick = (h - np.maximum(o, c)) / rng >= 0.5
        engulf = (pc > po) & (c < po) & (o >= pc)
    strict = washout & (wick | wick.shift(1, fill_value=False) | engulf)
    if d.attrs.get("has_volume"):
        strict &= d["rel_vol"].rolling(3).max() >= s.reversal_volume_mult
    return strict.fillna(False)


def _veto(d: pd.DataFrame, cfg: AppConfig, other: str) -> pd.Series:
    """Reason text (empty = none) when an opposing candlestick pattern sits at the entry bar."""
    s = cfg.signal
    if not s.block_opposite_pattern:
        return pd.Series("", index=d.index, dtype=object)
    opp = d[f"pat_{other}_strength"].fillna(0).rolling(max(1, s.opposite_pattern_bars), min_periods=1).max() > 0
    msg = f"Recent {'bearish' if other == 'bear' else 'bullish'} candlestick pattern contradicts the signal"
    return pd.Series(np.where(opp, msg, ""), index=d.index, dtype=object)


def score_bars(d: pd.DataFrame, cfg: AppConfig, interval_min: int) -> pd.DataFrame:
    """Add score/confirmation/signal columns for every bar."""
    s = cfg.signal
    fr = _factor_fractions(d, cfg)
    avail = [f for f in FACTORS if f in fr["bull"] and s.weights.get(f, 0) > 0]
    total_w = sum(s.weights[f] for f in avail) or 1
    # The option-chain factor exists only on bars where live chain data was recorded; other bars are scored on the technical factors alone.
    has_opt = s.options_weight > 0 and "opt_bull" in d.columns and d["opt_bull"].notna().any()
    if has_opt:
        total_w = total_w + s.options_weight * d["opt_bull"].notna().astype(float)
    has_strat = s.strategy_weight > 0 and "strat_bull" in d.columns
    if has_strat:
        total_w = total_w + s.strategy_weight
    out = d.copy()
    for side in ("bull", "bear"):
        pts = sum(fr[side][f] * s.weights[f] for f in avail)
        conf = sum((fr[side][f] >= 0.5).astype(int) for f in avail)
        if has_opt:
            opt = d[f"opt_{side}"]
            pts = pts + opt.fillna(0.0) * s.options_weight
            conf = conf + (opt >= 0.5).astype(int)
            out[f"{side}_f_options"] = opt
        if has_strat:
            strat = d[f"strat_{side}"].fillna(0.0)
            pts = pts + strat * s.strategy_weight
            conf = conf + (strat >= 0.5).astype(int)
            out[f"{side}_f_strategies"] = strat
        penal = np.where(d["bb_pct"] >= 1, s.chase_penalty, 1.0) if side == "bull" else np.where(d["bb_pct"] <= 0, s.chase_penalty, 1.0)
        out[f"{side}_score"] = (pts / total_w * 100 * penal).clip(0, 100)
        out[f"{side}_conf"] = conf
        out[f"{side}_trigger"] = (fr[side]["pattern"] > 0) | (fr[side]["breakout"] > 0)
        for f in avail:
            out[f"{side}_f_{f}"] = fr[side][f]

    valid = d[["rsi", "atr", "macd_signal", "vwap", f"ema_{cfg.indicators.ema_periods[-1]}", "bb_pct"]].notna().all(axis=1)
    time_ok = _time_ok(d.index, interval_min, cfg)
    out["time_ok"] = time_ok
    emas = d[[f"ema_{p}" for p in cfg.indicators.ema_periods]]
    out["chop"] = ((emas.max(axis=1) - emas.min(axis=1)) < s.chop_ema_atr * d["atr"]) if s.chop_filter else False
    ctx = context_veto(d, cfg, interval_min, {k: fr[k]["breakout"] for k in ("bull", "bear")})
    raw = np.zeros(len(d), dtype=int)
    for sign, side, other in ((1, "bull", "bear"), (-1, "bear", "bull")):
        pat = _veto(d, cfg, other)
        veto = pat.where(pat != "", ctx[side])
        if s.confirm_candle:
            against = (d["Close"] < d["Open"]) if side == "bull" else (d["Close"] > d["Open"])
            veto = veto.where(veto != "", pd.Series(np.where(against, "Signal candle closed against the trade (bounce/dip candle)", ""), index=d.index, dtype=object))
        if s.strategy_veto_score > 0 and "strat_score" in d.columns:
            opposed = (d["strat_score"] <= -s.strategy_veto_score) if side == "bull" else (d["strat_score"] >= s.strategy_veto_score)
            veto = veto.where(veto != "", pd.Series(np.where(opposed, "The 18 strategies lean the other way", ""), index=d.index, dtype=object))
        out[f"{side}_veto"] = veto
        ok = ((out[f"{side}_score"] >= s.moderate_threshold) & (out[f"{side}_conf"] >= s.min_confirmations)
              & (out[f"{side}_score"] - out[f"{other}_score"] >= s.score_margin) & valid & time_ok)
        if s.require_trigger:
            ok &= out[f"{side}_trigger"]
        ok &= out[f"{side}_veto"] == ""
        ok &= ~out["chop"]
        if s.reversal_enabled:
            rev = _reversal(d, cfg, sign) & valid & time_ok
            out[f"{side}_reversal"] = rev
            out[f"{side}_score"] = np.where(rev, np.maximum(out[f"{side}_score"], s.reversal_score), out[f"{side}_score"])
            out[f"{side}_conf"] = np.where(rev, np.maximum(out[f"{side}_conf"], s.min_confirmations), out[f"{side}_conf"])
            ok = ok | rev
        raw[ok.to_numpy()] = sign
    out["raw_action"] = np.select([raw == 1, raw == -1], ["CE", "PE"], default="")
    return out


def _plan_from_arrays(lo, hi, atr, res, sup, t: int, side: str, entry: float, cfg: AppConfig):
    """Stop from the last 3 candles' structure, opposing S/R for room-to-run check."""
    win = slice(max(0, t - 2), t + 1)
    if side == "CE":
        return build_trade_plan("CE", entry, atr[t], np.nanmin(lo[win]) - 0.1 * atr[t], res[t], cfg.risk)
    return build_trade_plan("PE", entry, atr[t], np.nanmax(hi[win]) + 0.1 * atr[t], sup[t], cfg.risk)


def plan_at(d: pd.DataFrame, t: int, side: str, entry: float, cfg: AppConfig):
    """Trade plan for a signal on bar t, entered at `entry` (live: signal close; backtest: next open)."""
    a = {k: d[c].to_numpy(float) for k, c in (("lo", "Low"), ("hi", "High"), ("atr", "atr"), ("res", "res_level"), ("sup", "sup_level"))}
    return _plan_from_arrays(a["lo"], a["hi"], a["atr"], a["res"], a["sup"], t, side, entry, cfg)


def generate_signals(d: pd.DataFrame, cfg: AppConfig, interval_min: int) -> pd.DataFrame:
    """Scores + de-duplicated entry signals with validated trade plans.

    A signal fires on the first bar a setup becomes valid (edge-triggered), not while it persists,
    and the same direction is suppressed for `cooldown_bars` afterwards. Setups whose plan fails
    risk checks (no room to run, bad reward/risk) are rejected and logged in `sig_reject`.
    """
    out = score_bars(d, cfg, interval_min)
    n = len(out)
    raw = out["raw_action"].to_numpy()
    c, lo, hi, atr = (out[x].to_numpy(float) for x in ("Close", "Low", "High", "atr"))
    res, sup = out["res_level"].to_numpy(float), out["sup_level"].to_numpy(float)
    bull_s, bear_s = out["bull_score"].to_numpy(float), out["bear_score"].to_numpy(float)

    sig = np.full(n, "", dtype=object)
    reject = np.full(n, "", dtype=object)
    cols = {k: np.full(n, np.nan) for k in ("sig_entry", "sig_stop", "sig_t1", "sig_t2", "sig_score")}
    last = {"CE": -10**9, "PE": -10**9}
    retry = False                                  # previous bar's setup was refused by the risk plan, so a still-valid setup may try again
    for t in range(n):
        side = raw[t]
        was_retry, retry = retry, False
        if not side or (t > 0 and raw[t - 1] == side and not was_retry):
            continue
        if t - last[side] <= cfg.signal.cooldown_bars:
            reject[t] = f"Cooldown: same-direction signal {t - last[side]} bars ago"
            continue
        plan, why = _plan_from_arrays(lo, hi, atr, res, sup, t, side, c[t], cfg)
        if plan is None:
            reject[t] = why
            retry = True
            continue
        sig[t] = side
        last[side] = t
        cols["sig_entry"][t], cols["sig_stop"][t], cols["sig_t1"][t], cols["sig_t2"][t] = plan.entry, plan.stop, plan.t1, plan.t2
        cols["sig_score"][t] = bull_s[t] if side == "CE" else bear_s[t]
    out["signal"] = sig
    out["sig_reject"] = reject
    for k, v in cols.items():
        out[k] = v
    return out


def strategy_signals(d: pd.DataFrame, cfg: AppConfig, active_bars: int | None = None) -> tuple[pd.DataFrame, dict]:
    """Strategies (strategies/ package) that fired on the last completed bars, as option actions: a BUY is a call, a SELL is a put."""
    from strategies import StrategyConfig, StrategyEngine
    cols = ["Time", "Strategy", "Category", "Action", "Entry", "Stop", "Target", "Confidence"]
    try:
        o = d[[c for c in ("Open", "High", "Low", "Close", "Volume") if c in d.columns]].rename(columns=str.lower)
        eng = StrategyEngine(StrategyConfig(tz=cfg.data.tz, session_open=cfg.data.session_open))
        sig = eng.run(o, cfg.data.name, active_bars or cfg.signal.signal_valid_bars)
    except Exception:
        log.exception("strategy signals unavailable")
        return pd.DataFrame(columns=cols), {"buy": 0, "sell": 0, "score": 0.0, "bias": "NONE"}
    action = {"BUY": f"BUY {cfg.data.call_label}", "SELL": f"BUY {cfg.data.put_label}"}
    rows = [{"Time": r.timestamp.strftime("%H:%M"), "Strategy": r.strategy_name, "Category": r.category, "Action": action[r.signal], "Entry": round(r.entry_price, 2),
             "Stop": round(r.stop_loss, 2), "Target": round(r.take_profit, 2), "Confidence": round(r.confidence, 2)} for r in sig.itertuples()]
    return pd.DataFrame(rows, columns=cols), sig.attrs["consensus"]


def strength_label(score: float, cfg: AppConfig) -> str:
    s = cfg.signal
    return "Strong setup" if score >= s.strong_threshold else "Moderate setup" if score >= s.moderate_threshold else "Weak / no setup"


@dataclass
class Decision:
    action: str                       # "CE" | "PE" | "NO TRADE"
    score: float
    label: str
    bull_score: float
    bear_score: float
    plan: TradePlan | None
    signal_time: pd.Timestamp | None  # start of the candle that triggered the signal
    signal_close_time: pd.Timestamp | None
    bars_ago: int | None
    factors: pd.DataFrame             # per-factor points for both sides on the last completed bar
    blockers: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def factor_table(row: pd.Series, cfg: AppConfig) -> pd.DataFrame:
    rows = []
    for f in FACTORS:
        if f"bull_f_{f}" not in row.index:
            rows.append({"Factor": FACTOR_LABEL[f], "Weight": cfg.signal.weights[f], "Bullish pts": np.nan,
                         "Bearish pts": np.nan, "Note": "Unavailable (index has no volume)"})
            continue
        w = cfg.signal.weights[f]
        rows.append({"Factor": FACTOR_LABEL[f], "Weight": w, "Bullish pts": round(row[f"bull_f_{f}"] * w, 1),
                     "Bearish pts": round(row[f"bear_f_{f}"] * w, 1), "Note": ""})
    if "bull_f_options" in row.index:
        w, ok = cfg.signal.options_weight, pd.notna(row["bull_f_options"])
        rows.append({"Factor": OPTIONS_LABEL, "Weight": w, "Bullish pts": round(row["bull_f_options"] * w, 1) if ok else np.nan,
                     "Bearish pts": round(row["bear_f_options"] * w, 1) if ok else np.nan, "Note": "" if ok else "No live option-chain data for this candle"})
    if "bull_f_strategies" in row.index:
        w = cfg.signal.strategy_weight
        n_buy, n_sell = int(row.get("strat_buy_n", 0)), int(row.get("strat_sell_n", 0))
        rows.append({"Factor": STRATEGY_LABEL, "Weight": w, "Bullish pts": round(row["bull_f_strategies"] * w, 1),
                     "Bearish pts": round(row["bear_f_strategies"] * w, 1), "Note": f"{n_buy} strategies say BUY, {n_sell} say SELL"})
    return pd.DataFrame(rows)


def evaluate_latest(d: pd.DataFrame, cfg: AppConfig, interval_min: int) -> Decision:
    """Decision for the most recent COMPLETED candle (d must contain only completed candles)."""
    if len(d) == 0:
        raise ValueError("No completed candles to evaluate")
    t = len(d) - 1
    r = d.iloc[t]
    bull, bear = float(r["bull_score"]), float(r["bear_score"])
    dom = "CE" if bull >= bear else "PE"
    dom_score = max(bull, bear)
    table = factor_table(r, cfg)
    delta = pd.Timedelta(minutes=interval_min)

    recent = d["signal"].iloc[max(0, t - cfg.signal.signal_valid_bars + 1):]
    hit = recent[recent != ""]
    if len(hit):
        ts = hit.index[-1]
        row = d.loc[ts]
        direction = row["signal"]
        sign = 1 if direction == "CE" else -1
        plan = TradePlan(direction, row["sig_entry"], row["sig_stop"], row["sig_t1"], row["sig_t2"], float(row["atr"]))
        last_close = float(r["Close"])
        notes = []
        if sign * (last_close - plan.stop) <= 0:
            return Decision("NO TRADE", dom_score, strength_label(dom_score, cfg), bull, bear, None, ts, ts + delta,
                            len(d) - 1 - d.index.get_loc(ts), table,
                            [f"Signal at {ts:%H:%M} is invalidated: price has hit its stop-loss"])
        if sign * (last_close - plan.t1) >= 0:
            notes.append("Target 1 already reached since the signal - entry would be chasing")
            return Decision("NO TRADE", dom_score, strength_label(dom_score, cfg), bull, bear, None, ts, ts + delta,
                            len(d) - 1 - d.index.get_loc(ts), table, notes)
        score = float(row["sig_score"])
        return Decision(direction, score, strength_label(score, cfg), bull, bear, plan, ts, ts + delta,
                        len(d) - 1 - d.index.get_loc(ts), table, [], notes)

    # ---- explain why there is no trade ----
    s = cfg.signal
    blockers: list[str] = []
    side = "bull" if dom == "CE" else "bear"
    name = "CE (bullish)" if dom == "CE" else "PE (bearish)"
    if dom_score < s.moderate_threshold:
        blockers.append(f"Best setup is {name} at {dom_score:.0f}/100, below the {s.moderate_threshold:.0f} minimum")
    if r[f"{side}_conf"] < s.min_confirmations:
        blockers.append(f"Only {int(r[f'{side}_conf'])} of {len([f for f in FACTORS if f'bull_f_{f}' in r.index])} "
                        f"factors confirm {name}; {s.min_confirmations} required")
    if s.require_trigger and not r[f"{side}_trigger"]:
        blockers.append("No trigger: neither a candlestick pattern nor a confirmed S/R breakout")
    if abs(bull - bear) < s.score_margin:
        blockers.append(f"Bull ({bull:.0f}) and bear ({bear:.0f}) scores are too close (need a {s.score_margin:.0f}-point gap)")
    if not r["time_ok"]:
        blockers.append("Outside the trading window (opening/closing noise filter)")
    if r[f"{side}_veto"]:
        blockers.append(r[f"{side}_veto"])
    if r["chop"]:
        blockers.append("Choppy market: EMAs are tangled/flat, trend signals are unreliable")
    if r["raw_action"]:
        blockers.append(r["sig_reject"] or "Setup is already in progress - no fresh entry (avoids duplicate signals)")
    elif r["sig_reject"]:
        blockers.append(r["sig_reject"])
    return Decision("NO TRADE", dom_score, strength_label(dom_score, cfg), bull, bear, None, None, None, None, table,
                    blockers or ["No qualifying setup"])


def market_state(d: pd.DataFrame, cfg: AppConfig) -> dict:
    """Bullish / Bearish / Sideways for the latest session, plus today's move."""
    r = d.iloc[-1]
    today = d[d.index.normalize() == d.index[-1].normalize()]
    prior = d[d.index.normalize() < d.index[-1].normalize()]
    p = cfg.indicators.ema_periods
    def vote(a, b) -> int:
        return int(a > b) - int(a < b)

    votes = [
        vote(r["Close"], r["vwap"]),
        vote(r[f"ema_{p[0]}"], r[f"ema_{p[1]}"]),
        vote(r["Close"], today["Open"].iloc[0]),
    ]
    if len(p) > 2:
        votes.append(vote(r[f"ema_{p[1]}"], r[f"ema_{p[2]}"]))
    e_slow = d[f"ema_{p[1]}"]
    if len(d) > 6:
        votes.append(int(np.sign(e_slow.iloc[-1] - e_slow.iloc[-6])))
    score = int(sum(votes))
    gap = (d[f"ema_{p[0]}"] - d[f"ema_{p[1]}"]).iloc[-20:]
    crosses = int((np.sign(gap).diff().abs() > 0).sum())
    width = d["bb_width"].dropna()
    squeezed = len(width) > 50 and width.iloc[-1] <= width.iloc[-100:].quantile(0.2)
    need = (len(votes) + 1) // 2 + (1 if len(votes) >= 4 else 0)
    if abs(score) >= need and crosses < 3:
        label = "Bullish" if score > 0 else "Bearish"
    else:
        label = "Sideways"
    if squeezed and abs(score) < len(votes):
        label = "Sideways"
    prev_close = float(prior["Close"].iloc[-1]) if len(prior) else float(today["Open"].iloc[0])
    return {
        "label": label, "score": score, "votes": len(votes), "ema_crosses_20": crosses, "squeeze": bool(squeezed),
        "day_open": float(today["Open"].iloc[0]), "day_high": float(today["High"].max()), "day_low": float(today["Low"].min()),
        "change_pts": float(r["Close"] - prev_close), "change_pct": float((r["Close"] / prev_close - 1) * 100),
        "from_open_pct": float((r["Close"] / today["Open"].iloc[0] - 1) * 100), "prev_close": prev_close,
    }
