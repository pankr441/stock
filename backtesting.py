"""Trade simulation and historical backtesting (also used to resolve paper trades).

Rules that keep the test honest:
  * signals come from COMPLETED candles only; entry is the NEXT candle's open (no look-ahead);
  * if a candle touches both stop and target, the stop is assumed to hit first;
  * brokerage, STT/exchange/GST charges and slippage are charged on every fill;
  * option P&L is an APPROXIMATION from index points (delta + rough theta) - historical option
    prices are not available, so real fills will differ.
"""
import json
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from config import AppConfig
from fo_algo import HARD_MAX_LOTS, AlgoConfig, DayStats, entry_block, entry_lots, exit_reason, new_position, past
from risk_management import TradePlan, estimate_premium, fill_price, leg_charges, lots_for_partial
from signal_engine import generate_signals, plan_at, prepare, strat_cross


def _premium_at(p0: float, sign: int, entry: float, spot: float, hours: float, cfg: AppConfig) -> float:
    r = cfg.risk
    decay = r.theta_decay_pct_per_hour / 100 * p0 * hours
    return max(p0 + sign * r.delta_assumption * (spot - entry) - decay, 0.01)


def simulate_trade(d: pd.DataFrame, start_pos: int, plan: TradePlan, lots: int,
                   entry_premium: float, cfg: AppConfig, interval_min: int, force_eod: bool = True) -> dict:
    """Walk candles from `start_pos` (entry at plan.entry) until stop/targets/square-off.

    Returns a dict; status is "CLOSED", or "OPEN" when data ends first and force_eod is False.
    """
    sign = 1 if plan.direction == "CE" else -1
    sq = cfg.risk.square_off[0] * 60 + cfg.risk.square_off[1]
    qty_total = lots * cfg.risk.lot_size
    p0 = entry_premium
    buy = fill_price(p0, "BUY", cfg.costs)
    entry_time = d.index[start_pos]
    day = entry_time.normalize()
    stop, t1_done = plan.stop, False
    remaining = lots
    legs: list[tuple[float, int, float]] = []   # (spot at exit, lots, hours held)
    reason, exit_pos = "", start_pos

    def book(spot: float, n_lots: int, k: int):
        hours = max((d.index[k] + pd.Timedelta(minutes=interval_min) - entry_time).total_seconds() / 3600, 0)
        legs.append((spot, n_lots, hours))

    k = start_pos
    while k < len(d) and d.index[k].normalize() == day:
        hi, lo, cl = d["High"].iat[k], d["Low"].iat[k], d["Close"].iat[k]
        exit_pos = k
        stopped = (lo <= stop) if sign == 1 else (hi >= stop)
        if stopped:
            book(stop, remaining, k)
            reason = "Breakeven stop after T1" if t1_done else "Stop-loss"
            remaining = 0
            break
        reached_t1 = (hi >= plan.t1) if sign == 1 else (lo <= plan.t1)
        if not t1_done and reached_t1:
            part = lots_for_partial(lots)
            if part:
                book(plan.t1, part, k)
                remaining -= part
            t1_done, stop = True, plan.entry
            if (lo <= plan.entry) if sign == 1 else (hi >= plan.entry):   # same candle fell back: conservative
                book(plan.entry, remaining, k)
                reason, remaining = "T1 then breakeven", 0
                break
        reached_t2 = (hi >= plan.t2) if sign == 1 else (lo <= plan.t2)
        if t1_done and reached_t2:
            book(plan.t2, remaining, k)
            reason, remaining = "Target 2", 0
            break
        end_min = d.index[k].hour * 60 + d.index[k].minute + interval_min
        if end_min >= sq:
            book(cl, remaining, k)
            reason = ("T1 then square-off" if t1_done else "Square-off")
            remaining = 0
            break
        k += 1

    if remaining:
        if not force_eod:
            return {"status": "OPEN", "exit_pos": exit_pos, "t1_hit": t1_done, "stop": stop,
                    "mark": float(d["Close"].iat[exit_pos]), "entry_time": entry_time}
        book(d["Close"].iat[exit_pos], remaining, exit_pos)
        reason = "T1 then data end" if t1_done else "Data end"

    gross = charges = pts = 0.0
    charges += leg_charges(buy, qty_total, "BUY", cfg.costs)
    for spot, n_lots, hours in legs:
        sell = fill_price(_premium_at(p0, sign, plan.entry, spot, hours, cfg), "SELL", cfg.costs)
        qty = n_lots * cfg.risk.lot_size
        gross += (sell - buy) * qty
        charges += leg_charges(sell, qty, "SELL", cfg.costs)
        pts += sign * (spot - plan.entry) * n_lots / lots
    return {
        "status": "CLOSED", "exit_pos": exit_pos, "entry_time": entry_time,
        "exit_time": d.index[exit_pos] + pd.Timedelta(minutes=interval_min), "direction": plan.direction,
        "entry": plan.entry, "stop": plan.stop, "t1": plan.t1, "t2": plan.t2, "lots": lots, "qty": qty_total,
        "entry_premium": round(p0, 2), "exit_reason": reason, "points": round(pts, 2),
        "gross_pnl": round(gross, 2), "charges": round(charges, 2), "net_pnl": round(gross - charges, 2),
        "risk_pts": round(plan.risk_pts, 2), "t1_hit": t1_done,
    }


@dataclass
class BacktestResult:
    trades: pd.DataFrame
    equity: pd.DataFrame
    stats: dict
    skipped: dict = field(default_factory=dict)
    signals: int = 0


def timeframe_label(minutes: int) -> str:
    return {1: "1m", 3: "3m", 5: "5m", 15: "15m", 30: "30m", 60: "1h"}.get(minutes, f"{minutes}m")


def resample_ohlc(df: pd.DataFrame, minutes: int) -> pd.DataFrame:
    """Pack finer candles into a coarser bar size. Empty overnight bins are dropped."""
    g = df.resample(f"{minutes}min", label="left", closed="left")
    out = pd.DataFrame({"Open": g["Open"].first(), "High": g["High"].max(), "Low": g["Low"].min(), "Close": g["Close"].last()})
    if "Volume" in df.columns:
        out["Volume"] = g["Volume"].sum()
    return out.dropna(subset=["Open", "High", "Low", "Close"])


def _pattern_on_bar(d: pd.DataFrame, t: int, side: str) -> str:
    col = "pat_bull_name" if side == "CE" else "pat_bear_name"
    if col not in d.columns:
        return "No pattern"
    name = d[col].iat[t]
    return name if isinstance(name, str) and name else "No pattern"


def _market_type(d: pd.DataFrame, t: int) -> str:
    """Trending, Sideways, Volatile, or Quiet from ATR and the EMA spread on this bar."""
    if "atr" not in d.columns:
        return "Sideways"
    cur = float(d["atr"].iat[t])
    med = float(d["atr"].iloc[max(0, t - 39):t + 1].median())
    cols = [c for c in ("ema_9", "ema_20") if c in d.columns]
    spread = abs(float(d[cols[0]].iat[t]) - float(d[cols[1]].iat[t])) if len(cols) == 2 else 0.0
    if not (cur > 0 and med > 0):
        return "Sideways"
    if cur > 1.3 * med:
        return "Volatile"
    if cur < 0.7 * med:
        return "Quiet"
    if spread > 0.6 * cur:
        return "Trending"
    return "Sideways"


def split_report(trades: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Trades grouped by pattern, timeframe, and market type."""
    def one(col: str, label: str) -> pd.DataFrame:
        cols = [label, "Trades", "Win rate %", "Net P&L"]
        if trades.empty or col not in trades.columns:
            return pd.DataFrame(columns=cols)
        rows = []
        for key, g in trades.groupby(col, dropna=False):
            net = g["net_pnl"]
            n = len(g)
            rows.append({label: key or "No pattern", "Trades": n,
                         "Win rate %": round(float((net > 0).sum()) / n * 100, 1),
                         "Net P&L": round(float(net.sum()), 2)})
        out = pd.DataFrame(rows, columns=cols)
        return out.sort_values("Trades", ascending=False).reset_index(drop=True) if len(out) else out

    return {"pattern": one("pattern", "Pattern"), "timeframe": one("timeframe", "Timeframe"),
            "market_type": one("market_type", "Market type")}


def trade_stats(trades: pd.DataFrame, capital: float) -> dict:
    if trades.empty:
        return {"Total trades": 0}
    net = trades["net_pnl"]
    wins, losses = net[net > 0], net[net < 0]
    equity = capital + net.cumsum()
    peak = np.maximum.accumulate(np.concatenate([[capital], equity.to_numpy()]))[1:]
    dd = peak - equity.to_numpy()
    gl = -losses.sum()
    return {
        "Total trades": int(len(trades)), "Winning trades": int(len(wins)), "Losing trades": int(len(losses)),
        "Win rate %": round(len(wins) / len(trades) * 100, 1),
        "Total net P&L": round(float(net.sum()), 2), "Gross P&L": round(float(trades["gross_pnl"].sum()), 2),
        "Total charges": round(float(trades["charges"].sum()), 2),
        "Max drawdown": round(float(dd.max()), 2), "Max drawdown %": round(float((dd / peak).max() * 100), 2),
        "Average profit": round(float(wins.mean()), 2) if len(wins) else 0.0,
        "Average loss": round(float(losses.mean()), 2) if len(losses) else 0.0,
        "Profit factor": round(float(wins.sum() / gl), 2) if gl > 0 else float("inf") if len(wins) else 0.0,
        "Expectancy / trade": round(float(net.mean()), 2),
        "Index points (net of partials)": round(float(trades["points"].sum()), 1),
    }


def _saved_algo() -> AlgoConfig:
    """The lots, cap and stop switches saved from Algo settings. Same defaults as that page when nothing is saved."""
    raw = {}
    try:
        raw = json.loads((Path(__file__).parent / "data" / "fo_settings.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass

    def num(key: str, default: float) -> float:
        value = raw.get(key)
        return default if value in (None, "") else value

    return AlgoConfig(
        lots=int(num("fo_in_lots", 2)), max_lots=int(num("fo_in_max_lots", HARD_MAX_LOTS)),
        max_open_positions=int(num("fo_in_max_open_positions", 10)), sizing=str(raw.get("fo_sizing") or "fixed"),
        sl_pct=float(num("fo_in_sl_pct", 0) or 0), target_pct=float(num("fo_in_target_pct", 0) or 0),
        trail_activate_pct=float(num("fo_in_trail_activate_pct", 0) or 0), trail_pct=float(num("fo_in_trail_pct", 0) or 0),
        cooldown_min_after_loss=int(num("fo_in_cooldown_min_after_loss", 0) or 0),
        auto_exit=bool(raw.get("fo_on_auto_exit", False)), use_trailing=bool(raw.get("fo_on_use_trailing", False)),
        exit_on_opposite=bool(raw.get("fo_on_exit_on_opposite", False)),
        exit_on_index_stop=bool(raw.get("fo_on_exit_on_index_stop", False)),
        max_signal_age_bars=int(raw.get("fo_max_signal_age_bars", 1) or 1),
        max_chase_atr=float(raw.get("fo_max_chase_atr", 0.5) or 0),
    )


def _hits(d: pd.DataFrame, t: int) -> list[tuple[str, str, str, float]]:
    """Entry candidates on bar t, in the algo's order: BUY/SELL tag first, then BUY CE / BUY PE."""
    hits = []
    if "strat_score" in d.columns and t >= 1:
        side = strat_cross(float(d["strat_score"].iat[t - 1]), float(d["strat_score"].iat[t]))
        if side:
            hits.append((side, "BUY" if side == "CE" else "SELL", f"strat:{d.index[t]}", abs(float(d["strat_score"].iat[t]))))
    side = d["signal"].iat[t] if "signal" in d.columns else ""
    if side in ("CE", "PE"):
        score = float(d["sig_score"].iat[t]) if "sig_score" in d.columns else 0.0
        hits.append((side, "BUY CE" if side == "CE" else "BUY PE", str(d.index[t]), score))
    return hits


def _entry_plan(d: pd.DataFrame, t: int, side: str, entry: float, cfg: AppConfig) -> TradePlan:
    plan = None
    if {"Low", "High", "atr", "res_level", "sup_level"} <= set(d.columns):
        plan, _why = plan_at(d, t, side, entry, cfg)
    if plan is not None:
        return plan
    atr = float(d["atr"].iat[t]) if "atr" in d.columns else 1.0
    atr = atr if atr and atr == atr else 1.0
    sign = 1 if side == "CE" else -1
    return TradePlan(side, entry, entry - sign * atr, entry + sign * atr, entry + sign * 2 * atr, atr)


def run_backtest(d: pd.DataFrame, cfg: AppConfig, interval_min: int, start: date, end: date,
                 algo: AlgoConfig | None = None) -> BacktestResult:
    """Replay the F&O algo on completed candles. Entry fills at the next candle's open.

    BUY buys a call and SELL buys a put. The opposite tag closes that side first, then buys the other.
    The same tag buys again, up to the open-trade cap. Anything still open is closed at the algo's 15:15 square-off.
    """
    algo = algo or _saved_algo()
    rc = cfg.risk
    dates = d.index.normalize()
    in_range = (dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end))
    trades: list[dict] = []
    skipped: dict[str, int] = {}
    opens: list[dict] = []
    day = DayStats()
    realized = 0.0
    n_sig = 0

    def skip(why: str):
        skipped[why] = skipped.get(why, 0) + 1

    def premium(p: dict, k: int, spot: float) -> float:
        hours = max((d.index[k] + pd.Timedelta(minutes=interval_min) - p["entry_time"]).total_seconds() / 3600, 0)
        sign = 1 if p["side"] == "CE" else -1
        return _premium_at(p["premium"], sign, p["spot"], spot, hours, cfg)

    def close_pos(p: dict, k: int, spot: float, reason: str) -> None:
        nonlocal realized
        exit_prem = premium(p, k, spot)
        qty = p["qty"]
        buy = fill_price(p["premium"], "BUY", cfg.costs)
        sell = fill_price(exit_prem, "SELL", cfg.costs)
        gross = (sell - buy) * qty
        charges = leg_charges(buy, qty, "BUY", cfg.costs) + leg_charges(sell, qty, "SELL", cfg.costs)
        net = gross - charges
        realized += net
        sign = 1 if p["side"] == "CE" else -1
        if net < 0:
            day.last_loss_at = (d.index[k] + pd.Timedelta(minutes=interval_min)).isoformat()
        opens.remove(p)
        trades.append({
            "entry_time": p["entry_time"], "exit_time": d.index[k] + pd.Timedelta(minutes=interval_min),
            "direction": p["side"], "rule": p["rule"], "entry": p["spot"], "stop": p["stop"], "t1": p["t1"], "t2": p["t2"],
            "lots": p["lots"], "qty": qty, "entry_premium": round(p["premium"], 2), "exit_reason": reason,
            "points": round(sign * (spot - p["spot"]), 2), "gross_pnl": round(gross, 2), "charges": round(charges, 2),
            "net_pnl": round(net, 2), "risk_pts": p["risk_pts"], "t1_hit": False, "signal_time": p["signal_time"],
            "score": p["score"], "pattern": p["pattern"], "timeframe": p["timeframe"], "market_type": p["market_type"],
        })

    def try_entry(sig_t: int, fill_t: int) -> None:
        nonlocal n_sig, day
        if not in_range[sig_t]:
            return
        hits = _hits(d, sig_t)
        if not hits:
            return
        if dates[fill_t] != dates[sig_t]:
            n_sig += 1
            skip("Signal on last candle of the day (no entry)")
            return
        close_ts = d.index[sig_t] + pd.Timedelta(minutes=interval_min)
        if day.date != close_ts.date().isoformat():
            day = DayStats(date=close_ts.date().isoformat())
        spot = float(d["Open"].iat[fill_t])
        atr = float(d["atr"].iat[sig_t]) if "atr" in d.columns else 0.0
        for side, rule, sig_id, score in hits:
            n_sig += 1
            flipped = False
            for p in list(opens):
                if p["side"] != side:
                    held = "call" if p["side"] == "CE" else "put"
                    nxt = "put" if side == "PE" else "call"
                    close_pos(p, fill_t, spot, f"Signal flipped — sold the {held} to buy the {nxt}")
                    flipped = True
            block = entry_block(algo, day, len(opens), close_ts.to_pydatetime(), "", side, 0, sig_id,
                                spot, float(d["Close"].iat[sig_t]), atr, flip=flipped)
            if block:
                skip(block)
                continue
            plan = _entry_plan(d, sig_t, side, spot, cfg)
            p0 = estimate_premium(spot, rc)
            locked = sum(p["premium"] * p["qty"] for p in opens)
            lots, why = entry_lots(algo, p0, rc.lot_size, rc.capital + realized - locked, rc, plan.risk_pts)
            if lots < 1:
                skip(why or "Sizing gave zero lots")
                continue
            day.traded_signals[""] = sig_id
            opens.append({
                "side": side, "rule": rule, "lots": lots, "qty": lots * rc.lot_size, "premium": p0, "spot": spot,
                "entry_time": d.index[fill_t], "signal_time": d.index[sig_t], "score": round(score, 1),
                "stop": plan.stop, "t1": plan.t1, "t2": plan.t2, "risk_pts": round(plan.risk_pts, 2),
                "pattern": _pattern_on_bar(d, sig_t, side), "timeframe": timeframe_label(interval_min),
                "market_type": _market_type(d, sig_t),
            })
            break

    for t in range(len(d)):
        if t > 0:
            try_entry(t - 1, t)
        if not opens:
            continue
        end = d.index[t] + pd.Timedelta(minutes=interval_min)
        if past(end.to_pydatetime(), algo.square_off):
            for p in list(opens):
                close_pos(p, t, float(d["Close"].iat[t]), "Square-off")
            continue
        if not algo.auto_exit:
            continue
        for p in list(opens):
            ltp = premium(p, t, float(d["Close"].iat[t]))
            held = new_position("bt", "BT", "", p["side"], p["qty"], rc.lot_size, p["premium"], algo, index_stop=p["stop"])
            why = exit_reason(held, ltp, float(d["Close"].iat[t]), "", end.to_pydatetime(), algo)
            if why and why != "Square-off time":
                close_pos(p, t, float(d["Close"].iat[t]), why)
    for p in list(opens):
        close_pos(p, len(d) - 1, float(d["Close"].iat[-1]), "Data end")

    df = pd.DataFrame(trades)
    if df.empty:
        return BacktestResult(df, pd.DataFrame(), {"Total trades": 0}, skipped, n_sig)
    eq = pd.DataFrame({"time": df["exit_time"], "equity": rc.capital + df["net_pnl"].cumsum()})
    return BacktestResult(df, eq, trade_stats(df, rc.capital), skipped, n_sig)


def backtest_frame(raw: pd.DataFrame, cfg: AppConfig, interval_min: int, start: date, end: date,
                   now=None, option_bias: dict | None = None) -> tuple[BacktestResult, pd.DataFrame]:
    """Convenience: prepare -> signals -> backtest. Also returns the analysed frame for charting.
    `option_bias` ({'YYYY-MM-DD HH:MM': (bull, bear)}) adds the option-chain factor on the candles that have it."""
    from analysis import _with_option_bias
    from data_provider import completed_only, now_local
    raw = completed_only(raw, interval_min, now or now_local(cfg.data))
    prepared = prepare(raw, cfg)
    if option_bias:
        prepared = _with_option_bias(prepared, option_bias)
    d = generate_signals(prepared, cfg, interval_min)
    if "strat_score" not in d.columns:
        from signal_engine import _strategy_columns
        d = d.join(_strategy_columns(raw, cfg, d.index))
    return run_backtest(d, cfg, interval_min, start, end), d


# ----------------------------------------------------------------------------- paper trading
def new_paper_trade(direction: str, plan: TradePlan, lots: int, entry_premium: float, interval: str,
                    signal_time, created_at) -> dict:
    """Journal record for a simulated trade. Nothing is ever sent to a broker."""
    import uuid

    return {"id": uuid.uuid4().hex[:12], "created_at": created_at, "signal_time": signal_time, "interval": interval,
            "direction": direction, "entry": plan.entry, "stop": plan.stop, "t1": plan.t1, "t2": plan.t2,
            "atr": plan.atr, "lots": lots, "entry_premium": round(entry_premium, 2), "status": "OPEN"}


def update_paper_trades(d: pd.DataFrame, open_trades: list[dict], cfg: AppConfig, interval_min: int,
                        today: date) -> list[dict]:
    """Resolve open paper trades against completed candles after their creation time.

    Returns the records that changed (closed or with an updated mark / trailing stop).
    """
    changed = []
    for tr in open_trades:
        created = pd.Timestamp(tr["created_at"])
        pos = int(d.index.searchsorted(created))
        if pos >= len(d):
            continue   # no candle has completed since the trade was opened
        plan = TradePlan(tr["direction"], tr["entry"], tr["stop"], tr["t1"], tr["t2"], tr.get("atr", 1.0))
        stale = d.index[pos].date() < today
        res = simulate_trade(d, pos, plan, int(tr["lots"]), float(tr["entry_premium"]), cfg, interval_min, force_eod=stale)
        if res["status"] == "CLOSED":
            tr.update({k: res[k] for k in ("exit_time", "exit_reason", "points", "gross_pnl", "charges", "net_pnl", "t1_hit")})
            tr["status"] = "CLOSED"
        else:
            tr.update({"mark": res["mark"], "t1_hit": res["t1_hit"]})
        changed.append(tr)
    return changed
