"""Trade simulation and historical backtesting (also used to resolve paper trades).

Rules that keep the test honest:
  * signals come from COMPLETED candles only; entry is the NEXT candle's open (no look-ahead);
  * if a candle touches both stop and target, the stop is assumed to hit first;
  * brokerage, STT/exchange/GST charges and slippage are charged on every fill;
  * option P&L is an APPROXIMATION from index points (delta + rough theta) - historical option
    prices are not available, so real fills will differ.
"""
from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd

from config import AppConfig
from risk_management import (TradePlan, daily_limit_check, estimate_premium, fill_price,
                             leg_charges, lots_for_partial, position_size)
from signal_engine import generate_signals, plan_at, prepare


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


def run_backtest(d: pd.DataFrame, cfg: AppConfig, interval_min: int, start: date, end: date) -> BacktestResult:
    """d: output of generate_signals on COMPLETED candles (warm-up bars before `start` are allowed)."""
    rc = cfg.risk
    sig = d["signal"].to_numpy()
    dates = d.index.normalize()
    in_range = (dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end))
    trades: list[dict] = []
    skipped: dict[str, int] = {}
    day_pnl: dict[pd.Timestamp, float] = {}
    day_n: dict[pd.Timestamp, int] = {}
    n_sig = 0

    def skip(why: str):
        skipped[why] = skipped.get(why, 0) + 1

    t = 0
    while t < len(d) - 1:
        if not sig[t] or not in_range[t]:
            t += 1
            continue
        n_sig += 1
        day = dates[t]
        if dates[t + 1] != day:
            skip("Signal on last candle of the day (no entry)")
            t += 1
            continue
        ok, why = daily_limit_check(rc, day_pnl.get(day, 0.0), day_n.get(day, 0))
        if not ok:
            skip("Daily loss limit" if "loss" in why else "Max trades per day")
            t += 1
            continue
        entry = float(d["Open"].iat[t + 1])
        plan, why = plan_at(d, t, sig[t], entry, cfg)
        if plan is None:
            skip("Plan rejected at actual entry price")
            t += 1
            continue
        p0 = estimate_premium(entry, rc)
        size = position_size(rc, plan.risk_pts, p0)
        if size.lots < 1:
            skip("Position size is zero (risk too large for capital)")
            t += 1
            continue
        tr = simulate_trade(d, t + 1, plan, size.lots, p0, cfg, interval_min, force_eod=True)
        tr["signal_time"] = d.index[t]
        tr["score"] = round(float(d["sig_score"].iat[t]), 1)
        trades.append(tr)
        day_pnl[day] = day_pnl.get(day, 0.0) + tr["net_pnl"]
        day_n[day] = day_n.get(day, 0) + 1
        t = tr["exit_pos"] + 1

    df = pd.DataFrame(trades)
    if df.empty:
        return BacktestResult(df, pd.DataFrame(), {"Total trades": 0}, skipped, n_sig)
    df = df.drop(columns=["status", "exit_pos"])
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
