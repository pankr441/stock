"""Backtest of the rule-based engine and the ML model on stored option-chain snapshots, with realistic execution.

Execution assumptions (all configurable in `ExecutionRules` / `CostConfig` / `RiskRules`):
* a decision at snapshot t is executed `entry_delay_snapshots` later, at THAT snapshot's quote: buys pay the ask, sells receive the bid
  (the last price when a side is not quoted), plus `slippage_points` on every fill;
* brokerage, STT, exchange, SEBI, stamp duty and GST are charged on both legs (`risk_management.leg_charges`);
* the stop-loss, targets and time exit are checked on stored snapshots only, so a gap through a stop fills at the worse stored price;
* one position at a time; the daily loss limit, trade cap and no-entry / square-off times apply; quantity comes from the same sizing rules;
* nothing is held overnight: the position is closed at the last snapshot of the day.
Both strategies are replayed over the same period and the same snapshots, so the comparison is like for like.
"""
import json
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd

from config import CostConfig
from fo_broker import round_tick
from oci_analysis import atm_strike
from oci_config import OciConfig
from oci_risk import DayState, OciPlan, build_plan, entry_block, square_off_due
from oci_signals import Context, TechState, evaluate
from oci_store import OciStore
from oci_strikes import StrikeChoice, select_strike
from risk_management import leg_charges

MARGIN_MIN = 30                       # history loaded before the window so look-backs work at its start


@dataclass
class Replay:
    meta: pd.DataFrame                # time-ordered snapshots (id, ts, spot, atm, step, expiry, tech, ...)
    chains: dict                      # snapshot id -> chain frame
    techs: list
    ts: np.ndarray                    # numpy datetimes for fast look-ups


@dataclass
class Decision:
    idx: int
    kind: str
    choice: StrikeChoice
    plan: OciPlan


@dataclass
class BacktestResult:
    name: str
    metrics: dict
    trades: pd.DataFrame
    decisions: list = field(default_factory=list)       # (snapshot id, kind) of every decision taken
    note: str = ""


def load_replay(store: OciStore, since: datetime) -> Replay | None:
    meta = store.snapshots(since=since - timedelta(minutes=MARGIN_MIN)).sort_values("ts").reset_index(drop=True)
    if meta.empty:
        return None
    strikes = store.strikes_bulk(meta["id"].tolist())
    chains = {sid: g.drop(columns="snapshot_id").set_index("strike").sort_index() for sid, g in strikes.groupby("snapshot_id")}
    techs = [TechState.from_dict(json.loads(t) if isinstance(t, str) else None) for t in meta["tech"]]
    return Replay(meta, chains, techs, meta["ts"].to_numpy())


def _years(expiry: date, now: datetime, close_min: int = 15 * 60 + 30) -> float:
    return max((datetime.combine(expiry, datetime.min.time()) + timedelta(minutes=close_min) - now).total_seconds(), 0.0) / (365 * 86400)


def rules_decider(replay: Replay, cfg: OciConfig, capital: float):
    """decider(i, day) -> Decision | None, using the same engine as the live page, on snapshot i and the one `history_lookback_min` earlier."""
    lb = np.timedelta64(cfg.data.history_lookback_min, "m")

    def decide(i: int, day: DayState) -> Decision | None:
        row = replay.meta.iloc[i]
        ts = row["ts"].to_pydatetime()
        j = int(np.searchsorted(replay.ts, np.datetime64(row["ts"]) - lb, side="right")) - 1
        prev = replay.meta.iloc[j] if j >= 0 and replay.meta.iloc[j]["ts"].date() == ts.date() else None
        expiry = date.fromisoformat(row["expiry"])
        ctx = Context(df=replay.chains[row["id"]], spot=float(row["spot"]), step=float(row["step"]), expiry=expiry, now=ts, tech=replay.techs[i],
                      prev_df=replay.chains[prev["id"]] if prev is not None else None,
                      momentum_pct=(row["spot"] / prev["spot"] - 1) * 100 if prev is not None else None, data_block="", funds=capital, open_exposure=0.0,
                      day=day, lot_size=cfg.risk.lot_size, years=_years(expiry, ts))
        sig, _ = evaluate(ctx, cfg)
        return Decision(i, sig.direction, sig.strike, sig.plan) if sig.direction and sig.strike and sig.plan else None
    return decide


def ml_decider(replay: Replay, cfg: OciConfig, probs: dict, capital: float, confirm=None):
    """Enter CALL when calibrated P(up) >= entry_prob, PUT when it is <= 1 - entry_prob. `confirm(i, day)` may return the direction another
    strategy wants at the same moment; the trade is taken only when it agrees (used for the "rules + ML agree" strategy)."""
    thr = cfg.ml.entry_prob

    def decide(i: int, day: DayState) -> Decision | None:
        row = replay.meta.iloc[i]
        p = probs.get(int(row["id"]))
        if p is None:
            return None
        kind = "CE" if p >= thr else "PE" if p <= 1 - thr else None
        if kind is None:
            return None
        if confirm is not None:
            other = confirm(i, day)
            if other is None or other.kind != kind:
                return None
        chain, ts = replay.chains[row["id"]], row["ts"].to_pydatetime()
        expiry = date.fromisoformat(row["expiry"])
        choice, _ = select_strike(chain, kind, float(row["spot"]), atm_strike(chain, row["spot"]), float(row["step"]), _years(expiry, ts), cfg.risk.lot_size,
                                  capital, cfg.strike, cfg.execution.use_bid_ask, expiry.strftime("%d%b%y").upper())
        if choice is None:
            return None
        plan, _ = build_plan(choice, replay.techs[i].atr, float(row["spot"]), None, cfg.risk, capital)
        return Decision(i, kind, choice, plan) if plan else None
    return decide


def _quote(chain: pd.DataFrame, strike: float, kind: str) -> dict | None:
    p = kind.lower()
    if strike not in chain.index:
        return None
    r = chain.loc[strike]

    def pos(x):
        return float(x) if x is not None and x == x and x > 0 else None
    return {"ltp": pos(r.get(f"{p}_ltp")), "bid": pos(r.get(f"{p}_bid")), "ask": pos(r.get(f"{p}_ask"))}


def simulate(replay: Replay, decider, cfg: OciConfig, costs: CostConfig, start: datetime, hold_min: int, name: str, eval_every_min: int = 1) -> BacktestResult:
    ex, rk = cfg.execution, cfg.risk
    meta, n = replay.meta, len(replay.meta)
    trades, decisions, unfilled = [], [], 0
    day, day_date = DayState(), None
    pos, pending, last_eval = None, None, None

    for i in range(n):
        row = meta.iloc[i]
        ts: datetime = row["ts"].to_pydatetime()
        if day_date != ts.date():
            day, day_date, pending, last_eval = DayState(date=str(ts.date())), ts.date(), None, None
        last_of_day = i == n - 1 or meta.iloc[i + 1]["ts"].date() != ts.date()

        if pos is not None:
            q = _quote(replay.chains[row["id"]], pos["strike"], pos["kind"])
            price = (q["bid"] if ex.use_bid_ask and q["bid"] else q["ltp"]) if q else None
            if price is not None:
                pos["last"] = price
            reason = None
            if price is not None and price <= pos["sl"]:
                reason = "Stop-loss"
            elif price is not None and price >= pos["t2"]:
                reason = "Target 2"
            elif ts >= pos["ts"] + timedelta(minutes=hold_min):
                reason = "Time exit"
            elif square_off_due(rk, ts) or last_of_day:
                reason = "Square-off"
            if price is not None and price >= pos["t1"]:
                pos["sl"] = max(pos["sl"], pos["entry"])
            if reason:
                fill = round_tick(max(pos["last"] - ex.slippage_points, 0.05))
                gross = (fill - pos["entry"]) * pos["qty"]
                charges = leg_charges(pos["entry"], pos["qty"], "BUY", costs) + leg_charges(fill, pos["qty"], "SELL", costs)
                trades.append({"strategy": name, "entry_time": pos["ts"], "exit_time": ts, "kind": pos["kind"], "strike": pos["strike"], "qty": pos["qty"],
                               "entry": pos["entry"], "exit": fill, "reason": reason, "gross": gross, "charges": charges, "net": gross - charges,
                               "hold_min": (ts - pos["ts"]).total_seconds() / 60})
                day.realized += gross - charges
                pos = None

        if pos is None and pending is not None and i >= pending[0]:
            d: Decision = pending[1]
            pending = None
            q = _quote(replay.chains[row["id"]], d.choice.strike, d.kind)
            ref = (q["ask"] if ex.use_bid_ask and q["ask"] else q["ltp"]) if q else None
            if ref is None:
                unfilled += 1
            elif not entry_block(rk, day, ts, 0, 0.0) and not last_of_day:
                fill = round_tick(ref + ex.slippage_points)
                shift = fill - d.plan.entry
                pos = {"ts": ts, "kind": d.kind, "strike": d.choice.strike, "qty": d.plan.qty, "entry": fill, "sl": d.plan.sl + shift,
                       "t1": d.plan.t1 + shift, "t2": d.plan.t2 + shift, "last": ref}
                day.trades += 1

        if pos is None and pending is None and ts >= start and not last_of_day:
            if last_eval is None or ts - last_eval >= timedelta(minutes=eval_every_min):
                last_eval = ts
                if not entry_block(rk, day, ts, 0, 0.0):
                    d = decider(i, day)
                    if d is not None:
                        decisions.append((int(row["id"]), d.kind))
                        pending = (min(i + max(ex.entry_delay_snapshots, 1), n - 1), d)

    df = pd.DataFrame(trades)
    return BacktestResult(name, summarize(df, rk.capital, unfilled, len(decisions)), df, decisions)


def option_bias_history(store: OciStore, cfg: OciConfig, interval_min: int, start: date, end: date) -> dict[str, tuple[float, float]]:
    """Option-chain lean per price candle, rebuilt from the stored snapshots with the SAME rules as the live page.

    Returns {'YYYY-MM-DD HH:MM': (bull, bear)} (each 0-1), keyed by the candle that had just completed when the snapshot was taken; the first
    snapshot after a candle closes wins (as live). Candles with no stored snapshot get no entry, so they stay price-only (never invented).
    """
    replay = load_replay(store, datetime.combine(start, datetime.min.time()))
    if replay is None:
        return {}
    lb = np.timedelta64(cfg.data.history_lookback_min, "m")
    out: dict[str, tuple[float, float]] = {}
    for i in range(len(replay.meta)):
        row = replay.meta.iloc[i]
        ts = row["ts"].to_pydatetime()
        if not (start <= ts.date() <= end):
            continue
        j = int(np.searchsorted(replay.ts, np.datetime64(row["ts"]) - lb, side="right")) - 1
        prev = replay.meta.iloc[j] if j >= 0 and replay.meta.iloc[j]["ts"].date() == ts.date() else None
        expiry = date.fromisoformat(row["expiry"])
        ctx = Context(df=replay.chains[row["id"]], spot=float(row["spot"]), step=float(row["step"]), expiry=expiry, now=ts, tech=replay.techs[i],
                      prev_df=replay.chains[prev["id"]] if prev is not None else None,
                      momentum_pct=(row["spot"] / prev["spot"] - 1) * 100 if prev is not None else None, data_block="", funds=cfg.risk.capital,
                      open_exposure=0.0, day=DayState(), lot_size=cfg.risk.lot_size, years=_years(expiry, ts))
        sig, _ = evaluate(ctx, cfg)
        parts = [c for c in sig.components if c.name in ("oi", "oi_change", "pcr") and c.available and c.weight > 0]
        w = sum(c.weight for c in parts)
        m = ts.hour * 60 + ts.minute
        m -= m % interval_min + interval_min
        if w > 0 and m >= 0:
            out.setdefault(f"{ts:%Y-%m-%d} {m // 60:02d}:{m % 60:02d}",
                           (sum(c.weight * c.bull for c in parts) / w / 100, sum(c.weight * c.bear for c in parts) / w / 100))
    return out


def summarize(t: pd.DataFrame, capital: float, unfilled: int = 0, decisions: int = 0) -> dict:
    if t.empty:
        return {"decisions": decisions, "trades": 0, "unfilled": unfilled}
    net = t["net"]
    eq = net.cumsum()
    dd = float((eq - eq.cummax().clip(lower=0)).min())
    wins, losses = net[net > 0].sum(), -net[net < 0].sum()
    return {"decisions": decisions, "trades": int(len(t)), "unfilled": unfilled, "win_rate": float((net > 0).mean()), "net_pnl": float(net.sum()),
            "gross_pnl": float(t["gross"].sum()), "costs": float(t["charges"].sum()), "avg_trade": float(net.mean()),
            "profit_factor": float(wins / losses) if losses > 0 else float("inf") if wins > 0 else 0.0, "max_drawdown": dd,
            "return_pct": float(net.sum() / capital * 100), "avg_hold_min": float(t["hold_min"].mean()),
            "trade_sharpe": float(net.mean() / net.std(ddof=1) * np.sqrt(len(net))) if len(net) > 2 and net.std(ddof=1) > 0 else None}


def direction_accuracy(decisions: list, data: pd.DataFrame, h: int) -> dict:
    """Share of decisions after which NIFTY actually moved the predicted way over `h` minutes (no option costs involved)."""
    col = f"ret_{h}m"
    rows = [(data.at[sid, col], kind) for sid, kind in decisions if sid in data.index and data.at[sid, col] == data.at[sid, col]]
    if not rows:
        return {"n": 0, "hit_rate": None}
    return {"n": len(rows), "hit_rate": float(np.mean([(r > 0) if k == "CE" else (r < 0) for r, k in rows]))}


def compare(store: OciStore, cfg: OciConfig, costs: CostConfig, start: datetime, horizon: int, result, data: pd.DataFrame) -> dict[str, BacktestResult]:
    """Rule-based vs ML vs both-agree over the ML test period. `result` is the HorizonResult for `horizon` (it may have no model)."""
    replay = load_replay(store, start)
    if replay is None:
        return {}
    cap = cfg.risk.capital
    rules_fn = rules_decider(replay, cfg, cap)
    out = {"Rule-based": simulate(replay, rules_fn, cfg, costs, start, horizon, "Rule-based")}
    if result is not None and result.model is not None and result.test_prob is not None:
        probs = {int(i): float(p) for i, p in zip(result.test_index, result.test_prob)}
        ml = simulate(replay, ml_decider(replay, cfg, probs, cap), cfg, costs, start, horizon, f"ML ({horizon} min)")
        if not result.probability_ok:
            ml.note = "The model failed its reliability checks, so these results are for information only: " + "; ".join(result.metrics.get("not_ok_reasons", []))
        out[ml.name] = ml
        out["Rules + ML agree"] = simulate(replay, ml_decider(replay, cfg, probs, cap, confirm=rules_fn), cfg, costs, start, horizon, "Rules + ML agree")
    for r in out.values():
        r.metrics["direction"] = direction_accuracy(r.decisions, data, horizon) if not data.empty else {"n": 0, "hit_rate": None}
    return out
