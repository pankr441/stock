"""Track record: score past signals against what price actually did (pure logic, no Streamlit).

A signal is called CORRECT when price reached Target 1 before the stop-loss (the same rules and the
same entry - next candle's open - used everywhere else). Nothing is cherry-picked: every signal in
the chosen period is scored, and a random-entry baseline is computed with the same stops/targets so
you can see whether the signals add anything beyond luck.
"""
import math
from datetime import date

import numpy as np
import pandas as pd

from backtesting import simulate_trade
from config import AppConfig
from risk_management import TradePlan, estimate_premium
from signal_engine import plan_at, strength_label

COLUMNS = ["signal_time", "direction", "score", "strength", "entry", "stop", "t1", "t2", "outcome", "correct",
           "points", "r_multiple", "exit_time"]


def outcome_label(reason: str, t1_hit: bool) -> str:
    if reason == "Target 2":
        return "🎯 Target 2 hit"
    if t1_hit:
        return "✅ Target 1 hit"
    if reason == "Stop-loss":
        return "❌ Stop-loss hit"
    return "⏱ Neither hit (closed at end of day)"


def wilson(correct: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% interval for a hit rate - shows how much a small sample can mislead."""
    if n == 0:
        return 0.0, 0.0
    p = correct / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, centre - half), min(1.0, centre + half)


def _row(signal_time, side, score, plan: TradePlan, res: dict, cfg: AppConfig) -> dict:
    return {"signal_time": signal_time, "direction": side, "score": round(float(score), 1), "strength": strength_label(score, cfg).split(" ")[0],
            "entry": plan.entry, "stop": plan.stop, "t1": plan.t1, "t2": plan.t2,
            "outcome": outcome_label(res["exit_reason"], res["t1_hit"]), "correct": bool(res["t1_hit"]),
            "points": res["points"], "r_multiple": round(res["points"] / plan.risk_pts, 2) if plan.risk_pts else 0.0,
            "exit_time": res["exit_time"]}


def evaluate_signals(d: pd.DataFrame, cfg: AppConfig, interval_min: int, start: date, end: date) -> pd.DataFrame:
    """Score EVERY signal in [start, end] (d = output of generate_signals on completed candles)."""
    sig = d["signal"].to_numpy()
    days = d.index.normalize()
    rows = []
    for t in range(len(d) - 1):
        if not sig[t] or not (pd.Timestamp(start) <= days[t] <= pd.Timestamp(end)) or days[t + 1] != days[t]:
            continue
        entry = float(d["Open"].iat[t + 1])
        plan, _ = plan_at(d, t, sig[t], entry, cfg)
        if plan is None:
            continue
        res = simulate_trade(d, t + 1, plan, 1, estimate_premium(entry, cfg.risk), cfg, interval_min, force_eod=True)
        rows.append(_row(d.index[t], sig[t], d["sig_score"].iat[t], plan, res, cfg))
    return pd.DataFrame(rows, columns=COLUMNS)


def baseline_random(d: pd.DataFrame, cfg: AppConfig, interval_min: int, start: date, end: date,
                    like: pd.DataFrame | None = None, per_signal: int = 15, n: int = 400, seed: int = 7) -> tuple[int, int]:
    """(hits, total) for random entries with the same stop/target rules - the 'luck' benchmark.

    When `like` (the scored signals) is given, random entries are drawn at the same hours of the day as the
    signals, so late-day signals (little time left to reach a target) are compared with late-day luck.
    """
    days = d.index.normalize()
    ok = (d["time_ok"].to_numpy() & d["atr"].notna().to_numpy()
          & (days >= pd.Timestamp(start)) & (days <= pd.Timestamp(end)))
    cand = np.array([t for t in np.flatnonzero(ok) if t + 1 < len(d) and days[t + 1] == days[t]], dtype=int)
    if not len(cand):
        return 0, 0
    rng = np.random.default_rng(seed)
    if like is not None and len(like):
        hours = d.index[cand].hour
        picks = []
        for h, cnt in pd.to_datetime(like["signal_time"]).dt.hour.value_counts().items():
            pool = cand[hours == h]
            if len(pool):
                picks.append(rng.choice(pool, size=min(len(pool), cnt * per_signal), replace=False))
        pick = np.concatenate(picks) if picks else rng.choice(cand, size=min(n, len(cand)), replace=False)
    else:
        pick = rng.choice(cand, size=min(n, len(cand)), replace=False)
    hits = total = 0
    for t in pick:
        side = "CE" if rng.random() < 0.5 else "PE"
        entry = float(d["Open"].iat[t + 1])
        plan, _ = plan_at(d, int(t), side, entry, cfg)
        if plan is None:
            continue
        res = simulate_trade(d, int(t) + 1, plan, 1, estimate_premium(entry, cfg.risk), cfg, interval_min, force_eod=True)
        hits += int(res["t1_hit"])
        total += 1
    return hits, total


def summarize(df: pd.DataFrame) -> dict:
    n = len(df)
    if n == 0:
        return {"n": 0}
    correct = int(df["correct"].sum())
    stopped = int(df["outcome"].str.contains("Stop-loss").sum())
    lo, hi = wilson(correct, n)
    return {"n": n, "correct": correct, "wrong": stopped, "neither": n - correct - stopped, "accuracy": correct / n,
            "ci_low": lo, "ci_high": hi, "t2": int(df["outcome"].str.contains("Target 2").sum()),
            "avg_r": float(df["r_multiple"].mean()), "total_r": float(df["r_multiple"].sum())}


def performance(df: pd.DataFrame) -> dict:
    """Headline numbers for a set of scored signals; still-pending ones are ignored. Read-only view of `evaluate_*` output."""
    done = df[df["correct"].notna()].sort_values("signal_time")
    n = len(done)
    if n == 0:
        return {"n": 0, "pending": int(len(df))}
    wins = int(done["correct"].astype(bool).sum())
    losses = int(done["outcome"].str.contains("Stop-loss").sum())
    r = done["r_multiple"].astype(float).fillna(0.0)
    cum = r.cumsum().to_numpy()
    peak = np.maximum.accumulate(np.concatenate([[0.0], cum]))[1:]
    risk = (done["entry"] - done["stop"]).abs().replace(0, np.nan)
    lo, hi = wilson(wins, n)
    return {"n": n, "wins": wins, "losses": losses, "flat": n - wins - losses, "pending": int(len(df) - n),
            "win_rate": wins / n, "ci_low": lo, "ci_high": hi, "points": float(done["points"].astype(float).sum()),
            "total_r": float(cum[-1]), "avg_r": float(r.mean()), "max_dd_r": float((cum - peak).min()),
            "planned_rr": float(((done["t1"] - done["entry"]).abs() / risk).mean())}


def breakdown(df: pd.DataFrame, by: str) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    g = df.groupby(by).agg(Signals=("correct", "size"), Correct=("correct", "sum"), AvgR=("r_multiple", "mean"))
    g["Accuracy %"] = (g["Correct"] / g["Signals"] * 100).round(1)
    g["AvgR"] = g["AvgR"].round(2)
    return g.reset_index()


def evaluate_records(candles: pd.DataFrame, records: list[dict], cfg: AppConfig, interval_min: int, today: date) -> pd.DataFrame:
    """Score signals the app logged live, using candles fetched afterwards. Unfinished ones show as pending."""
    rows = []
    for r in records:
        t0 = pd.Timestamp(r["signal_time"])
        pos = int(candles.index.searchsorted(t0 + pd.Timedelta(minutes=interval_min)))
        plan = TradePlan(r["direction"], r["entry"], r["stop"], r["t1"], r["t2"], 1.0)
        if pos >= len(candles):
            rows.append({**_pending(r, plan), "outcome": "⏳ Waiting for the next candle"})
            continue
        stale = candles.index[pos].date() < today
        res = simulate_trade(candles, pos, plan, 1, estimate_premium(plan.entry, cfg.risk), cfg, interval_min, force_eod=stale)
        if res["status"] == "OPEN":
            rows.append({**_pending(r, plan), "outcome": "⏳ Still open (stop/targets not reached yet)"})
            continue
        rows.append(_row(t0, r["direction"], r["score"], plan, res, cfg))
    return pd.DataFrame(rows, columns=COLUMNS)


def _pending(r: dict, plan: TradePlan) -> dict:
    return {"signal_time": pd.Timestamp(r["signal_time"]), "direction": r["direction"], "score": r["score"], "strength": "",
            "entry": plan.entry, "stop": plan.stop, "t1": plan.t1, "t2": plan.t2, "correct": None, "points": None,
            "r_multiple": None, "exit_time": None}
