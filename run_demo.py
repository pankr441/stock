"""Smoke test: run all 18 strategies on synthetic intraday OHLCV and print what fired.

    python run_demo.py            # 40 sessions of 5-minute bars
    python run_demo.py --days 80 --seed 7
"""
import argparse

import numpy as np
import pandas as pd

from strategies import StrategyConfig, StrategyEngine


def synthetic_ohlcv(days: int = 40, seed: int = 42, bar_min: int = 5, start_price: float = 25000.0) -> pd.DataFrame:
    """Sessions 09:15-15:30 IST with gaps, trend / range / reversal days, volatility clusters and volume spikes."""
    rng = np.random.default_rng(seed)
    bars = (375 // bar_min)
    sessions = pd.bdate_range("2026-01-05", periods=days)
    rows, price = [], start_price
    for day in sessions:
        r = rng.random()
        gap = rng.normal(0, 0.005) if r > 0.2 else rng.choice([-1, 1]) * rng.uniform(0.016, 0.03)
        price *= 1 + gap
        regime = rng.choice(["trend_up", "trend_down", "range", "reversal"], p=[0.28, 0.28, 0.3, 0.14])
        base_vol = rng.uniform(0.0004, 0.0009)
        drift = {"trend_up": 0.00025, "trend_down": -0.00025, "range": 0.0, "reversal": 0.0}[regime]
        idx = pd.date_range(f"{day:%Y-%m-%d} 09:15", periods=bars, freq=f"{bar_min}min", tz="Asia/Kolkata")
        level, prev = price, price
        big_gap = abs(gap) >= 0.016
        for k, ts in enumerate(idx):
            sigma = base_vol * (2.0 if k < 4 else 1.0) * (1 + 1.5 * (rng.random() < 0.06))
            d = drift * (-1 if regime == "reversal" and k > bars // 2 else 1)
            if regime == "reversal":
                d += 0.0003 * np.sign(drift if drift else 1) * (1 if k <= bars // 2 else -2)
            if regime == "range":
                d = -0.04 * (prev - level) / level                    # mean-reverting around the day's anchor
            if big_gap and k >= 2:
                d += 0.0004 * np.sign(gap) * (k < 30)                 # gap-and-go days keep running
            o = prev
            c = o * (1 + d + rng.normal(0, sigma))
            hi = max(o, c) * (1 + abs(rng.normal(0, sigma * 0.6)))
            lo = min(o, c) * (1 - abs(rng.normal(0, sigma * 0.6)))
            u = 1.8 if (k < 6 or k > bars - 8) else 0.8 if bars * 0.35 < k < bars * 0.6 else 1.0
            u *= 3.5 if (big_gap and k < 12) else 1.0
            vol = 150_000 * u * rng.lognormal(0, 0.35) * (4 if rng.random() < 0.05 else 1)
            rows.append((ts, o, hi, lo, c, vol))
            prev = c
        price = prev
    return pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=40)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    ohlcv = synthetic_ohlcv(args.days, args.seed)
    print(f"Synthetic data: {len(ohlcv)} bars, {ohlcv['timestamp'].dt.date.nunique()} sessions, "
          f"{ohlcv['timestamp'].iloc[0]:%Y-%m-%d %H:%M} -> {ohlcv['timestamp'].iloc[-1]:%Y-%m-%d %H:%M} IST\n")

    engine = StrategyEngine(StrategyConfig())
    df, results = engine.evaluate(ohlcv)
    if engine.errors:
        print("STRATEGY ERRORS:")
        for k, e in engine.errors.items():
            print(f"  {k}: {e}")
        raise SystemExit(1)

    rows = []
    for s in engine.strategies:
        r = results[s.name]
        fired = r[r["side"] != 0]
        buy, sell = fired[fired["side"] == 1], fired[fired["side"] == -1]
        rr = (fired["target"] - fired["entry"]).abs() / fired["risk"] if len(fired) else pd.Series(dtype=float)
        bad_side = int(((buy["stop"] >= buy["entry"]) | (buy["target"] <= buy["entry"])).sum() + ((sell["stop"] <= sell["entry"]) | (sell["target"] >= sell["entry"])).sum())
        rows.append({"#": len(rows) + 1, "Strategy": s.name, "Category": s.category, "BUY": len(buy), "SELL": len(sell),
                     "Avg conf": round(float(fired["conf"].mean()), 2) if len(fired) else np.nan,
                     "Min R:R": round(float(rr.min()), 2) if len(rr) else np.nan, "Bad levels": bad_side})
    table = pd.DataFrame(rows)
    pd.set_option("display.width", 200, "display.max_columns", 20)
    print(table.to_string(index=False))
    print(f"\nTotal signals: {int(table['BUY'].sum() + table['SELL'].sum())} | strategies that fired: {int(((table['BUY'] + table['SELL']) > 0).sum())}/{len(table)}"
          f" | level violations: {int(table['Bad levels'].sum())}")

    cons = engine._consensus(df, results)
    best = cons.loc[cons["consensus_score"].abs().nlargest(1).index]
    print(f"\nStrongest consensus bar: {best.index[0]:%Y-%m-%d %H:%M}  score={best['consensus_score'].iloc[0]:+.0f}  "
          f"BUY={int(best['buy_count'].iloc[0])} SELL={int(best['sell_count'].iloc[0])}")

    live = engine.run(ohlcv, symbol="SYNTH", active_bars=12)
    print(f"\nSignals on the last 12 bars ({len(live)}), consensus {live.attrs['consensus']}:")
    if len(live):
        show = live.drop(columns=["metadata", "category"])
        num = ["entry_price", "stop_loss", "take_profit", "confidence"]
        show[num] = show[num].round(2)
        print(show.to_string(index=False))


if __name__ == "__main__":
    main()
