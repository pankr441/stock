"""Pattern study: does each candlestick pattern actually predict anything on this instrument? (pure logic)

For every pattern we measure what price did after it appeared, in the direction the pattern claims, and compare that with
what price did after ANY candle (the baseline - markets drift, so a "hit rate" alone proves nothing).

It is trained and tested honestly: the first 60% of the history is the training period, where a pattern must show a
statistically meaningful edge; it is then re-checked on the unseen last 40%. Only patterns that pass both are "validated".
Entry is the close of the pattern candle (the earliest moment it is known), so there is no look-ahead.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from candlestick_patterns import PATTERNS, detect_patterns
from config import PatternConfig

MIN_TRAIN, MIN_TEST = 12, 8


@dataclass
class Study:
    table: pd.DataFrame
    n_bars: int
    horizon: int
    split: pd.Timestamp
    span: tuple

    @property
    def validated(self) -> list[str]:
        return list(self.table.loc[self.table["Verdict"] == "Validated", "Pattern"])

    @property
    def expected_false_positives(self) -> float:
        """Patterns that would pass by pure luck: P(train p<=0.10) x P(test edge>0) ~ 5% of the patterns examined."""
        return round(0.05 * int((self.table["Verdict"] != "Too few examples").sum()), 1)


def _stats(flag: np.ndarray, direction: np.ndarray, valid: np.ndarray, seg: np.ndarray) -> dict:
    """Hit rate, baseline hit rate and mean directional move for one pattern inside one segment of the history."""
    m = flag & seg & valid
    n = int(m.sum())
    base_set = seg & valid
    base = float((direction[base_set] > 0).mean()) if base_set.any() else float("nan")
    if n == 0:
        return {"n": 0, "hit": float("nan"), "base": base, "avg": float("nan"), "k": 0}
    d = direction[m]
    return {"n": n, "hit": float((d > 0).mean()), "base": base, "avg": float(d.mean() * 100), "k": int((d > 0).sum())}


def run_study(d: pd.DataFrame, cfg: PatternConfig, horizon: int = 3, train_frac: float = 0.6, intraday: bool = False) -> Study:
    """`d` = candles with an `atr` column (compute_indicators output). Returns one row per pattern."""
    pats = detect_patterns(d, d["atr"], cfg)
    close = d["Close"]
    fwd = close.shift(-horizon) / close - 1
    valid = fwd.notna().to_numpy()
    if intraday:                                              # a trade is closed within the same session
        day = pd.Series(d.index.normalize(), index=d.index)
        valid &= (day.shift(-horizon) == day).to_numpy()
    pos = np.flatnonzero(valid)
    cut = pos[int(len(pos) * train_frac)] if len(pos) else 0
    idx = np.arange(len(d))
    train, test, allseg = idx < cut, idx >= cut, np.ones(len(d), bool)
    fv = fwd.to_numpy()

    rows = []
    for name, (side, _, _) in PATTERNS.items():
        if side not in ("bull", "bear"):
            rows.append({"Pattern": name, "Direction": "Indecision", "Seen": int(pats[name].sum()),
                         "Hit %": None, "Baseline %": None, "Edge (pts)": None, "Avg move %": None,
                         "Train n": None, "Train edge": None, "Test n": None, "Test hit %": None, "Test edge": None,
                         "Verdict": "No trade"})
            continue
        sign = 1.0 if side == "bull" else -1.0
        direction = sign * fv
        flag = pats[name].to_numpy()
        a, tr, te = (_stats(flag, direction, valid, seg) for seg in (allseg, train, test))
        p_train = (binomtest(tr["k"], tr["n"], min(max(tr["base"], 1e-6), 1 - 1e-6), alternative="greater").pvalue if tr["n"] else 1.0)
        if a["n"] < MIN_TRAIN + MIN_TEST or tr["n"] < MIN_TRAIN or te["n"] < MIN_TEST:
            verdict = "Too few examples"
        elif tr["hit"] > tr["base"] and p_train <= 0.10 and te["hit"] > te["base"] and te["avg"] > 0:
            verdict = "Validated"
        else:
            verdict = "No edge"
        rows.append({"Pattern": name, "Direction": "Bullish" if side == "bull" else "Bearish", "Seen": a["n"],
                     "Hit %": a["hit"] * 100, "Baseline %": a["base"] * 100, "Edge (pts)": (a["hit"] - a["base"]) * 100,
                     "Avg move %": a["avg"], "Train n": tr["n"], "Train edge": (tr["hit"] - tr["base"]) * 100,
                     "Test n": te["n"], "Test hit %": te["hit"] * 100, "Test edge": (te["hit"] - te["base"]) * 100, "Verdict": verdict})
    table = pd.DataFrame(rows)
    order = {"Validated": 0, "No edge": 1, "Too few examples": 2, "No trade": 3}
    table = table.assign(_o=table["Verdict"].map(order)).sort_values(["_o", "Seen"], ascending=[True, False]).drop(columns="_o")
    return Study(table.reset_index(drop=True), int(valid.sum()), horizon, d.index[cut] if len(d) else pd.NaT, (d.index[0], d.index[-1]))
