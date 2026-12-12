"""Training and honest testing of the price-action benchmark checklist (pure logic, no Streamlit).

What "training" means here, and what keeps it honest:
  * the history is split in time: the FIRST 60% is the training period, the LAST 40% is never touched until the final check;
  * the 7 benchmarks that have long daily history (gap, previous high/low, daily trend, 20 EMA, 50 SMA, 200 SMA, 52-week range)
    are scored with the rules as defined, at each day's open, using only earlier sessions (verified leak-free);
  * weights are learned by logistic regression on the training period only, with each rule's DIRECTION FIXED (weights cannot be
    negative): a benchmark that did not work in the direction the rule claims ends up with weight 0 - it is never silently reversed;
  * the call thresholds come from the training period's score distribution (a call on roughly the strongest quarter of days),
    never from outcomes;
  * learned weights replace the equal weights ONLY if they beat equal weights out of sample by a margin AND hold on a second index.
    Otherwise the equal-weight checklist stays, and the page says so.
Benchmarks that need live or intraday data (change vs LTP, VWAP, intraday trend, breadth) cannot be tested on free history; they keep
equal weight and are flagged as untested.
"""
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

import bm_rules as bm
from bm_rules import BMConfig, TRAINABLE

TRAIN_FRAC = 0.6
MIN_AUC, MIN_GAIN = 0.53, 0.01          # adoption rule (set before looking at any test result)


def _auc(y, s) -> float:
    y, s = np.asarray(y), np.asarray(s)
    return float(roc_auc_score(y, s)) if len(np.unique(y)) > 1 and np.nanstd(s) > 0 else 0.5


def fit_nonneg(X: np.ndarray, y: np.ndarray, C: float = 0.5) -> np.ndarray:
    """Logistic regression whose coefficients are all >= 0: any feature that gets a negative weight is dropped and the rest refit."""
    keep = list(range(X.shape[1]))
    while keep:
        m = LogisticRegression(C=C, max_iter=1000).fit(X[:, keep], y)
        coef = m.coef_[0]
        if (coef >= 0).all():
            w = np.zeros(X.shape[1])
            w[keep] = coef
            return w
        keep = [k for k, c in zip(keep, coef) if c >= 0]
    return np.zeros(X.shape[1])


def _outcomes(f: pd.DataFrame) -> dict:
    """The outcome is always something NOT yet known when the benchmarks are read (open -> close for the 'read at the open' variant,
    tomorrow's close-to-close move for the 'read at the close' variant). Otherwise the opening gap would make the test look better than it is."""
    return {"oc": (f["ret"] > 0).astype(int)}


def _metrics(score: np.ndarray, f: pd.DataFrame) -> dict:
    out = {}
    for name, y in _outcomes(f).items():
        pred = (score > 0).astype(int)
        out[name] = {"auc": _auc(y, score), "acc": float((pred == y).mean() * 100), "base": float(y.mean() * 100), "n": len(y)}
    return out


@dataclass
class TrainResult:
    mode: str                           # "open" (read at the open, trade today) | "close" (read at the close, call tomorrow)
    weights_equal: dict
    weights_learned: dict
    kept: list[str]
    dropped: list[str]
    adopted: bool
    reason: str
    split: pd.Timestamp
    span: tuple
    per_benchmark: pd.DataFrame
    metrics: dict                       # {(market, model): {"oc": {...}, "cc": {...}}}
    cfg: BMConfig                       # thresholds (and weights if adopted) for live use
    scores: pd.DataFrame = field(default_factory=pd.DataFrame)      # test-period calls of the deployed checklist
    nifty: pd.DataFrame = field(default_factory=pd.DataFrame)


def derive_thresholds(scores_train: pd.DataFrame, base: BMConfig) -> BMConfig:
    """Call on roughly the strongest quarter of days: thresholds from the TRAINING score distribution (never from outcomes)."""
    win = np.where(scores_train["net"] >= 0, scores_train["bullish"], scores_train["bearish"])
    return replace(base, min_net_score=float(np.round(np.quantile(scores_train["net"].abs(), 0.75), 0)),
                   min_win_score=float(np.round(np.quantile(win, 0.60), 0)))


def run_training(histories: dict[str, pd.DataFrame], primary: str = "Nifty 50", base: BMConfig | None = None, mode: str = "open") -> TrainResult:
    """histories: {name: daily OHLC}. The entry named `primary` is used for training; the others are transfer checks.

    mode "open": benchmarks read at each open, outcome = open -> close.  mode "close": read at each close, outcome = tomorrow's close -> close."""
    base = base or BMConfig()
    build = bm.history_features if mode == "open" else bm.history_features_eod
    feats = {k: build(v, base).dropna(subset=TRAINABLE + ["ret", "atr"]) for k, v in histories.items()}
    f = feats[primary]
    cut = int(len(f) * TRAIN_FRAC)
    tr, te = f.iloc[:cut], f.iloc[cut:]
    X_tr, y_tr = tr[TRAINABLE].to_numpy(), (tr["ret"] > 0).astype(int).to_numpy()

    w_raw = fit_nonneg(X_tr, y_tr)
    kept = [k for k, w in zip(TRAINABLE, w_raw) if w > 0]
    dropped = [k for k in TRAINABLE if k not in kept]
    w_learned = {k: (float(w / w_raw[w_raw > 0].mean()) if w > 0 else 0.0) for k, w in zip(TRAINABLE, w_raw)} if kept else {k: 0.0 for k in TRAINABLE}
    w_equal = {k: 1.0 for k in TRAINABLE}

    metrics, rows = {}, []
    for name, fr in feats.items():
        t = fr.iloc[int(len(fr) * TRAIN_FRAC):]
        Xt = t[TRAINABLE].to_numpy()
        metrics[(name, "Equal weights")] = _metrics(Xt @ np.array([w_equal[k] for k in TRAINABLE]), t)
        metrics[(name, "Learned weights")] = _metrics(Xt @ np.array([w_learned[k] for k in TRAINABLE]), t)
    for k in TRAINABLE:
        s = te[k].to_numpy()
        m = _metrics(s, te)
        rows.append({"Benchmark": bm.LABEL[k], "Learned weight": w_learned[k], "Used": "yes" if k in kept else "no (weight 0)",
                     "Out-of-sample AUC": m["oc"]["auc"], "Right % (sign of the rule)": m["oc"]["acc"]})
    per = pd.DataFrame(rows)

    auc_eq = metrics[(primary, "Equal weights")]["oc"]["auc"]
    auc_ln = metrics[(primary, "Learned weights")]["oc"]["auc"]
    others = [k for k in feats if k != primary]
    transfer = [metrics[(k, "Learned weights")]["oc"]["auc"] for k in others]
    adopted = bool(kept) and auc_ln >= MIN_AUC and auc_ln - auc_eq >= MIN_GAIN and all(a > 0.5 for a in transfer)
    why = (f"Learned weights reached AUC {auc_ln:.3f} on the unseen test period (equal weights {auc_eq:.3f}) and held on the other indices ("
           + ", ".join(f"{a:.3f}" for a in transfer) + ")." if adopted else
           f"Not adopted: out-of-sample AUC with learned weights was {auc_ln:.3f} vs {auc_eq:.3f} with equal weights (needs at least {MIN_AUC:.2f} and a gain of "
           f"{MIN_GAIN:.2f}" + (", and > 0.5 on the other indices: " + ", ".join(f"{a:.3f}" for a in transfer) if others else "") + "). The equal-weight checklist stays.")

    eq_cfg = derive_thresholds(bm.score_frame(tr, w_equal, base), base)
    deployed = {**{k: 1.0 for k in bm.BENCH}, **({k: w_learned[k] for k in TRAINABLE} if adopted else {})}
    cfg = replace(eq_cfg, weights=deployed, use_learned=adopted)
    scores = bm.score_frame(te, {k: deployed[k] for k in TRAINABLE}, cfg)
    return TrainResult(mode, w_equal, w_learned, kept, dropped, adopted, why, te.index[0], (f.index[0], f.index[-1]), per, metrics, cfg, scores, f[["open", "close"]].rename(columns={"open": "Open", "close": "Close"}))


def run_all(histories: dict[str, pd.DataFrame], primary: str = "Nifty 50") -> dict[str, TrainResult]:
    """Both variants under the identical protocol. Two variants are tried, which the page states."""
    return {m: run_training(histories, primary, mode=m) for m in ("open", "close")}


def backtest(result: TrainResult, ohlc: pd.DataFrame, app, mi_cfg):
    """Trade the checklist's calls on the unseen test period (entry at the open, stop-loss, two targets, full costs) with the app's simulator.

    "open" variant: the call is made at that day's open and traded that day (the previous-close -> close view is left out because the gap is
    already known). "close" variant: the call is made at the close and traded at the NEXT open, so the day's own gap is part of the outcome."""
    import mi_backtest as mb
    sc = result.scores.copy()
    if result.mode == "close":
        days = ohlc.index
        nxt = pd.Series(days[1:], index=days[:-1])
        sc = sc[sc.index.isin(nxt.index)]
        sc.index = nxt.reindex(sc.index).to_numpy()
    r = mb.trade_scores(sc, ohlc[["Open", "High", "Low", "Close"]], app, mi_cfg)
    r.direction = mb.direction_table(sc, ohlc, mi_cfg, gap_view=result.mode == "close")
    return r
