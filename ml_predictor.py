"""Next-day direction model: richer features, cross-market cues, ensemble, walk-forward evaluation.

Honest by construction:
  * every feature at row t uses information available at the close of day t (cross-market series are
    aligned so a value is only used once it has actually been published);
  * evaluation is walk-forward - the model that predicts a day was trained only on earlier days;
  * a 'no call' threshold is offered, and coverage is reported alongside accuracy, so selecting only
    confident days is visible rather than hidden.
"""
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from candlestick_patterns import BEAR_PATTERNS, BULL_PATTERNS, PATTERNS, detect_patterns
from config import PatternConfig
from technical_indicators import atr, rsi

# Cross-market cues per market: symbol -> (label, lag).
# lag 0: known by the base market's close on the same date.  lag 1: published AFTER the base close of date d-1
# but before the base market trades on date d (e.g. Asian closes before the US open).
CUES = {
    "IN": {"^GSPC": ("sp500", 0), "^IXIC": ("nasdaq", 0), "^VIX": ("vix", 0), "^INDIAVIX": ("indiavix", 0),
           "USDINR=X": ("usdinr", 0), "CL=F": ("crude", 0), "^NSEI": ("nifty", 0)},
    "US": {"^VIX": ("vix", 0), "^TNX": ("us10y", 0), "DX-Y.NYB": ("dollar", 0), "GC=F": ("gold", 0), "CL=F": ("crude", 0),
           "^N225": ("nikkei", 1), "^HSI": ("hangseng", 1), "^GSPC": ("sp500", 0)},
}
LEVEL_CUES = {"vix", "indiavix", "vix3m"}      # volatility gauges: level vs its own average matters, not only the change

# Extra cues to test (same timing rules). Europe closes after India but before the next India open (lag 0);
# Korea/Australia close before the US open (lag 1).
EXTRA_CUES = {
    "IN": {"^FTSE": ("ftse", 0), "^GDAXI": ("dax", 0), "^DJI": ("dow", 0), "DX-Y.NYB": ("dollar", 0), "^TNX": ("us10y", 0),
           "GC=F": ("gold", 0), "BZ=F": ("brent", 0), "^NSEBANK": ("banknifty", 0)},
    "US": {"^VIX3M": ("vix3m", 0), "HYG": ("hyg", 0), "TLT": ("tlt", 0), "^RUT": ("russell", 0),
           "^KS11": ("kospi", 1), "^AXJO": ("asx", 1)},
}
_EQUITY_CUES = {"sp500", "nasdaq", "dow", "russell", "dax", "ftse", "nikkei", "hangseng", "kospi", "asx"}


@dataclass(frozen=True)
class MLOptions:
    """Experiment knobs. Defaults reproduce the original model exactly."""
    extra: bool = False                 # more cross-market cues + extra features
    window: int | None = None           # rolling training window in days (None = all earlier history)
    deadzone: float = 0.0               # drop training days whose |next move| is in the smallest X share
    models: tuple = ("Logistic", "Boosting", "Forest")
    retrain_every: int = 63
    candles: bool = False               # add candle-shape and candlestick-pattern features
    recency: int | None = None          # sample-weight half-life in days (None = every training day counts equally)
    blend: bool = False                 # learn the ensemble weights on a held-back slice of training days instead of a plain average


# The design that won the pre-registered experiment: chosen on a development period, then confirmed once on a
# holdout period that played no part in the choice (holdout: AUC 0.572 -> 0.586, accuracy 56.1% -> 57.6%).
# Tested and rejected: candles=True (candle shape + 38 candlestick-pattern features). Holdout AUC change: Nifty -0.005,
# S&P -0.0004 (needed >= +0.005 in both markets and both halves), so candlesticks stay out of the deployed model.
DEPLOY_OPTS = MLOptions(extra=True, models=("Logistic", "Boosting-slow", "Forest", "Extra"), retrain_every=63)

# Stronger algorithms tested afterwards with the same protocol (1000 test days, dev half then holdout half, AUC). Selection on the
# dev half picked the 8-model average, but its holdout gain was +0.0026 (Nifty) / +0.0135 (S&P), below the required +0.005 in BOTH markets,
# so the default stays on DEPLOY_OPTS. They are selectable on the prediction page for comparison.
_ALL8 = DEPLOY_OPTS.models + ("LightGBM", "XGBoost", "Neural net", "SVM")
ALGORITHMS: dict[str, tuple[MLOptions, str]] = {
    "Standard (validated default)": (DEPLOY_OPTS, "Logistic + 2 forests + gradient boosting. Holdout AUC: Nifty 0.578, S&P 0.576. Fastest (~30 s)."),
    "Extended boosters": (replace(DEPLOY_OPTS, models=DEPLOY_OPTS.models + ("LightGBM", "XGBoost")),
                          "Adds LightGBM and XGBoost. Holdout AUC: Nifty 0.585, S&P 0.585, but slightly lower on the development half."),
    "Full ensemble (8 models)": (replace(DEPLOY_OPTS, models=_ALL8),
                                 "Adds LightGBM, XGBoost, a neural net and an SVM, then averages. Holdout AUC: Nifty 0.581, S&P 0.590. Slowest (~3 min)."),
    "Recent-weighted": (replace(DEPLOY_OPTS, recency=750),
                        "Same models, but recent days count more (half-life 750 days). Holdout AUC: Nifty 0.583, S&P 0.584; lower on the development half."),
    "Learned blend (8 models)": (replace(DEPLOY_OPTS, models=_ALL8, blend=True),
                                 "Learns how much to trust each of the 8 models on a held-back slice. Holdout AUC: Nifty 0.581; not tested on the S&P 500. Slowest."),
}


def cue_spec(market: str, extra: bool = False) -> dict:
    spec = dict(CUES[market])
    if extra:
        spec.update(EXTRA_CUES[market])
    return spec


def cue_symbols(market: str, extra: bool = False) -> list[str]:
    return list(cue_spec(market, extra))


def candle_features(df: pd.DataFrame) -> pd.DataFrame:
    """Candle shape (body / wick share of the day's range) and how strongly the directional patterns fired. Causal: row t uses days <= t."""
    o, h, l, c = df["Open"], df["High"], df["Low"], df["Close"]
    rng = (h - l).replace(0, np.nan)
    f = pd.DataFrame(index=df.index)
    f["body_ratio"] = ((c - o) / rng).fillna(0.0)
    f["upper_wick"] = ((h - np.maximum(o, c)) / rng).fillna(0.0)
    f["lower_wick"] = ((np.minimum(o, c) - l) / rng).fillna(0.0)
    pats = detect_patterns(df, atr(df, 14), PatternConfig())
    bull = sum(pats[n] * PATTERNS[n][1] for n in BULL_PATTERNS)
    bear = sum(pats[n] * PATTERNS[n][1] for n in BEAR_PATTERNS)
    f["pat_bull"], f["pat_bear"] = bull.astype(float), bear.astype(float)
    f["pat_net_3d"] = (bull - bear).rolling(3, min_periods=1).sum()
    return f


# ----------------------------------------------------------------------------- features
def base_features(df: pd.DataFrame, extra: bool = False, candles: bool = False) -> pd.DataFrame:
    c, o, h, l = df["Close"], df["Open"], df["High"], df["Low"]
    r1 = c.pct_change()
    f = pd.DataFrame(index=df.index)
    for k in (1, 2, 3, 5, 10, 20):
        f[f"ret_{k}"] = c.pct_change(k)
    for w in (5, 10, 20):
        f[f"vol_{w}"] = r1.rolling(w).std()
    f["vol_ratio"] = f["vol_5"] / f["vol_20"]
    f["gap"] = o / c.shift(1) - 1
    f["range"] = (h - l) / c
    f["close_pos"] = ((c - l) / (h - l).replace(0, np.nan)).fillna(0.5)
    f["rsi"] = rsi(c, 14)
    ema12, ema26 = c.ewm(span=12, adjust=False).mean(), c.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    f["macd_hist"] = (macd - macd.ewm(span=9, adjust=False).mean()) / c
    for w in (20, 50, 200):
        f[f"dist_sma{w}"] = c / c.rolling(w).mean() - 1
    mid, sd = c.rolling(20).mean(), c.rolling(20).std()
    f["bb_pos"] = (c - (mid - 2 * sd)) / (4 * sd).replace(0, np.nan)
    f["dist_high_252"] = c / c.rolling(252, min_periods=60).max() - 1
    vol = df["Volume"].replace(0, np.nan)
    f["vol_z"] = ((vol - vol.rolling(21).mean()) / vol.rolling(21).std()).fillna(0) if vol.notna().sum() > 100 else 0.0
    up = (r1 > 0).astype(int)
    streak = up.groupby((up != up.shift()).cumsum()).cumcount() + 1
    f["streak"] = streak * np.where(up == 1, 1, -1)
    f["mon"] = (df.index.dayofweek == 0).astype(int)
    f["fri"] = (df.index.dayofweek == 4).astype(int)
    if extra:
        f["rsi2"] = rsi(c, 2)
        f["vol_pctile"] = r1.rolling(20).std().rolling(252, min_periods=60).rank(pct=True)
        f["up_days_10"] = up.rolling(10).sum()
        f["range_5"] = ((h - l) / c).rolling(5).mean()
        month = pd.Series(df.index.to_period("M"), index=df.index)
        pos = month.groupby(month).cumcount()
        size = month.groupby(month).transform("size")
        f["month_end"] = ((size - pos) <= 2).astype(int)
        f["month_start"] = (pos <= 1).astype(int)
    if candles:
        f = f.join(candle_features(df))
    return f.replace([np.inf, -np.inf], np.nan)


def cue_features(cues: pd.DataFrame, base_index: pd.DatetimeIndex, market: str, extra: bool = False) -> pd.DataFrame:
    """Align cross-market closes to base trading days without look-ahead (see CUES lag rules)."""
    spec = cue_spec(market, extra)
    base = pd.DataFrame({"date": pd.DatetimeIndex(base_index).normalize()}).drop_duplicates().sort_values("date")
    out = pd.DataFrame(index=pd.DatetimeIndex(base_index))
    for sym, (name, lag) in spec.items():
        if sym not in cues.columns:
            continue
        s = cues[sym].dropna()
        if len(s) < 100:
            continue
        feats = pd.DataFrame({"date": s.index.normalize(), f"{name}_ret1": s.pct_change().to_numpy(),
                              f"{name}_ret5": s.pct_change(5).to_numpy()})
        if name in LEVEL_CUES:
            feats[f"{name}_lvl"] = (s / s.rolling(20).mean() - 1).to_numpy()
        feats = feats.dropna().sort_values("date")
        # each cue observation is attached to the latest base day it is legitimately known for
        m = pd.merge_asof(feats, base.rename(columns={"date": "base_date"}), left_on="date", right_on="base_date",
                          direction="backward", allow_exact_matches=(lag == 0))
        m = m.dropna(subset=["base_date"]).drop_duplicates("base_date", keep="last").set_index("base_date").drop(columns="date")
        day = out.index.normalize()
        for c in m.columns:
            out[c] = m[c].reindex(day).to_numpy()
    if extra:
        eq = [c for c in out.columns if c.endswith("_ret1") and c[:-5] in _EQUITY_CUES]
        if eq:
            out["risk_composite"] = out[eq].mean(axis=1, skipna=True)
    return out


def build_dataset(df: pd.DataFrame, cues: pd.DataFrame | None, market: str, extra: bool = False, candles: bool = False) -> pd.DataFrame:
    f = base_features(df, extra, candles)
    if cues is not None and len(cues.columns):
        f = f.join(cue_features(cues, df.index, market, extra))
        if extra and "vix_lvl" in f and "ret_1" in f:
            f["vix_x_ret1"] = f["vix_lvl"] * f["ret_1"]
    f["Next_Return"] = df["Close"].pct_change().shift(-1)
    f["Target"] = (f["Next_Return"] > 0).astype(float).where(f["Next_Return"].notna())
    f["Close"] = df["Close"]
    return f


# ----------------------------------------------------------------------------- models
def make_models(names: tuple = ("Logistic", "Boosting", "Forest")) -> dict:
    from sklearn.ensemble import ExtraTreesClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.svm import SVC

    def lgbm():
        from lightgbm import LGBMClassifier
        return LGBMClassifier(n_estimators=250, learning_rate=0.03, num_leaves=6, max_depth=3, min_child_samples=50, subsample=0.7, subsample_freq=1,
                              colsample_bytree=0.6, reg_lambda=5.0, random_state=7, n_jobs=1, verbose=-1)

    def xgb():
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=250, learning_rate=0.03, max_depth=3, min_child_weight=20, subsample=0.7, colsample_bytree=0.6,
                             reg_lambda=5.0, tree_method="hist", random_state=7, n_jobs=1, verbosity=0)

    pool = {
        "Logistic": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=500)),
        "Boosting": lambda: HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=120, l2_regularization=2.0,
                                                           min_samples_leaf=40, random_state=7),
        "Forest": lambda: RandomForestClassifier(n_estimators=200, max_depth=5, min_samples_leaf=25, max_features="sqrt",
                                                 random_state=7, n_jobs=-1),
        "Extra": lambda: ExtraTreesClassifier(n_estimators=300, max_depth=6, min_samples_leaf=25, max_features="sqrt",
                                              random_state=7, n_jobs=-1),
        "Boosting-slow": lambda: HistGradientBoostingClassifier(max_depth=2, learning_rate=0.03, max_iter=250, l2_regularization=5.0,
                                                                min_samples_leaf=60, random_state=11),
        "LightGBM": lgbm,
        "XGBoost": xgb,
        "Neural net": lambda: make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(24, 12), alpha=1.0, learning_rate_init=0.003, max_iter=400,
                                                                           early_stopping=True, validation_fraction=0.15, n_iter_no_change=15, random_state=7)),
        "SVM": lambda: make_pipeline(StandardScaler(), SVC(C=0.3, kernel="rbf", gamma="scale", probability=True, random_state=7)),
    }
    return {n: pool[n]() for n in names}


def _fit_one(m, A, y, w):
    """Fit with sample weights where the model supports them (pipelines pass them to their last step)."""
    if w is None:
        return m.fit(A, y)
    try:
        if hasattr(m, "steps"):
            return m.fit(A, y, **{f"{m.steps[-1][0]}__sample_weight": w})
        return m.fit(A, y, sample_weight=w)
    except (TypeError, ValueError):
        return m.fit(A, y)


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def _blend_weights(P_val: np.ndarray, y_val: np.ndarray) -> np.ndarray:
    """Non-negative weights (sum 1) for combining models, learned on a validation slice that comes AFTER the models' training data.
    Models whose logit gets a negative coefficient are dropped and the rest refit, so a model is never inverted."""
    k = P_val.shape[1]
    keep = list(range(k))
    X = _logit(P_val)
    while keep:
        coef = LogisticRegression(C=1.0, max_iter=500).fit(X[:, keep], y_val).coef_[0]
        if (coef >= 0).all() and coef.sum() > 0:
            w = np.zeros(k)
            w[keep] = coef / coef.sum()
            return w
        keep = [i for i, c in zip(keep, coef) if c > 0]
    return np.full(k, 1 / k)


def _fit_predict(models: dict, X_tr, y_tr, X_te, ret_tr=None, deadzone: float = 0.0, recency: int | None = None, blend: bool = False,
                 names: tuple | None = None) -> dict[str, np.ndarray]:
    out = {}
    if deadzone > 0 and ret_tr is not None:
        keep = ret_tr.abs() >= ret_tr.abs().quantile(deadzone)   # train on meaningful moves, not coin-flip noise
        X_tr, y_tr = X_tr[keep.to_numpy()], y_tr[keep.to_numpy()]
    med = X_tr.median()
    A, B = X_tr.fillna(med), X_te.fillna(med)
    w = None if not recency else 0.5 ** ((len(A) - 1 - np.arange(len(A))) / recency)     # recent days count more
    y_arr = np.asarray(y_tr)
    for name, m in models.items():
        _fit_one(m, A, y_arr, w)
        out[name] = m.predict_proba(B)[:, list(m.classes_).index(1)]
    if blend and len(models) > 1 and len(A) > 400:
        # learn the blend on the last 20% of training days (models fitted on the days before them, 1-day gap), then use it with the full-fit models
        cut = int(len(A) * 0.8)
        fresh = make_models(tuple(names or models))
        P_val = np.column_stack([_fit_one(fresh[n], A.iloc[:cut - 1], y_arr[:cut - 1], None if w is None else w[:cut - 1]).predict_proba(A.iloc[cut:])[:, 1] for n in models])
        wts = _blend_weights(P_val, y_arr[cut:])
        out["Blend"] = np.column_stack([out[n] for n in models]) @ wts
    return out


@dataclass
class Result:
    test_frame: pd.DataFrame               # Pred / Proba_Up / Target / Next_Return / strategy columns (out-of-sample)
    accuracy: float
    precision: float
    baseline_accuracy: float
    auc: float
    brier: float
    brier_base: float
    next_signal: int
    next_confidence: float
    n_train: int
    n_test: int
    feature_importance: pd.Series
    per_model: pd.DataFrame
    thresholds: pd.DataFrame
    features_used: list[str]
    cue_count: int
    notes: list[str] = field(default_factory=list)
    cv_accuracy: float = float("nan")
    trained_at: str = ""
    train_seconds: float = 0.0
    options: "MLOptions | None" = None
    data_range: tuple = ()
    n_features: int = 0
    n_refits: int = 0


def _sharpe(r: pd.Series) -> float:
    return float(np.sqrt(252) * r.mean() / r.std()) if r.std() > 0 else 0.0


def run_walk_forward(raw: pd.DataFrame, cues: pd.DataFrame | None, market: str, test_days: int = 750,
                     cost_bps: float = 10.0, use_cues: bool = True, min_train: int = 750,
                     opts: MLOptions = MLOptions(), progress=None) -> Result:
    """Walk-forward train + evaluate. `progress(done, total, message)` is called after each refit (for the UI)."""
    import time
    t_start = time.time()
    data = build_dataset(raw, cues if use_cues else None, market, opts.extra, opts.candles)
    feat_cols = [c for c in data.columns if c not in ("Next_Return", "Target", "Close")]
    data = data.dropna(subset=["ret_20", "dist_sma200", "vol_20"])
    labeled = data.dropna(subset=["Target"])
    if len(labeled) < min_train + 200:
        raise ValueError(f"Need at least {min_train + 200} trading days of history; got {len(labeled)}. Choose a longer range.")
    test_days = min(test_days, len(labeled) - min_train)
    start = len(labeled) - test_days
    X, y, rets = labeled[feat_cols], labeled["Target"].astype(int), labeled["Next_Return"]

    probs = {k: [] for k in (*opts.models, *(("Blend",) if opts.blend and len(opts.models) > 1 else ()))}
    idx = []
    starts = list(range(start, len(labeled), opts.retrain_every))
    for n, i in enumerate(starts, 1):
        j = min(i + opts.retrain_every, len(labeled))
        lo = 0 if opts.window is None else max(0, i - 1 - opts.window)
        tr = slice(lo, i - 1)                             # 1-row gap: label of row i-1 resolves on day i
        p = _fit_predict(make_models(opts.models), X.iloc[tr], y.iloc[tr], X.iloc[i:j], rets.iloc[tr], opts.deadzone, opts.recency, opts.blend, opts.models)
        for k, v in p.items():
            probs[k].append(v)
        idx.extend(labeled.index[i:j])
        if progress:
            progress(n, len(starts) + 1, f"Trained on data up to {labeled.index[i - 1]:%b %Y} and tested on the next {j - i} days")
    P = pd.DataFrame({k: np.concatenate(v) for k, v in probs.items()}, index=idx)
    p_ens = P["Blend"] if "Blend" in P else P.mean(axis=1)

    test = labeled.loc[idx].copy()
    yt = test["Target"].astype(int)
    test["Proba_Up"] = p_ens
    test["Pred"] = (p_ens >= 0.5).astype(int)
    turnover = test["Pred"].diff().abs().fillna(test["Pred"].iloc[0])
    test["Strategy_Return"] = test["Pred"] * test["Next_Return"] - turnover * cost_bps / 10_000
    test["Strategy_Cum"] = (1 + test["Strategy_Return"]).cumprod() - 1
    test["BuyHold_Cum"] = (1 + test["Next_Return"]).cumprod() - 1

    prior_up = float(y.iloc[:start].mean())
    majority = int(prior_up >= 0.5)
    baseline = float((yt == majority).mean())
    rows = []
    for name in list(P.columns) + ["Ensemble"]:
        pr = p_ens if name == "Ensemble" else P[name]
        rows.append({"Model": name, "Accuracy %": accuracy_score(yt, (pr >= 0.5).astype(int)) * 100,
                     "AUC": roc_auc_score(yt, pr), "Brier": brier_score_loss(yt, pr)})
    per_model = pd.DataFrame(rows).round({"Accuracy %": 1, "AUC": 3, "Brier": 4})

    conf = np.maximum(p_ens, 1 - p_ens)
    right = ((p_ens >= 0.5).astype(int) == yt)
    trows = []
    for th in (0.50, 0.53, 0.55, 0.57, 0.60, 0.65):
        m = conf >= th
        trows.append({"Confidence ≥": th, "Calls": int(m.sum()), "Coverage %": round(m.mean() * 100, 1),
                      "Correct": int(right[m].sum()), "Accuracy %": round(right[m].mean() * 100, 1) if m.sum() else float("nan")})
    thresholds = pd.DataFrame(trows)

    # live signal: fit on everything labelled, score the newest row (target unknown)
    notes = []
    last = data.iloc[[-1]][feat_cols]
    if last.isna().any(axis=1).iloc[0]:
        miss = [c for c in feat_cols if pd.isna(last[c].iloc[0])]
        cue_miss = [c for c in miss if "_ret" in c or "_lvl" in c]
        if cue_miss:
            notes.append(f"Latest global cues not published yet for {len(cue_miss)} inputs (e.g. {cue_miss[0]}); neutral values used. "
                         "Run after the overseas markets close for the full signal.")
    if progress:
        progress(len(starts) + 1, len(starts) + 1, "Fitting the final model on all history for tomorrow's call")
    final = make_models(opts.models)
    lo = 0 if opts.window is None else max(0, len(labeled) - opts.window)
    pf = _fit_predict(final, X.iloc[lo:], y.iloc[lo:], last, rets.iloc[lo:], opts.deadzone, opts.recency, opts.blend, opts.models)
    p_up = float(pf["Blend"][0]) if "Blend" in pf else float(np.mean([v[0] for v in pf.values()]))
    tree = next((final[n] for n in ("Forest", "Extra") if n in final), None)
    imp = pd.Series(tree.feature_importances_ if tree is not None else np.zeros(len(feat_cols)), index=feat_cols).sort_values()

    return Result(
        test_frame=test, accuracy=float(accuracy_score(yt, test["Pred"])), precision=float(((test["Pred"] == 1) & (yt == 1)).sum() / max((test["Pred"] == 1).sum(), 1)),
        baseline_accuracy=baseline, auc=float(roc_auc_score(yt, p_ens)), brier=float(brier_score_loss(yt, p_ens)),
        brier_base=float(brier_score_loss(yt, np.full(len(yt), prior_up))), next_signal=int(p_up >= 0.5),
        next_confidence=p_up if p_up >= 0.5 else 1 - p_up, n_train=start, n_test=len(test), feature_importance=imp,
        per_model=per_model, thresholds=thresholds, features_used=feat_cols,
        cue_count=len([c for c in feat_cols if "_ret" in c or "_lvl" in c or c == "risk_composite"]), notes=notes,
        trained_at=pd.Timestamp.now().strftime("%d %b %Y %H:%M"), train_seconds=round(time.time() - t_start, 1), options=opts,
        data_range=(labeled.index[0], labeled.index[-1]), n_features=len(feat_cols), n_refits=len(starts) + 1)


# ----------------------------------------------------------------------------- saved models
def model_path(market: str, ticker: str, period: str, test_days: int, signature: str):
    from pathlib import Path

    safe = "".join(ch if ch.isalnum() else "_" for ch in ticker)
    d = Path("models")
    d.mkdir(exist_ok=True)
    return d / f"{market}_{safe}_{period}_{test_days}_{signature}.pkl"


def save_result(res: "Result", path) -> None:
    import pickle

    with open(path, "wb") as f:
        pickle.dump(res, f)


def load_result(path) -> "Result":
    import pickle

    with open(path, "rb") as f:
        return pickle.load(f)


def data_signature(raw: pd.DataFrame, cues: pd.DataFrame | None, opts: "MLOptions") -> str:
    """Changes whenever a new trading day (or cue day) arrives or the model design changes -> triggers retraining."""
    import hashlib

    last_cue = max((cues[c].dropna().index[-1] for c in cues.columns if cues[c].notna().any()), default=raw.index[-1]) if cues is not None else raw.index[-1]
    design = hashlib.md5(repr(opts).encode()).hexdigest()[:6]
    return f"{raw.index[-1]:%Y%m%d}_{last_cue:%Y%m%d}_{design}"


def log_loss_safe(y, p):
    return float(log_loss(y, np.clip(p, 1e-6, 1 - 1e-6)))


# Series that trade in the same session as the base market (their 'today' bar may still be forming).
_OWN_SESSION = {"IN": {"^INDIAVIX", "^NSEI", "^NSEBANK"},
                "US": {"^VIX", "^TNX", "DX-Y.NYB", "GC=F", "CL=F", "^GSPC", "^VIX3M", "HYG", "TLT", "^RUT"}}


def drop_partial_today(raw: pd.DataFrame, cues: pd.DataFrame | None, market: str, tz: str, close: tuple[int, int]):
    """Remove still-forming daily bars so an unfinished session is never treated as a completed day."""
    from datetime import datetime
    from zoneinfo import ZoneInfo

    now = datetime.now(ZoneInfo(tz))
    session_done = (now.hour, now.minute) >= (close[0] + (close[1] + 30) // 60, (close[1] + 30) % 60)
    today = pd.Timestamp(now.date())
    if session_done or now.weekday() >= 5:
        return raw, cues
    if len(raw) and raw.index[-1].normalize() == today:
        raw = raw.iloc[:-1]
    if cues is not None:
        cues = cues.copy()
        for sym in _OWN_SESSION.get(market, ()):
            if sym in cues.columns:
                s = cues[sym].dropna()
                if len(s) and s.index[-1].normalize() == today:
                    cues.loc[s.index[-1], sym] = np.nan
    return raw, cues


def skill_verdict(res: "Result") -> tuple[str, str]:
    """('good' | 'weak' | 'none', explanation) based on out-of-sample ranking skill (AUC), not on luck-prone accuracy."""
    if res.auc >= 0.56:
        return "good", f"Out-of-sample AUC {res.auc:.3f}: the model ranks up-days above down-days noticeably better than chance (0.500)."
    if res.auc >= 0.53:
        return "weak", f"Out-of-sample AUC {res.auc:.3f}: only a slight edge over chance (0.500). Treat any call with caution."
    return "none", f"Out-of-sample AUC {res.auc:.3f}: no better than chance (0.500). The model has NOT shown it can predict this symbol."
