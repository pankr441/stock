"""Model training, leak-free evaluation and backtesting."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score
from sklearn.model_selection import TimeSeriesSplit

from features import FEATURE_COLS

TRADING_DAYS = 252


def make_model() -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=300,
        max_depth=5,
        min_samples_leaf=10,   # heavy regularisation: daily returns are very noisy
        random_state=42,
        n_jobs=-1,
    )


@dataclass
class Result:
    accuracy: float
    precision: float
    baseline_accuracy: float   # accuracy of always predicting the majority class in the train set
    cv_accuracy: float         # mean TimeSeriesSplit accuracy on the training window only
    test_frame: pd.DataFrame   # out-of-sample rows with Pred / Proba / strategy returns
    next_signal: int           # 1 = UP, 0 = DOWN for the next trading day
    next_confidence: float     # probability of the predicted class
    n_train: int
    n_test: int
    feature_importance: pd.Series


def _sharpe(r: pd.Series) -> float:
    return float(np.sqrt(TRADING_DAYS) * r.mean() / r.std()) if r.std() > 0 else 0.0


def run_pipeline(data: pd.DataFrame, test_size: float = 0.2, cost_bps: float = 10.0) -> Result:
    """
    data: output of features.build_dataset (last row has no Target yet).

    Leakage controls:
      * strict chronological split (no shuffling),
      * a 1-row gap between train and test, because the label of the last train row
        (close[t+1] vs close[t]) would otherwise be the first test day's move,
      * features use only information up to day t, label is day t+1,
      * the model that scores the test set never sees test rows.
    """
    labeled = data.dropna(subset=["Target"])
    if len(labeled) < 100:
        raise ValueError("Not enough history after indicator warm-up. Choose a longer timeframe.")

    split = int(len(labeled) * (1 - test_size))
    train = labeled.iloc[:split - 1]          # 1-row gap
    test = labeled.iloc[split:]
    X_tr, y_tr = train[FEATURE_COLS], train["Target"].astype(int)
    X_te, y_te = test[FEATURE_COLS], test["Target"].astype(int)

    # Walk-forward cross-validation inside the training window (sanity check on stability)
    cv_scores = []
    for tr_idx, va_idx in TimeSeriesSplit(n_splits=5, gap=1).split(X_tr):
        m = make_model().fit(X_tr.iloc[tr_idx], y_tr.iloc[tr_idx])
        cv_scores.append(accuracy_score(y_tr.iloc[va_idx], m.predict(X_tr.iloc[va_idx])))

    model = make_model().fit(X_tr, y_tr)
    proba_up = model.predict_proba(X_te)[:, list(model.classes_).index(1)]
    pred = (proba_up >= 0.5).astype(int)

    tf = test.copy()
    tf["Pred"] = pred
    tf["Proba_Up"] = proba_up
    # Signal at close of day t is held over day t+1: long when UP, in cash when DOWN.
    # Cost is charged whenever the position changes.
    turnover = tf["Pred"].diff().abs().fillna(tf["Pred"].iloc[0])
    tf["Strategy_Return"] = tf["Pred"] * tf["Next_Return"] - turnover * cost_bps / 10_000
    tf["Strategy_Cum"] = (1 + tf["Strategy_Return"]).cumprod() - 1
    tf["BuyHold_Cum"] = (1 + tf["Next_Return"]).cumprod() - 1

    majority = int(y_tr.mean() >= 0.5)
    baseline = float((y_te == majority).mean())

    # Live signal: refit on every labelled row, then score the newest day (target unknown).
    final = make_model().fit(labeled[FEATURE_COLS], labeled["Target"].astype(int))
    p_up = float(final.predict_proba(data[FEATURE_COLS].iloc[[-1]])[0, list(final.classes_).index(1)])
    signal = int(p_up >= 0.5)

    return Result(
        accuracy=float(accuracy_score(y_te, pred)),
        precision=float(precision_score(y_te, pred, zero_division=0)),
        baseline_accuracy=baseline,
        cv_accuracy=float(np.mean(cv_scores)),
        test_frame=tf,
        next_signal=signal,
        next_confidence=p_up if signal else 1 - p_up,
        n_train=len(train),
        n_test=len(test),
        feature_importance=pd.Series(model.feature_importances_, index=FEATURE_COLS).sort_values(),
    )


def backtest_summary(tf: pd.DataFrame) -> dict:
    return {
        "strategy_return": float(tf["Strategy_Cum"].iloc[-1]),
        "buyhold_return": float(tf["BuyHold_Cum"].iloc[-1]),
        "strategy_sharpe": _sharpe(tf["Strategy_Return"]),
        "buyhold_sharpe": _sharpe(tf["Next_Return"]),
        "days_in_market": float(tf["Pred"].mean()),
    }
