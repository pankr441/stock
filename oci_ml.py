"""Machine learning on stored option-chain snapshots: P(NIFTY higher) over the next 5 / 15 / 30 minutes.

Leakage control
* Every feature of a snapshot uses only snapshots at or before it (backward as-of look-ups, same trading day).
* Labels look forward; rows are split CHRONOLOGICALLY into train / calibration / test, and rows whose label window reaches into the next
  segment are dropped (an embargo of one horizon), so no label peeks across a boundary.
* The test segment is never used to choose or calibrate anything.

Honesty
* Raw model scores are calibrated (Platt scaling) on a separate, later segment. A probability is shown to the user ONLY when the calibrated
  predictions are reliable on the untouched test segment (enough rows, low calibration error, better than the base rate, some ranking skill).
"""
import json
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from oci_config import MlRules
from oci_store import OciStore

MODEL_DIR = Path(__file__).parent / "models"
LOOKBACKS = (5, 15)
SESSION_OPEN_MIN = 9 * 60 + 15
FEATURES = (["pcr_oi", "pcr_band", "pcr_vol_band", "ce_oi_chg_pct", "pe_oi_chg_pct", "atm_iv", "iv_skew", "straddle_pct", "dte",
             "rsi", "vwap_gap_pct", "ema_fast_gap_pct", "ema_slow_gap_pct", "ema_spread_pct", "atr_pct", "pat_edge", "candles", "structure", "minutes_since_open"]
            + [f"{n}_{lb}m" for lb in LOOKBACKS for n in ("spot_ret", "d_pcr", "d_ce_oi", "d_pe_oi", "d_iv", "vol_burst")])


# ----------------------------------------------------------------------------- features
def _band_aggregates(meta: pd.DataFrame, strikes: pd.DataFrame, band_strikes: int) -> pd.DataFrame:
    s = strikes.merge(meta[["id", "atm", "step"]], left_on="snapshot_id", right_on="id")
    dist = (s["strike"] - s["atm"]).abs()
    cols = ["ce_oi", "pe_oi", "ce_oi_chg", "pe_oi_chg", "ce_vol", "pe_vol"]
    agg = s[dist <= band_strikes * s["step"] + 1e-6].groupby("snapshot_id")[cols].sum(min_count=1)
    atm = s[dist < 1e-6].drop_duplicates("snapshot_id").set_index("snapshot_id")
    agg["atm_iv"] = atm[["ce_iv", "pe_iv"]].mean(axis=1)
    agg["iv_skew"] = atm["pe_iv"] - atm["ce_iv"]
    agg["straddle"] = atm["ce_ltp"] + atm["pe_ltp"]
    return agg


def build_features(meta: pd.DataFrame, strikes: pd.DataFrame, band_strikes: int = 8) -> pd.DataFrame:
    """One feature row per snapshot (index = snapshot id), time-ordered. Uses only the past of each snapshot."""
    meta = meta.sort_values("ts").reset_index(drop=True)
    agg = _band_aggregates(meta, strikes, band_strikes)
    df = meta.set_index("id").join(agg)
    tech = pd.DataFrame([json.loads(t) if isinstance(t, str) else {} for t in df["tech"]], index=df.index)
    for c in ("close", "vwap", "ema_fast", "ema_slow", "rsi", "atr", "pat_bull", "pat_bear", "candles", "structure"):
        if c not in tech:
            tech[c] = np.nan
    f = pd.DataFrame(index=df.index)
    f["ts"], f["spot"], f["expiry"] = df["ts"], df["spot"], df["expiry"]
    f["pcr_oi"] = df["pcr_oi"]
    f["pcr_band"] = df["pe_oi"] / df["ce_oi"].replace(0, np.nan)
    f["pcr_vol_band"] = df["pe_vol"] / df["ce_vol"].replace(0, np.nan)
    f["ce_oi_chg_pct"] = df["ce_oi_chg"] / df["ce_oi"].replace(0, np.nan) * 100
    f["pe_oi_chg_pct"] = df["pe_oi_chg"] / df["pe_oi"].replace(0, np.nan) * 100
    f["atm_iv"], f["iv_skew"] = df["atm_iv"], df["iv_skew"]
    f["straddle_pct"] = df["straddle"] / df["spot"] * 100
    f["dte"] = (pd.to_datetime(df["expiry"]) - df["ts"].dt.normalize()).dt.days
    f["rsi"] = tech["rsi"]
    f["vwap_gap_pct"] = (tech["close"] - tech["vwap"]) / tech["close"] * 100
    f["ema_fast_gap_pct"] = (tech["close"] - tech["ema_fast"]) / tech["close"] * 100
    f["ema_slow_gap_pct"] = (tech["close"] - tech["ema_slow"]) / tech["close"] * 100
    f["ema_spread_pct"] = (tech["ema_fast"] - tech["ema_slow"]) / tech["close"] * 100
    f["atr_pct"] = tech["atr"] / tech["close"] * 100
    f["pat_edge"], f["candles"], f["structure"] = tech["pat_bull"] - tech["pat_bear"], tech["candles"], tech["structure"]
    f["minutes_since_open"] = df["ts"].dt.hour * 60 + df["ts"].dt.minute - SESSION_OPEN_MIN
    base = pd.DataFrame({"ts": f["ts"], "spot": f["spot"], "pcr": f["pcr_oi"], "ce_oi": df["ce_oi"], "pe_oi": df["pe_oi"], "iv": f["atm_iv"],
                         "vol": df["ce_vol"] + df["pe_vol"]}).reset_index(names="id")
    for lb in LOOKBACKS:
        past = base.drop(columns="id").rename(columns={c: f"{c}_p" for c in base.columns if c not in ("id", "ts")})
        past["ts_p"] = base["ts"].to_numpy()
        past["ts"] = base["ts"] + pd.Timedelta(minutes=lb)          # the value at t - lb becomes available at t
        m = pd.merge_asof(base[["id", "ts"]], past, on="ts", direction="backward", tolerance=pd.Timedelta(minutes=lb * 0.6)).set_index("id")
        cur = base.set_index("id")
        ok = (m["ts_p"].dt.normalize() == m["ts"].dt.normalize()) & m["spot_p"].notna()
        f[f"spot_ret_{lb}m"] = ((cur["spot"] / m["spot_p"] - 1) * 100).where(ok)
        f[f"d_pcr_{lb}m"] = (cur["pcr"] - m["pcr_p"]).where(ok)
        f[f"d_ce_oi_{lb}m"] = ((cur["ce_oi"] / m["ce_oi_p"].replace(0, np.nan) - 1) * 100).where(ok)
        f[f"d_pe_oi_{lb}m"] = ((cur["pe_oi"] / m["pe_oi_p"].replace(0, np.nan) - 1) * 100).where(ok)
        f[f"d_iv_{lb}m"] = (cur["iv"] - m["iv_p"]).where(ok)
        f[f"vol_burst_{lb}m"] = ((cur["vol"] - m["vol_p"]) / cur["vol"].replace(0, np.nan)).where(ok)   # share of today's volume traded in the window
    return f.replace([np.inf, -np.inf], np.nan)


def add_labels(f: pd.DataFrame, horizons: tuple, tolerance_frac: float) -> pd.DataFrame:
    """Future spot move per horizon, taken from the first snapshot at or after t + horizon on the same day (None when there is none)."""
    out = f.copy()
    base = f[["ts", "spot"]].reset_index(names="id").sort_values("ts")
    for h in horizons:
        fut = base[["ts", "spot"]].rename(columns={"spot": "spot_f", "ts": "ts_f"})
        fut["ts"] = fut["ts_f"] - pd.Timedelta(minutes=h)            # matched to the earlier snapshot whose t + h this is
        m = pd.merge_asof(base[["id", "ts"]], fut, on="ts", direction="forward", tolerance=pd.Timedelta(minutes=h * tolerance_frac)).set_index("id")
        ok = m["ts_f"].notna() & (m["ts_f"].dt.normalize() == m["ts"].dt.normalize())
        out[f"ret_{h}m"] = ((m["spot_f"] / out["spot"] - 1) * 100).where(ok)
        out[f"t_exit_{h}m"] = m["ts_f"].where(ok)
    return out


# ----------------------------------------------------------------------------- calibration
class PlattCalibrator:
    """Maps a raw probability to a calibrated one with a logistic fit on logit(p)."""

    def __init__(self):
        self.lr = LogisticRegression()

    @staticmethod
    def _logit(p):
        p = np.clip(np.asarray(p, dtype=float), 1e-4, 1 - 1e-4)
        return np.log(p / (1 - p)).reshape(-1, 1)

    def fit(self, p, y):
        self.lr.fit(self._logit(p), y)
        return self

    def predict(self, p):
        return self.lr.predict_proba(self._logit(p))[:, 1]


@dataclass
class UpModel:
    horizon: int
    estimator: object
    calibrator: PlattCalibrator | None
    features: list
    kind: str

    def raw(self, X: pd.DataFrame) -> np.ndarray:
        return self.estimator.predict_proba(X[self.features])[:, 1]

    def predict_up(self, X: pd.DataFrame) -> np.ndarray:
        """Calibrated P(up)."""
        p = self.raw(X)
        return self.calibrator.predict(p) if self.calibrator is not None else p


def ece_and_table(p: np.ndarray, y: np.ndarray, bins: int = 10) -> tuple[float, pd.DataFrame]:
    """Expected calibration error and the reliability table (mean predicted vs observed frequency per probability bin)."""
    idx = np.minimum((p * bins).astype(int), bins - 1)
    rows, ece = [], 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            rows.append({"bin": f"{b / bins:.1f}-{(b + 1) / bins:.1f}", "n": int(m.sum()), "predicted": float(p[m].mean()), "observed": float(y[m].mean())})
            ece += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(ece), pd.DataFrame(rows)


@dataclass
class HorizonResult:
    horizon: int
    model: UpModel | None
    metrics: dict
    reliability: pd.DataFrame
    test_index: list = field(default_factory=list)
    test_prob: np.ndarray | None = None
    message: str = ""

    @property
    def probability_ok(self) -> bool:
        return bool(self.metrics.get("probability_ok"))


def _candidates(rs: int) -> dict:
    return {"Logistic regression": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=500)),
            "Gradient boosting": HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=150, l2_regularization=1.0, random_state=rs)}


def split_chronological(d: pd.DataFrame, h: int, ml: MlRules) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """train / calibration / test in time order, dropping rows whose label window reaches into the next segment (embargo)."""
    d = d.sort_values("ts")
    n = len(d)
    i1, i2 = int(n * ml.train_frac), int(n * (ml.train_frac + ml.calib_frac))
    train, cal, test = d.iloc[:i1], d.iloc[i1:i2], d.iloc[i2:]
    if len(cal):
        train = train[train[f"t_exit_{h}m"] <= cal["ts"].iloc[0]]
    if len(test):
        cal = cal[cal[f"t_exit_{h}m"] <= test["ts"].iloc[0]]
    return train, cal, test


def train_horizon(data: pd.DataFrame, h: int, ml: MlRules) -> HorizonResult:
    """Train, calibrate and honestly evaluate the model for one horizon."""
    d = data[data[f"ret_{h}m"].notna()]
    d = d[d[f"ret_{h}m"].abs() >= ml.min_move_pct]
    d = d[d[FEATURES].notna().any(axis=1)]
    if len(d) < ml.min_snapshots:
        return HorizonResult(h, None, {"rows": len(d)}, pd.DataFrame(), message=f"Only {len(d)} labelled snapshots; at least {ml.min_snapshots} are needed")
    train, cal, test = split_chronological(d, h, ml)
    y = lambda x: (x[f"ret_{h}m"] > 0).astype(int).to_numpy()
    ytr, yca, yte = y(train), y(cal), y(test)
    if min(len(train), len(cal), len(test)) < 30 or len(set(ytr)) < 2 or len(set(yca)) < 2 or len(set(yte)) < 2:
        return HorizonResult(h, None, {"rows": len(d)}, pd.DataFrame(), message="A segment is too small or has only one outcome; collect more history")

    best, best_ll, best_name = None, np.inf, ""
    for name, est in _candidates(ml.random_state).items():
        est.fit(train[FEATURES], ytr)
        ll = log_loss(yca, np.clip(est.predict_proba(cal[FEATURES])[:, 1], 1e-4, 1 - 1e-4), labels=[0, 1])
        if ll < best_ll:
            best, best_ll, best_name = est, ll, name
    cal_fn = PlattCalibrator().fit(best.predict_proba(cal[FEATURES])[:, 1], yca)
    model = UpModel(h, best, cal_fn, list(FEATURES), best_name)

    p_raw = best.predict_proba(test[FEATURES])[:, 1]
    p = model.predict_up(test)
    base_rate = float(ytr.mean())
    ece, table = ece_and_table(p, yte)
    ece_raw, _ = ece_and_table(p_raw, yte)
    auc = float(roc_auc_score(yte, p))
    metrics = {"rows": len(d), "train": len(train), "calibration": len(cal), "test": len(test), "model": best_name,
               "train_from": str(train["ts"].iloc[0]), "test_from": str(test["ts"].iloc[0]), "test_to": str(test["ts"].iloc[-1]),
               "base_rate_up": float(yte.mean()), "accuracy": float(((p >= 0.5) == yte).mean()), "majority_accuracy": float(max(yte.mean(), 1 - yte.mean())),
               "auc": auc, "brier": float(brier_score_loss(yte, p)), "brier_baseline": float(brier_score_loss(yte, np.full(len(yte), base_rate))),
               "log_loss": float(log_loss(yte, np.clip(p, 1e-4, 1 - 1e-4), labels=[0, 1])), "ece": ece, "ece_uncalibrated": ece_raw}
    reasons = []
    if len(test) < ml.min_test_rows:
        reasons.append(f"only {len(test)} test rows (need {ml.min_test_rows})")
    if ece > ml.max_ece:
        reasons.append(f"calibration error {ece:.3f} above {ml.max_ece:g}")
    if auc < ml.min_auc:
        reasons.append(f"ranking skill AUC {auc:.3f} below {ml.min_auc:g}")
    if metrics["brier"] >= metrics["brier_baseline"]:
        reasons.append("no better than always predicting the base rate")
    metrics["probability_ok"] = not reasons
    metrics["not_ok_reasons"] = reasons
    return HorizonResult(h, model, metrics, table, list(test.index), p, "")


def train_all(store: OciStore, ml: MlRules, band_strikes: int = 8, save: bool = True) -> tuple[dict, pd.DataFrame]:
    """Build the dataset from the store and train every horizon. Returns ({horizon: HorizonResult}, labelled dataset)."""
    meta = store.snapshots()
    if len(meta) < ml.min_snapshots:
        return {h: HorizonResult(h, None, {"rows": len(meta)}, pd.DataFrame(), message=f"Only {len(meta)} snapshots stored; at least {ml.min_snapshots} are needed")
                for h in ml.horizons_min}, pd.DataFrame()
    data = add_labels(build_features(meta, store.strikes_bulk(meta["id"].tolist()), band_strikes), ml.horizons_min, ml.label_tolerance_frac)
    results = {h: train_horizon(data, h, ml) for h in ml.horizons_min}
    if save:
        MODEL_DIR.mkdir(exist_ok=True)
        for h, r in results.items():
            if r.model is not None:
                joblib.dump({"model": r.model, "metrics": r.metrics, "trained_at": datetime.now().isoformat(timespec="seconds")}, MODEL_DIR / f"oci_ml_{h}m.joblib")
    return results, data


def load_models(horizons: tuple) -> dict:
    """Previously trained models: {horizon: {"model", "metrics", "trained_at"}}."""
    out = {}
    for h in horizons:
        p = MODEL_DIR / f"oci_ml_{h}m.joblib"
        if p.exists():
            try:
                out[h] = joblib.load(p)
            except Exception:
                continue
    return out


def latest_features(store: OciStore, now: datetime, band_strikes: int = 8) -> pd.DataFrame | None:
    """Feature row for the newest stored snapshot (built from the last 40 minutes only)."""
    meta = store.snapshots(since=now - timedelta(minutes=40))
    if meta.empty:
        return None
    f = build_features(meta, store.strikes_bulk(meta["id"].tolist()), band_strikes)
    return f.iloc[[-1]] if len(f) else None
