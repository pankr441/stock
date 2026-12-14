"""Orchestration of Option Chain Intelligence: refresh the chain on a schedule, record snapshots, evaluate signals, de-duplicate them,
and drive the paper trader. One instance per server process; the Streamlit page and the optional background recorder both call `step()`.

`step()` is cheap to call: it fetches only when the refresh interval has passed (so many reruns or tabs cost one API round-trip),
and re-evaluates only when the data or the settings changed.
"""
import logging
import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timedelta

import pandas as pd

from config import AppConfig
from data_provider import DataUnavailable, market_open, now_local
from oci_analysis import ChainAnalysis
from oci_config import OciConfig
from oci_data import Capture, ExpiryCache, TechCapture, data_block, fetch_capture, fetch_tech, years_to_expiry
from oci_signals import Context, Signal, evaluate
from oci_store import OciStore
from oci_trader import OciTrader

log = logging.getLogger("oci")
UNDERLYING = "NIFTY"


@dataclass
class Result:
    capture: Capture
    tech: TechCapture | None
    signal: Signal
    analysis: ChainAnalysis
    block: str                  # why trading on this data is blocked ('' = data is reliable)
    is_new: bool                # first time this signal was issued
    note: str                   # e.g. "same direction already issued 4 min ago"
    evaluated_at: datetime


class OciService:
    def __init__(self, store: OciStore | None = None, trader: OciTrader | None = None):
        self.store = store or OciStore()
        self._trader = trader
        self._lock = threading.RLock()
        self._fetch_lock = threading.Lock()
        self.client = None
        self.app_cfg: AppConfig | None = None
        self.pref = "auto"
        self.cfg = OciConfig()
        self.capture: Capture | None = None
        self.tech: TechCapture | None = None
        self.expiries = ExpiryCache()
        self.history: deque = deque(maxlen=2000)           # (ts, spot, chain) of recent captures, for look-backs
        self.error = ""
        self._seq = 0
        self._last_try = 0.0
        self._tech_at = 0.0
        self._expiry_index = None
        self._cache: tuple | None = None                   # (key, Result)
        self._last_issued: dict[str, datetime] = {}
        self._bias_log: dict[str, tuple[float, float]] = {}
        self._warmed = False
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()

    # ------------------------------------------------------------------ setup
    def configure(self, client, app_cfg: AppConfig, pref: str = "auto") -> None:
        with self._lock:
            if client is not self.client or (self.app_cfg is not None and app_cfg.data != self.app_cfg.data):
                self._last_try = 0.0                       # a new session or instrument: fetch straight away
            self.client, self.app_cfg, self.pref = client, app_cfg, pref

    @property
    def trader(self) -> OciTrader:
        if self._trader is None:
            self._trader = OciTrader(self.app_cfg.costs, self.cfg.risk.capital, self.cfg.execution, self.now)
        return self._trader

    def now(self) -> datetime:
        return now_local(self.app_cfg.data)

    # ------------------------------------------------------------------ fetching
    def _warm(self) -> None:
        """After a restart: reload the last few minutes of snapshots (so the change in PCR and momentum work at once) and the last issued signals."""
        self._warmed = True
        try:
            meta = self.store.snapshots(since=self.now() - timedelta(minutes=self.cfg.data.history_lookback_min + 10), underlying=UNDERLYING)
            for _, r in meta.iterrows():
                self.history.append((r["ts"].to_pydatetime(), float(r["spot"]), self.store.chain(int(r["id"]))))
            for s in reversed(self.store.signals(limit=10)):
                self._last_issued[s.get("direction") or ""] = datetime.fromisoformat(s["ts"])
        except Exception:
            log.exception("could not warm up the history")

    def _due(self, cfg: OciConfig, force: bool) -> bool:
        if force or self.capture is None or self._expiry_index != cfg.expiry_index:
            return True
        age = time.monotonic() - self._last_try
        if not market_open(self.app_cfg.data, self.now()):
            return age >= 600                                # nothing changes while the market is closed
        return age >= cfg.data.refresh_seconds

    def _fetch(self, cfg: OciConfig) -> None:
        self._last_try = time.monotonic()
        app = self.app_cfg
        if self.tech is None or time.monotonic() - self._tech_at >= cfg.data.candle_refresh_seconds:
            self._tech_at = time.monotonic()
            self.tech = fetch_tech(self.client, app, cfg, self.pref)
        try:
            cap = fetch_capture(self.client, app, cfg, self._seq + 1, self.expiries.get(self.client, app))
        except DataUnavailable as exc:
            self.error = str(exc)
            log.warning("option chain unavailable: %s", exc)
            return
        except Exception as exc:
            self.error = f"{exc.__class__.__name__}: {str(exc)[:200]}"
            log.exception("option chain fetch failed")
            return
        self.error = ""
        self._seq += 1
        self._expiry_index = cfg.expiry_index
        with self._lock:
            self.capture = cap
            self.history.append((cap.ts, cap.spot, cap.chain))
        self.trader.update_quotes(cap.chain, cap.expiry.strftime("%d%b%y").upper())
        now = self.now()
        if not market_open(app.data, now):
            return
        if (not cap.delayed or cfg.data.allow_delayed_data) and not cap.problems:      # only clean, live data goes into the history
            try:
                self.store.add_snapshot(cap.ts, UNDERLYING, cap.expiry, cap.spot, cap.chain,
                                        {"atm": cap.atm, "step": cap.step, "pcr_oi": cap.pcr_oi, "max_pain": cap.max_pain, "source": cap.source, "delayed": cap.delayed},
                                        self.tech.tech.to_dict() if self.tech and self.tech.tech else None)
            except Exception:
                log.exception("could not store the snapshot")
        self.trader.manage(cfg.risk, now, (now - cap.ts).total_seconds() <= cfg.data.max_data_age_s)

    # ------------------------------------------------------------------ evaluation
    def _previous(self, cap: Capture, lookback_min: int):
        target = cap.ts - timedelta(minutes=lookback_min)
        best = None
        for item in self.history:
            if item[0] <= target and item[0].date() == cap.ts.date():
                best = item
        return best

    def _dedupe(self, sig: Signal, cfg: OciConfig, now: datetime) -> tuple[bool, str]:
        """(is_new, note). A signal is new only once per candle/strike/direction, and a direction is not re-issued inside the cooldown."""
        last = self._last_issued.get(sig.direction)
        if last and (now - last) < timedelta(minutes=cfg.signal.cooldown_minutes):
            return False, f"The same direction was already issued {(now - last).total_seconds() / 60:.0f} min ago (cooldown {cfg.signal.cooldown_minutes} min)"
        if self.store.add_signal(sig.key, now, sig.action, self._payload(sig)):
            self._last_issued[sig.direction] = now
            log.info("new signal %s", sig.key)
            return True, ""
        return False, "This signal was already issued"

    def _evaluate(self, cfg: OciConfig) -> Result | None:
        cap, tech = self.capture, self.tech
        if cap is None:
            return None
        key = (cap.seq, tech.ts if tech else None, repr(cfg))
        if self._cache and self._cache[0] == key:
            return self._cache[1]
        now, app = self.now(), self.app_cfg
        block = data_block(cap, tech, now, app, cfg)
        prev = self._previous(cap, cfg.data.history_lookback_min)
        trader = self.trader
        trader.roll_day(now)
        ctx = Context(df=cap.chain, spot=cap.spot, step=cap.step, expiry=cap.expiry, now=now, tech=tech.tech if tech else None,
                      prev_df=prev[2] if prev else None, momentum_pct=(cap.spot / prev[1] - 1) * 100 if prev else None, data_block=block,
                      funds=trader.broker.funds().available, open_exposure=trader.open_exposure(), day=trader.day, lot_size=cap.lot_size,
                      years=years_to_expiry(cap.expiry, now, app), freeze_qty=cap.freeze_qty, open_positions=len(trader.open_positions()),
                      unrealized=trader.unrealized(), session_open_min=app.data.session_open[0] * 60 + app.data.session_open[1],
                      session_close_min=app.data.session_close[0] * 60 + app.data.session_close[1])
        sig, an = evaluate(ctx, cfg)
        is_new, note = (self._dedupe(sig, cfg, now) if sig.direction else (False, ""))
        res = Result(cap, tech, sig, an, block, is_new, note, now)
        self._cache = (key, res)
        if is_new and cfg.auto_paper and not block:
            res.note = "Auto paper trade: " + trader.enter(sig, cap.lot_size, cap.freeze_qty, cfg.risk, now)
        return res

    @staticmethod
    def _payload(sig: Signal) -> dict:
        p, s = sig.plan, sig.strike
        return {"direction": sig.direction, "confidence": sig.confidence, "bull": sig.bull_score, "bear": sig.bear_score, "spot": sig.spot,
                "strike": s.strike if s else None, "entry": p.entry if p else None, "sl": p.sl if p else None, "t1": p.t1 if p else None,
                "t2": p.t2 if p else None, "reasons": sig.reasons[:8]}

    # ------------------------------------------------------------------ public
    def step(self, cfg: OciConfig, force: bool = False) -> Result | None:
        """Refresh if due, then return the current result (None until the first chain has loaded)."""
        with self._lock:
            self.cfg = cfg
        if not self._warmed and self.app_cfg is not None:
            self._warm()
        if self._due(cfg, force) and self._fetch_lock.acquire(blocking=False):
            try:
                self._fetch(cfg)
            finally:
                self._fetch_lock.release()
        with self._lock:
            return self._evaluate(cfg)

    def option_bias(self, interval_min: int, max_age_s: float = 90.0) -> dict[str, tuple[float, float]]:
        """Option-chain lean per candle for the price-signal engine: {'YYYY-MM-DD HH:MM': (bull, bear)}, each 0-1.

        Built from the OI, change-in-OI and PCR components of the latest fresh chain reading and frozen for the candle that just completed,
        so a signal on that candle does not change afterwards. Candles with no fresh chain data get no entry (never invented).
        """
        with self._lock:
            res = self._cache[1] if self._cache else None
            if res is not None and self.app_cfg is not None and not res.block and (self.now() - res.capture.ts).total_seconds() <= max_age_s:
                parts = [c for c in res.signal.components if c.name in ("oi", "oi_change", "pcr") and c.available and c.weight > 0]
                w = sum(c.weight for c in parts)
                if w > 0:
                    now = self.now()
                    start = now.hour * 60 + now.minute
                    start -= start % interval_min + interval_min
                    if start >= 0:
                        key = f"{now:%Y-%m-%d} {start // 60:02d}:{start % 60:02d}"
                        self._bias_log.setdefault(key, (sum(c.weight * c.bull for c in parts) / w / 100, sum(c.weight * c.bear for c in parts) / w / 100))
            return dict(self._bias_log)

    def confirms(self, direction: str, max_age_s: float = 90.0) -> tuple[bool, str]:
        """Does the latest option-chain signal agree with `direction` ("CE"/"PE")? Uses already-fetched data only."""
        with self._lock:
            res = self._cache[1] if self._cache else None
            if res is None or self.app_cfg is None:
                return False, "Option Chain Intelligence has no data yet"
            age = (self.now() - res.capture.ts).total_seconds()
            if age > max_age_s:
                return False, f"Option Chain Intelligence data is {age:.0f}s old (keep the Chain intelligence tab or recording on)"
            if res.block:
                return False, f"Option Chain Intelligence: {res.block}"
            sig = res.signal
            if sig.direction != direction:
                return False, f"Option Chain Intelligence says {sig.action}, not {'BUY CALL' if direction == 'CE' else 'BUY PUT'}"
            return True, ""

    def paper_enter(self, res: Result) -> str:
        if res.signal.plan is None:
            return "There is no trade plan for the current signal"
        if res.block:
            return f"Blocked: {res.block}"
        return self.trader.enter(res.signal, res.capture.lot_size, res.capture.freeze_qty, self.cfg.risk, self.now())

    def today_history(self) -> pd.DataFrame:
        """Stored snapshots of today: ts, spot, pcr_oi."""
        try:
            return self.store.snapshots(since=datetime.combine(self.now().date(), datetime.min.time()), underlying=UNDERLYING)[["ts", "spot", "pcr_oi"]]
        except Exception:
            return pd.DataFrame(columns=["ts", "spot", "pcr_oi"])

    # ------------------------------------------------------------------ background recorder
    @property
    def recording(self) -> bool:
        return bool(self._thread and self._thread.is_alive() and not self._stop.is_set())

    def start_recording(self) -> None:
        if self.recording:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="oci-recorder", daemon=True)
        self._thread.start()
        log.info("background recorder started")

    def stop_recording(self) -> None:
        self._stop.set()

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                if self.app_cfg is not None and self.client is not None:
                    self.step(self.cfg)
            except Exception:
                log.exception("recorder step failed")
            self._stop.wait(max(5, self.cfg.data.refresh_seconds))
