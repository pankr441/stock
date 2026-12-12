"""Live Signal x Market Overview: does the wider picture (world markets, FII/DII, options, news...) agree with the price-based signal?

This only COMPARES. It never changes the Live Signal. The heavy part (about 13 data sources) runs on a background thread, so the
live chart never waits for it; the last finished result is shown until a fresh one is ready.
"""
import threading
import time
from dataclasses import dataclass
from datetime import date

import mi_live as live
import mi_scoring as sc
import options_chain as oc
from data_provider import now_local
from mi_config import MIConfig

MAX_AGE = 90.0                      # seconds before the overview is recomputed
_lock = threading.Lock()
_state: dict = {"key": None, "result": None, "at": 0.0, "running": False, "error": ""}


@dataclass(frozen=True)
class Overview:
    action: str                     # CE | PE | NO TRADE (the Market Overview candidate)
    lean: str                       # bullish | bearish | neutral (from the score gap, even when there is no candidate)
    bullish: float
    bearish: float
    confidence: float
    headline: str
    computed_at: float
    gaps: tuple = ()


def _lean(net: float, mi: MIConfig) -> str:
    return "bullish" if net >= mi.mild_net else "bearish" if net <= -mi.mild_net else "neutral"


def _compute(key, analysis, cfg, client, mi: MIConfig) -> None:
    try:
        parts = live.load_all()
        snap = None
        try:
            exps = oc.list_expiries(client, cfg, date.fromisoformat(now_local(cfg.data).date().isoformat()))
            snap = oc.fetch_chain(client, cfg, exps[0]) if exps else None
        except Exception:
            snap = None                                   # the options group is then reported as missing, not guessed
        readings, ctx = live.build_readings(parts, analysis, snap, mi)
        A = sc.assess(readings, mi, ctx)
        res = Overview(A.action, _lean(A.net, mi), A.bullish, A.bearish, A.confidence, A.headline, time.time(), tuple(A.gaps[:3]))
        with _lock:
            _state.update(key=key, result=res, at=time.time(), error="")
    except Exception as exc:                              # never take the live page down
        with _lock:
            _state.update(error=f"{type(exc).__name__}: {str(exc)[:100]}", at=time.time())
    finally:
        with _lock:
            _state["running"] = False


def get_overview(analysis, cfg, client, mi: MIConfig) -> tuple[Overview | None, bool, str]:
    """(latest overview or None, still loading?, error text). Starts a background refresh when the result is stale."""
    key = (cfg.data.yahoo_symbol, cfg.data.market)
    with _lock:
        fresh = _state["key"] == key and time.time() - _state["at"] < MAX_AGE
        retry = _state["error"] and time.time() - _state["at"] > 20
        if (not fresh or retry) and not _state["running"]:
            _state["running"] = True
            threading.Thread(target=_compute, args=(key, analysis, cfg, client, mi), name="mi-check", daemon=True).start()
        res = _state["result"] if _state["key"] == key else None
        return res, _state["running"], _state["error"]


def compare(direction: str | None, ov: Overview) -> tuple[str, str]:
    """(tone, sentence). `direction` is the Live Signal's CE/PE, or None when it says wait / no trade."""
    scores = f"bullish {ov.bullish:.0f} vs bearish {ov.bearish:.0f}"
    if direction is None:
        what = {"CE": "a BUY CALL candidate", "PE": "a BUY PUT candidate"}.get(ov.action, f"{ov.lean} (no trade candidate)")
        return "flat", f"Live Signal says wait. Market Overview shows {what} - {scores}."
    side = "bullish" if direction == "CE" else "bearish"
    if ov.action == direction:
        return "up", f"AGREES. Market Overview also shows a {side} candidate ({scores}). Two independent views point the same way."
    if ov.action in ("CE", "PE"):
        return "down", f"DISAGREES. Market Overview shows the opposite candidate ({scores}). Be extra careful or skip this trade."
    if ov.lean == side:
        return "up", f"LEANS THE SAME WAY. Market Overview is {ov.lean} but not strong enough for a trade candidate ({scores})."
    if ov.lean == "neutral":
        return "flat", f"NEUTRAL. Market Overview has no clear direction ({scores}), so it neither backs nor opposes this signal."
    return "down", f"LEANS AGAINST. Market Overview is {ov.lean} ({scores}) while the signal is {side}. Be careful."
