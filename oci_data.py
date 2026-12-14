"""Fetching for Option Chain Intelligence: the live NIFTY option chain (Groww, with the app's existing fallbacks) and the NIFTY technicals.

This module reuses `options_chain.fetch_chain` / `list_expiries` and the shared candle pipeline (`data_provider`, `analysis`). It never invents data:
fields a source does not provide stay NaN, and every problem found is returned as text so the caller can refuse to trade on unreliable data.
"""
import time
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd

import fo_contracts
from config import AppConfig
from data_provider import DataUnavailable, close_minutes, fetch_recent, market_open, now_local
from oci_analysis import atm_strike, normalize_chain
from oci_config import OciConfig
from oci_signals import TechState
from options_chain import ChainSnapshot, fetch_chain, list_expiries


@dataclass
class Capture:
    """One fetched view of the market: the chain, its timestamp and the contract details needed to trade it."""
    seq: int
    ts: datetime                        # when the chain was fetched (exchange-local)
    chain: pd.DataFrame                 # normalised, indexed by strike
    spot: float
    step: float
    atm: float
    expiry: date
    expiries: list
    source: str
    delayed: bool
    problems: list[str]
    notes: list[str]
    pcr_oi: float | None
    max_pain: float | None
    lot_size: int
    freeze_qty: int | None
    lot_from_exchange: bool


@dataclass
class TechCapture:
    ts: datetime
    tech: TechState | None
    candles: pd.DataFrame | None        # recent completed candles (Open High Low Close + vwap) for the chart
    status: str = "n/a"                 # LIVE | DELAYED | HISTORICAL
    price: float | None = None
    error: str = ""
    notes: list[str] = field(default_factory=list)


def years_to_expiry(expiry: date, now: datetime, app_cfg: AppConfig) -> float:
    end = datetime.combine(expiry, datetime.min.time()) + timedelta(minutes=close_minutes(app_cfg.data))
    return max((end - now).total_seconds(), 0.0) / (365 * 86400)


def tech_from_frame(d: pd.DataFrame, app_cfg: AppConfig) -> TechState:
    """Technicals of the last completed candle of the shared analysis frame (indicators, patterns and VWAP are computed there)."""
    r = d.iloc[-1]
    p = app_cfg.indicators.ema_periods
    last3 = d.iloc[-3:]
    rng = (last3["High"] - last3["Low"]).replace(0, np.nan)
    candles = float(((last3["Close"] - last3["Open"]) / rng).mean()) if len(last3) == 3 and rng.notna().all() else None
    last4 = d.iloc[-4:]
    structure = None
    if len(last4) == 4:
        structure = float(np.mean([np.sign(last4["High"].diff().dropna()).mean(), np.sign(last4["Low"].diff().dropna()).mean()]))

    def pattern(col: str) -> float:
        v = d[col].iloc[-3:].fillna(0).to_numpy()[::-1]        # newest first: older patterns fade
        return float(max((x * (1 - 0.25 * i) for i, x in enumerate(v)), default=0.0))

    def val(name: str) -> float | None:
        x = r.get(name)
        return None if x is None or x != x else float(x)

    return TechState(close=val("Close"), vwap=val("vwap"), ema_fast=val(f"ema_{p[0]}"), ema_slow=val(f"ema_{p[1]}") if len(p) > 1 else None,
                     ema_long=val(f"ema_{p[2]}") if len(p) > 2 else None, rsi=val("rsi"), atr=val("atr"),
                     pat_bull=pattern("pat_bull_strength"), pat_bear=pattern("pat_bear_strength"), candles=candles, structure=structure,
                     bar_time=d.index[-1].isoformat(), vwap_is_proxy=not d.attrs.get("has_volume", False))


def fetch_tech(client, app_cfg: AppConfig, oci: OciConfig, pref: str = "auto") -> TechCapture:
    """NIFTY candles -> technicals. A failure is returned (not raised) so the chain analysis can still be shown."""
    from analysis import BARS_FETCHED, build_analysis

    now = now_local(app_cfg.data)
    try:
        a = build_analysis(fetch_recent(pref, client, oci.data.candle_interval, BARS_FETCHED, app_cfg.data), app_cfg)
    except Exception as exc:
        return TechCapture(now, None, None, error=str(exc) or exc.__class__.__name__)
    cols = ["Open", "High", "Low", "Close", "vwap"]
    return TechCapture(now, tech_from_frame(a.d, app_cfg), a.d[cols].tail(150).copy(), a.md.status, a.price, "", list(a.md.notes))


def fetch_capture(client, app_cfg: AppConfig, oci: OciConfig, seq: int, expiries: list | None = None) -> Capture:
    """Live chain for the selected expiry. Raises DataUnavailable with a readable reason when it cannot be loaded."""
    now = now_local(app_cfg.data)
    if not expiries:
        expiries = list_expiries(client, app_cfg, now.date(), 4)
    if not expiries:
        raise DataUnavailable("No upcoming expiries were found")
    expiry = expiries[min(oci.expiry_index, len(expiries) - 1)]
    cfg = replace(app_cfg, options=replace(app_cfg.options, strikes_each_side=oci.data.quote_strikes_each_side))
    snap: ChainSnapshot = fetch_chain(client, cfg, expiry)
    chain = normalize_chain(snap.df)
    exch_lot = fo_contracts.lot_size(app_cfg.data.groww_trading_symbol, now.date(), app_cfg.data.groww_exchange)
    return Capture(seq, snap.fetched_at, chain, float(snap.spot), float(snap.step), atm_strike(chain, snap.spot), expiry, list(expiries), snap.source,
                   snap.delayed, list(snap.problems), list(snap.notes), snap.pcr_oi, snap.max_pain, exch_lot or app_cfg.risk.lot_size,
                   fo_contracts.freeze_qty(app_cfg.data.groww_trading_symbol, now.date(), app_cfg.data.groww_exchange), exch_lot is not None)


def data_block(cap: Capture | None, tech: TechCapture | None, now: datetime, app_cfg: AppConfig, oci: OciConfig) -> str:
    """Why signals must not be generated from this data ('' = reliable). The analysis is still shown; only trading is blocked."""
    if cap is None:
        return "Option chain is not loaded"
    if not market_open(app_cfg.data, now):
        return "Market is closed: the chain is from the last session"
    age = (now - cap.ts).total_seconds()
    if age > oci.data.max_data_age_s:
        return f"Option-chain data is stale ({age:.0f}s old, limit {oci.data.max_data_age_s}s)"
    if cap.problems:
        return "Option chain failed validation: " + "; ".join(cap.problems)
    if cap.delayed and not oci.data.allow_delayed_data:
        return f"Option data from {cap.source} is delayed; signals need a live feed (log in to Groww)"
    if tech is None or tech.tech is None:
        return "NIFTY candle data is unavailable" + (f": {tech.error}" if tech and tech.error else "")
    if (now - tech.ts).total_seconds() > max(oci.data.candle_refresh_seconds * 3, 180):
        return "NIFTY candle data is stale"
    if tech.status == "DELAYED" and not oci.data.allow_delayed_data:
        return "NIFTY price data is delayed"
    if tech.price and abs(cap.spot / tech.price - 1) * 100 > oci.data.max_spot_diff_pct:
        return f"Chain spot {cap.spot:,.2f} disagrees with the NIFTY price {tech.price:,.2f}"
    return ""


class ExpiryCache:
    """Expiry list cached for a few minutes: it changes once a day, so it must not cost an API call per refresh."""

    def __init__(self, ttl: float = 300.0):
        self.ttl, self._at, self._day, self._val = ttl, 0.0, None, []

    def get(self, client, app_cfg: AppConfig) -> list:
        today = now_local(app_cfg.data).date()
        if self._day != today or time.monotonic() - self._at > self.ttl or not self._val:
            self._val = list_expiries(client, app_cfg, today, 4)
            self._at, self._day = time.monotonic(), today
        return self._val
