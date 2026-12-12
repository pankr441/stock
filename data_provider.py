"""Market data for the NIFTY analyzer. Providers are swappable; every result is labelled
LIVE, DELAYED or HISTORICAL so stale data is never mistaken for a live feed."""
import math
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st
import yfinance as yf

from config import INTERVAL_MINUTES, DataConfig

_FMT = "%Y-%m-%d %H:%M:%S"
_COLS = ["Open", "High", "Low", "Close", "Volume"]

GROWW_CONST = {"1m": "CANDLE_INTERVAL_MIN_1", "3m": "CANDLE_INTERVAL_MIN_3", "5m": "CANDLE_INTERVAL_MIN_5",
               "15m": "CANDLE_INTERVAL_MIN_15", "30m": "CANDLE_INTERVAL_MIN_30", "1h": "CANDLE_INTERVAL_HOUR_1"}
# Conservative per-request windows (days) so a single call never exceeds Groww's limits.
GROWW_MAX_DAYS = {"1m": 7, "3m": 7, "5m": 15, "15m": 30, "30m": 30, "1h": 90}
# Yahoo: (native interval, max span per request in days, how far back it serves data in days)
YAHOO_LIMITS = {"1m": ("1m", 7, 29), "3m": ("1m", 7, 29), "5m": ("5m", 59, 59), "15m": ("15m", 59, 59),
                "30m": ("30m", 59, 59), "1h": ("60m", 700, 729)}


class DataUnavailable(Exception):
    """Raised with a user-readable reason when market data cannot be provided."""


# Groww's older historical-data endpoint. Some accounts are refused ("Access forbidden") on the newer backtesting endpoint but allowed on this one.
_LEGACY_BASE = {1: 1, 3: 1, 5: 5, 10: 10, 15: 5, 30: 5, 60: 60, 240: 240, 1440: 1440}     # target minutes -> native minutes
_LEGACY_DAYS = {1: 7, 5: 15, 10: 30, 60: 150, 240: 365, 1440: 1080}                         # max days per request


def is_forbidden(exc: Exception) -> bool:
    text = f"{exc.__class__.__name__} {exc}".lower()
    return "authoris" in text or "authoriz" in text or "forbidden" in text or "403" in text


@dataclass
class MarketData:
    df: pd.DataFrame                  # every candle, including a still-forming one
    source: str                       # Groww | Yahoo
    status: str                       # LIVE | DELAYED | HISTORICAL
    status_detail: str
    interval: str
    has_volume: bool
    volume_source: str
    fetched_at: datetime
    ltp: float | None = None
    day_change_pct: float | None = None
    notes: list[str] = field(default_factory=list)
    prev_close: float | None = None   # official previous close behind day_change_pct


def now_local(cfg: DataConfig) -> datetime:
    """Current wall-clock time at the exchange (naive, to match candle timestamps)."""
    return datetime.now(ZoneInfo(cfg.tz)).replace(tzinfo=None)


def open_minutes(cfg: DataConfig) -> int:
    return cfg.session_open[0] * 60 + cfg.session_open[1]


def close_minutes(cfg: DataConfig) -> int:
    return cfg.session_close[0] * 60 + cfg.session_close[1]


def market_open(cfg: DataConfig, now: datetime | None = None) -> bool:
    """Regular session Mon-Fri (exchange holidays are not modelled)."""
    now = now or now_local(cfg)
    return now.weekday() < 5 and open_minutes(cfg) <= now.hour * 60 + now.minute < close_minutes(cfg)


def completed_only(df: pd.DataFrame, interval_min: int, now: datetime) -> pd.DataFrame:
    """Drop the candle that is still forming. Signals must only ever use completed candles."""
    return df[df.index + pd.Timedelta(minutes=interval_min) <= pd.Timestamp(now)]


def resample_ohlcv(df: pd.DataFrame, minutes: int, session_open_min: int) -> pd.DataFrame:
    """Aggregate 1-minute bars to N minutes, aligned to the session open."""
    agg = df.resample(f"{minutes}min", offset=pd.Timedelta(minutes=session_open_min % minutes)).agg(
        {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"})
    return agg.dropna(subset=["Open", "Close"])


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df[_COLS].apply(pd.to_numeric, errors="coerce")
    df["Volume"] = df["Volume"].fillna(0)
    df = df.dropna(subset=["Open", "High", "Low", "Close"]).sort_index()
    return df[~df.index.duplicated(keep="last")]


def _windows(start: datetime, end: datetime, days: int):
    cur = start
    while cur < end:
        nxt = min(cur + timedelta(days=days), end)
        yield cur, nxt
        cur = nxt


def legacy_candles(client, exchange: str, trading_symbol: str, start: datetime, end: datetime, minutes: int, tz: str, open_min: int) -> pd.DataFrame:
    """Cash-segment candles from Groww's older endpoint. Sizes it does not serve (3, 15, 30 min) are built from 1 or 5 minute bars."""
    base = _LEGACY_BASE[minutes]
    frames = []
    for a, b in _windows(start, end, _LEGACY_DAYS[base]):
        try:
            resp = client.get_historical_candle_data(trading_symbol=trading_symbol, exchange=getattr(client, f"EXCHANGE_{exchange}"),
                                                     segment=client.SEGMENT_CASH, start_time=a.strftime(_FMT), end_time=b.strftime(_FMT),
                                                     interval_in_minutes=base)
        except Exception as exc:
            raise DataUnavailable(f"{exc}") from exc
        rows = (resp or {}).get("candles") or []
        if rows:
            df = pd.DataFrame([r[:6] for r in rows], columns=["ts", *_COLS])
            if pd.api.types.is_numeric_dtype(df["ts"]):
                ts = pd.to_datetime(df["ts"], unit="s", utc=True).dt.tz_convert(ZoneInfo(tz)).dt.tz_localize(None)
            else:
                ts = pd.to_datetime(df["ts"])
            frames.append(df.drop(columns="ts").set_index(pd.DatetimeIndex(ts)))
        time.sleep(0.12)
    if not frames:
        raise DataUnavailable(f"Groww (older endpoint) returned no candles for {trading_symbol}")
    out = _clean(pd.concat(frames))
    return resample_ohlcv(out, minutes, open_min) if minutes != base and minutes < 1440 else out


_LEGACY_CLIENTS: set[int] = set()       # Groww sessions that were refused on the newer endpoint: go straight to the older one


# ----------------------------------------------------------------------------- Groww
class GrowwSource:
    name = "Groww"

    def __init__(self, client, cfg: DataConfig):
        self.client, self.cfg = client, cfg

    def _legacy(self, symbol: str, start, end, interval: str, why: Exception | None = None) -> pd.DataFrame:
        try:
            out = legacy_candles(self.client, self.cfg.groww_exchange, symbol.split("-", 1)[-1], start, end, INTERVAL_MINUTES[interval],
                                 self.cfg.tz, open_minutes(self.cfg))
        except DataUnavailable as old:
            raise DataUnavailable(f"Groww refused the candle request ({why}) and its older endpoint also failed ({old})" if why
                                  else f"Groww's older endpoint failed ({old})") from old
        _LEGACY_CLIENTS.add(id(self.client))
        return out

    def _fetch(self, symbol: str, segment: str, start: datetime, end: datetime, interval: str) -> pd.DataFrame:
        c = self.client
        const = getattr(c, GROWW_CONST[interval])
        if id(c) in _LEGACY_CLIENTS and segment == c.SEGMENT_CASH:
            return self._legacy(symbol, start, end, interval)
        frames = []
        for a, b in _windows(start, end, GROWW_MAX_DAYS[interval]):
            try:
                resp = c.get_historical_candles(
                    exchange=getattr(c, f"EXCHANGE_{self.cfg.groww_exchange}"), segment=segment, groww_symbol=symbol,
                    start_time=a.strftime(_FMT), end_time=b.strftime(_FMT), candle_interval=const)
            except Exception as exc:
                if segment == c.SEGMENT_CASH and is_forbidden(exc) and hasattr(c, "get_historical_candle_data"):
                    return self._legacy(symbol, start, end, interval, exc)
                raise DataUnavailable(f"Groww candle request failed for {a:%d %b}-{b:%d %b}: {exc}") from exc
            rows = (resp or {}).get("candles") or []
            if rows:
                df = pd.DataFrame([r[:6] for r in rows], columns=["ts", *_COLS])
                if pd.api.types.is_numeric_dtype(df["ts"]):
                    ts = pd.to_datetime(df["ts"], unit="s", utc=True).dt.tz_convert(ZoneInfo(self.cfg.tz)).dt.tz_localize(None)
                else:
                    ts = pd.to_datetime(df["ts"])
                frames.append(df.drop(columns="ts").set_index(pd.DatetimeIndex(ts)))
            time.sleep(0.12)  # stay well under the 10 req/s limit
        if not frames:
            raise DataUnavailable(f"Groww returned no candles for {symbol} between {start:%d %b %Y} and {end:%d %b %Y}")
        return _clean(pd.concat(frames))

    def candles(self, start, end, interval):
        return self._fetch(self.cfg.groww_symbol, self.client.SEGMENT_CASH, start, end, interval)

    def quote(self) -> tuple[float | None, float | None, datetime | None]:
        q = self.client.get_quote(exchange=getattr(self.client, f"EXCHANGE_{self.cfg.groww_exchange}"),
                                  segment=self.client.SEGMENT_CASH, trading_symbol=self.cfg.groww_trading_symbol) or {}
        ts = q.get("last_trade_time")
        when = datetime.fromtimestamp(ts / 1000, ZoneInfo(self.cfg.tz)).replace(tzinfo=None) if ts else None
        return q.get("last_price"), q.get("day_change_perc"), when

    def front_future(self, today: date) -> str:
        """Groww symbol of the near-month NIFTY future (rolls 3 days before expiry)."""
        for k in range(3):
            y, m = divmod(today.month - 1 + k, 12)
            resp = self.client.get_expiries(exchange=self.cfg.groww_exchange, underlying_symbol=self.cfg.groww_trading_symbol,
                                            year=today.year + y, month=m + 1)
            exps = sorted(date.fromisoformat(e) for e in (resp or {}).get("expiries", []))
            if exps and (exps[-1] - today).days >= 3:   # monthly expiry = last one in the month
                e = exps[-1]
                return f"{self.cfg.groww_exchange}-{self.cfg.groww_trading_symbol}-{e.day:02d}{e.strftime('%b')}{e:%y}-FUT"
        raise DataUnavailable("Could not determine the NIFTY futures contract")

    def futures_volume(self, start, end, interval) -> tuple[pd.Series, str]:
        sym = self.front_future(end.date())
        df = self._fetch(sym, self.client.SEGMENT_FNO, start, end, interval)
        return df["Volume"], sym


# ----------------------------------------------------------------------------- Yahoo
def yahoo_quote(symbol: str) -> tuple[float, float, float] | None:
    """(price, day change %, previous close) from Yahoo's official quote, or None.

    The official figures are what brokers display. They can differ from the last candle's
    close, e.g. an index's official close is computed separately from its final tick.
    """
    try:
        fi = yf.Ticker(symbol).fast_info
        price = float(fi["last_price"])
        prev = float(fi.get("regularMarketPreviousClose") or fi["previous_close"])
    except Exception:
        return None
    if not (math.isfinite(price) and math.isfinite(prev)) or price <= 0 or prev <= 0:
        return None
    chg = (price / prev - 1) * 100
    return (price, chg, prev) if abs(chg) < 40 else None


class YahooSource:
    name = "Yahoo"

    def __init__(self, cfg: DataConfig):
        self.cfg = cfg

    def candles(self, start: datetime, end: datetime, interval: str) -> pd.DataFrame:
        native, span, back = YAHOO_LIMITS[interval]
        if (now_local(self.cfg) - start).days > back:
            raise DataUnavailable(f"Yahoo only serves {interval} candles for the last ~{back} days. "
                                  "Pick a more recent range, a larger interval, or connect Groww.")
        frames = []
        for a, b in _windows(start, end, span):
            if b >= end:
                b = b + timedelta(days=1)   # Yahoo's end bound is exclusive
            df = yf.Ticker(self.cfg.yahoo_symbol).history(start=a, end=b, interval=native, auto_adjust=False)
            if df is not None and not df.empty:
                idx = pd.DatetimeIndex(df.index)
                df.index = idx.tz_convert(ZoneInfo(self.cfg.tz)).tz_localize(None) if idx.tz is not None else idx
                frames.append(df)
        if not frames:
            raise DataUnavailable(f"Yahoo returned no {interval} data for {self.cfg.yahoo_symbol} in that range")
        out = _clean(pd.concat(frames))
        if interval == "3m":
            out = resample_ohlcv(out, 3, open_minutes(self.cfg))
        return out


# ----------------------------------------------------------------------------- public API
def _choose(pref: str, client, cfg: DataConfig):
    if pref == "groww" and (client is None or not cfg.groww_enabled):
        raise DataUnavailable("Groww is only available for the Indian market and requires a login." if not cfg.groww_enabled
                              else "Groww is selected as the provider but you are not logged in.")
    if pref in ("groww", "auto") and client is not None and cfg.groww_enabled:
        return GrowwSource(client, cfg)
    return YahooSource(cfg)


def _classify(source: str, df: pd.DataFrame, interval_min: int, tick_time: datetime | None, now: datetime,
              cfg: DataConfig):
    if not market_open(cfg, now):
        return "HISTORICAL", "Market closed - showing the most recent session, not a live feed"
    last_end = df.index[-1] + timedelta(minutes=interval_min)
    if source == "Groww":
        ref = tick_time or last_end
        age = (now - ref).total_seconds()
        if age <= max(120, interval_min * 60 * 2):
            return "LIVE", "Streaming from Groww API (polled)"
        return "DELAYED", f"Groww data is {age / 60:.0f} min old"
    lag = max(0.0, (now - last_end).total_seconds() / 60)
    return "DELAYED", f"Yahoo Finance is not a guaranteed real-time feed; latest candle closed {lag:.0f} min ago"


def _span_days(interval: str, bars: int, cfg: DataConfig) -> int:
    per_day = (close_minutes(cfg) - open_minutes(cfg)) / INTERVAL_MINUTES[interval]
    return math.ceil(math.ceil(bars / per_day) * 1.5) + 4


def _attach_volume(df: pd.DataFrame, src, start, end, interval, cfg: DataConfig, notes: list) -> str:
    """Return the volume source label; replaces index volume (0) with futures volume when possible."""
    if df["Volume"].sum() > 0:
        return "Exchange feed"
    if isinstance(src, GrowwSource) and cfg.use_futures_volume:
        try:
            vol, sym = src.futures_volume(start, end, interval)
            df["Volume"] = vol.reindex(df.index).fillna(0)
            if df["Volume"].sum() > 0:
                return f"{cfg.groww_trading_symbol} futures ({sym})"
        except Exception as exc:
            notes.append(f"Futures volume unavailable: {exc}")
    return "none (this instrument has no volume)"


def fetch_recent(pref: str, client, interval: str, bars: int, cfg: DataConfig) -> MarketData:
    """Latest `bars` worth of candles. Falls back from Groww to Yahoo (and says so)."""
    now = now_local(cfg)
    start = now - timedelta(days=_span_days(interval, bars, cfg))
    notes: list[str] = []
    src = _choose(pref, client, cfg)
    tick = ltp = chg = prev = None
    try:
        df = src.candles(start, now, interval)
        if isinstance(src, GrowwSource):
            try:
                ltp, chg, tick = src.quote()
            except Exception as exc:
                notes.append(f"Groww quote failed: {exc}")
    except DataUnavailable as exc:
        if pref != "auto" or not isinstance(src, GrowwSource):
            raise
        notes.append(f"Groww failed ({exc}); fell back to Yahoo")
        src = YahooSource(cfg)
        df = src.candles(start, now, interval)
    if isinstance(src, YahooSource):
        q = yahoo_quote(cfg.yahoo_symbol)
        if q:
            ltp, chg, prev = q
        else:
            notes.append("Official quote unavailable; price comes from the latest candle")
    elif ltp and chg is not None and chg > -100:
        prev = ltp / (1 + chg / 100)
    volume_source = _attach_volume(df, src, start, now, interval, cfg, notes)
    status, detail = _classify(src.name, df, INTERVAL_MINUTES[interval], tick, now, cfg)
    return MarketData(df, src.name, status, detail, interval, df["Volume"].sum() > 0, volume_source, now, ltp, chg, notes, prev)


def fetch_history(pref: str, client, interval: str, start: date, end: date, warmup_bars: int,
                  cfg: DataConfig) -> MarketData:
    """Candles for a historical test window plus indicator warm-up bars before it."""
    notes: list[str] = []
    s = datetime.combine(start, datetime.min.time()) - timedelta(days=_span_days(interval, warmup_bars, cfg))
    e = datetime.combine(end, datetime.min.time()) + timedelta(hours=23, minutes=59)
    e = min(e, now_local(cfg))
    src = _choose(pref, client, cfg)
    try:
        df = src.candles(s, e, interval)
    except DataUnavailable as exc:
        if pref != "auto" or not isinstance(src, GrowwSource):
            raise
        notes.append(f"Groww failed ({exc}); fell back to Yahoo")
        src = YahooSource(cfg)
        df = src.candles(s, e, interval)
    volume_source = "none (this instrument has no volume)" if df["Volume"].sum() == 0 else "Exchange feed"
    return MarketData(df, src.name, "HISTORICAL", "Historical data", interval, df["Volume"].sum() > 0,
                      volume_source, now_local(cfg), notes=notes)


# ----------------------------------------------------------------------------- Streamlit caching
@st.cache_data(ttl=8, show_spinner=False)
def cached_recent(pref: str, token: str, interval: str, bars: int, cfg: DataConfig, _client=None) -> MarketData:
    return fetch_recent(pref, _client, interval, bars, cfg)


@st.cache_data(ttl=3600, show_spinner=False)
def cached_history(pref: str, token: str, interval: str, start: date, end: date, warmup_bars: int,
                   cfg: DataConfig, _client=None) -> MarketData:
    return fetch_history(pref, _client, interval, start, end, warmup_bars, cfg)


def client_token(client) -> str:
    """Cache key for a Groww session (the token never leaves server memory)."""
    return getattr(client, "token", "") if client is not None else ""
