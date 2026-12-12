"""Real-time tick streaming for the live graph.

Ticks are collected by background threads (never by the Streamlit script), so the UI only reads an
in-memory buffer. Sources:
  * Yahoo Finance WebSocket (US; also NSE symbols Yahoo carries) - push, ~1 tick/s for liquid names
  * Groww quote polling (India, when logged in) - ~1 poll/s, no stream permission needed
Every consumer call "touches" the feed; feeds with no consumer for IDLE_SECONDS shut themselves down.
"""
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st

from config import DataConfig

IDLE_SECONDS = 90
MAX_TICKS = 60_000


@dataclass(frozen=True)
class Tick:
    ts: float                 # epoch seconds (exchange timestamp)
    price: float
    day_volume: int | None = None


class TickHub:
    def __init__(self):
        self._lock = threading.RLock()
        self._ticks: dict[str, deque] = defaultdict(lambda: deque(maxlen=MAX_TICKS))
        self._touched: dict[str, float] = {}
        self._ws = None
        self._ws_thread: threading.Thread | None = None
        self._ws_subs: set[str] = set()
        self._pollers: dict[tuple, threading.Thread] = {}
        self.ws_status = "idle"
        self.errors: dict[str, str] = {}

    # ------------------------------------------------------------------ consumer API
    def ticks(self, key: str, since: float | None = None) -> list[Tick]:
        with self._lock:
            data = list(self._ticks[key])
        return data if since is None else [t for t in data if t.ts >= since]

    def last(self, key: str) -> Tick | None:
        with self._lock:
            d = self._ticks.get(key)
            return d[-1] if d else None

    def count(self, key: str) -> int:
        with self._lock:
            return len(self._ticks.get(key, ()))

    def error(self, key: str) -> str | None:
        return self.errors.get(key)

    def watch_yahoo(self, symbol: str) -> None:
        """Ensure the Yahoo WebSocket is running and subscribed to `symbol`."""
        self._touched[symbol] = time.time()
        with self._lock:
            if self._ws_thread is None or not self._ws_thread.is_alive():
                self._ws_subs = {symbol}
                self._ws_thread = threading.Thread(target=self._ws_loop, name="yahoo-ticks", daemon=True)
                self._ws_thread.start()
            elif symbol not in self._ws_subs:
                self._ws_subs.add(symbol)
                if self._ws is not None:
                    try:
                        self._ws.subscribe([symbol])
                    except Exception as exc:
                        self.errors[symbol] = f"subscribe failed: {exc}"

    def watch_groww(self, key: str, client, exchange: str, trading_symbol: str, segment_attr: str = "SEGMENT_CASH") -> None:
        """Poll Groww's quote about once a second for as long as someone is watching."""
        self._touched[key] = time.time()
        pk = (key, getattr(client, "token", ""))
        with self._lock:
            th = self._pollers.get(pk)
            if th is None or not th.is_alive():
                th = threading.Thread(target=self._poll_loop, args=(key, client, exchange, trading_symbol, segment_attr),
                                      name=f"groww-ticks-{key}", daemon=True)
                self._pollers[pk] = th
                th.start()

    # ------------------------------------------------------------------ producers
    def add_tick(self, key: str, ts: float, price: float, day_volume: int | None = None) -> bool:
        with self._lock:
            d = self._ticks[key]
            if d and d[-1].ts == ts and d[-1].price == price and d[-1].day_volume == day_volume:
                return False
            d.append(Tick(ts, price, day_volume))
        return True

    def _idle(self, keys) -> bool:
        now = time.time()
        return all(now - self._touched.get(k, 0) > IDLE_SECONDS for k in keys)

    def _on_message(self, msg: dict) -> None:
        try:
            sym, price = msg["id"], float(msg["price"])
            ts = int(msg["time"]) / 1000.0
            dv = int(msg["day_volume"]) if msg.get("day_volume") not in (None, "") else None
        except (KeyError, TypeError, ValueError):
            return
        self.add_tick(sym, ts, price, dv)
        self.errors.pop(sym, None)
        if self._idle(list(self._ws_subs)) and self._ws is not None:
            self._ws.close()          # nobody is watching: let the listener exit

    def _ws_loop(self) -> None:
        import yfinance as yf

        backoff = 1.0
        while not self._idle(list(self._ws_subs)):
            try:
                self.ws_status = "connecting"
                ws = yf.WebSocket(verbose=False)
                self._ws = ws
                ws.subscribe(list(self._ws_subs))
                self.ws_status = "connected"
                backoff = 1.0
                ws.listen(self._on_message)       # blocks until closed
            except Exception as exc:
                for s in self._ws_subs:
                    self.errors[s] = f"Yahoo stream error: {exc.__class__.__name__}"
            finally:
                self._ws = None
                self.ws_status = "reconnecting"
            if self._idle(list(self._ws_subs)):
                break
            time.sleep(backoff)
            backoff = min(backoff * 2, 15.0)
        self.ws_status = "idle"

    def _poll_loop(self, key: str, client, exchange: str, trading_symbol: str, segment_attr: str) -> None:
        while not self._idle([key]):
            try:
                q = client.get_quote(exchange=getattr(client, f"EXCHANGE_{exchange}"), segment=getattr(client, segment_attr),
                                     trading_symbol=trading_symbol) or {}
                price, ts = q.get("last_price"), q.get("last_trade_time")
                if price:
                    self.add_tick(key, (ts / 1000.0) if ts else time.time(), float(price),
                                  int(q["volume"]) if q.get("volume") else None)
                    self.errors.pop(key, None)
                time.sleep(1.0)
            except Exception as exc:
                self.errors[key] = f"Groww quote error: {exc}"
                time.sleep(3.0)


@st.cache_resource(show_spinner=False)
def get_hub() -> TickHub:
    return TickHub()


# ----------------------------------------------------------------------------- helpers
def to_local(ts: float, cfg: DataConfig) -> datetime:
    return datetime.fromtimestamp(ts, ZoneInfo(cfg.tz)).replace(tzinfo=None)


def candle_start(ts_local: datetime, interval_min: int, cfg: DataConfig) -> datetime | None:
    """Start of the session-aligned candle containing the tick, or None outside regular hours."""
    oh, om = cfg.session_open
    ch, cm = cfg.session_close
    open_dt = ts_local.replace(hour=oh, minute=om, second=0, microsecond=0)
    close_dt = ts_local.replace(hour=ch, minute=cm, second=0, microsecond=0)
    if ts_local < open_dt or ts_local >= close_dt or ts_local.weekday() >= 5:
        return None
    k = int((ts_local - open_dt).total_seconds() // (60 * interval_min))
    return open_dt + timedelta(minutes=interval_min * k)


def tick_candles(ticks: list[Tick], interval_min: int, cfg: DataConfig, after: pd.Timestamp | None = None,
                 forming_seed: pd.Series | None = None) -> pd.DataFrame:
    """OHLC candles built from ticks, only for candles that start after `after`.

    `forming_seed` (the data provider's still-forming candle) supplies the true open/high/low for the
    candle in progress when the stream joined mid-candle.
    """
    rows: dict[datetime, list[float]] = {}
    for t in ticks:
        start = candle_start(to_local(t.ts, cfg), interval_min, cfg)
        if start is None or (after is not None and start <= after):
            continue
        r = rows.get(start)
        if r is None:
            rows[start] = [t.price, t.price, t.price, t.price]
        else:
            r[1], r[2], r[3] = max(r[1], t.price), min(r[2], t.price), t.price
    if not rows:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close"])
    df = pd.DataFrame.from_dict(rows, orient="index", columns=["Open", "High", "Low", "Close"]).sort_index()
    if forming_seed is not None and len(df) and pd.Timestamp(forming_seed.name) == df.index[0]:
        df.iloc[0, df.columns.get_loc("Open")] = forming_seed["Open"]
        df.iloc[0, df.columns.get_loc("High")] = max(df.iloc[0]["High"], forming_seed["High"])
        df.iloc[0, df.columns.get_loc("Low")] = min(df.iloc[0]["Low"], forming_seed["Low"])
    df.index = pd.DatetimeIndex(df.index)
    return df


def feed_status(last_ts: float | None, market_is_open: bool, now_ts: float, has_error: bool = False) -> tuple[str, str]:
    """Evidence-based label from the age of the newest tick (never assumed)."""
    if not market_is_open:
        return "CLOSED", "Market closed - no live ticks"
    if last_ts is None:
        return ("ERROR", "Stream error - retrying") if has_error else ("CONNECTING", "Waiting for the first tick")
    age = now_ts - last_ts
    if age <= 20:
        return "LIVE", f"Last tick {age:.0f}s ago"
    if age <= 300:
        return "QUIET", f"Connected; no trade for {age:.0f}s"
    return "DELAYED", f"Newest tick is {age / 60:.0f} min old"
