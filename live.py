"""Live market data: Groww API when connected, yfinance as a fallback."""
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pandas as pd
import yfinance as yf

from data_provider import is_forbidden, legacy_candles, yahoo_quote
from instruments import Instrument
from markets import MARKETS

IST = timezone(timedelta(hours=5, minutes=30))
_FMT = "%Y-%m-%d %H:%M:%S"


@dataclass(frozen=True)
class Interval:
    yf_interval: str
    yf_period: str
    groww_const: str        # attribute name on the GrowwAPI client
    groww_max_days: int     # longest calendar window Groww allows per request
    session_options: tuple  # selectable look-back, in trading sessions (rows for daily)
    daily: bool = False


INTERVALS: dict[str, Interval] = {
    "1 min": Interval("1m", "5d", "CANDLE_INTERVAL_MIN_1", 7, (1, 3)),
    "5 min": Interval("5m", "1mo", "CANDLE_INTERVAL_MIN_5", 15, (1, 3, 5, 10)),
    "15 min": Interval("15m", "1mo", "CANDLE_INTERVAL_MIN_15", 30, (1, 5, 10, 20)),
    "1 hour": Interval("60m", "3mo", "CANDLE_INTERVAL_HOUR_1", 150, (5, 20, 60)),
    "1 day": Interval("1d", "2y", "CANDLE_INTERVAL_DAY", 1000, (60, 120, 250), daily=True),
}

_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]


@dataclass
class SymbolData:
    inst: Instrument
    df: pd.DataFrame | None = None
    price: float | None = None
    change_pct: float | None = None
    source: str = ""
    error: str | None = None


def now_in(market: str) -> datetime:
    return datetime.now(ZoneInfo(MARKETS[market].tz))


def market_status(market: str = "IN", now: datetime | None = None) -> tuple[bool, str]:
    """Regular session Mon-Fri in the exchange's own time zone (holidays are not modelled)."""
    spec = MARKETS[market]
    now = now or now_in(market)
    open_ = now.weekday() < 5 and spec.open <= (now.hour, now.minute) < spec.close
    return open_, "Market OPEN" if open_ else "Market CLOSED (showing last session)"


def _prev_close(df: pd.DataFrame) -> float | None:
    last_day = df.index[-1].normalize()
    prior = df[df.index.normalize() < last_day]
    return float(prior["Close"].iloc[-1]) if len(prior) else None


def _trim(df: pd.DataFrame, iv: Interval, sessions: int) -> pd.DataFrame:
    if iv.daily:
        return df.tail(sessions)
    days = df.index.normalize().unique()[-sessions:]
    return df[df.index.normalize() >= days[0]]


def _clean(df: pd.DataFrame, iv: Interval) -> pd.DataFrame:
    df = df[_COLUMNS].apply(pd.to_numeric, errors="coerce")
    df["Volume"] = df["Volume"].fillna(0)
    df = df.dropna(subset=["Open", "High", "Low", "Close"]).sort_index()
    df = df[~df.index.duplicated(keep="last")]
    if iv.daily:
        df.index = df.index.normalize()
    return df


def _yahoo_candles(inst: Instrument, iv: Interval, tz: str) -> pd.DataFrame:
    df = yf.Ticker(inst.yahoo).history(period=iv.yf_period, interval=iv.yf_interval, auto_adjust=False)
    if df is None or df.empty:
        raise ValueError(f"Yahoo returned no data for {inst.yahoo}")
    idx = pd.DatetimeIndex(df.index)
    if idx.tz is not None:
        idx = idx.tz_convert(ZoneInfo(tz)).tz_localize(None)
    df.index = idx
    return _clean(df, iv)


def _groww_candles(client, inst: Instrument, iv: Interval, sessions: int) -> pd.DataFrame:
    end = now_in("IN").replace(tzinfo=None)
    window = min(math.ceil(sessions * 1.6) + 4 if not iv.daily else sessions * 2 + 10, iv.groww_max_days)
    try:
        resp = client.get_historical_candles(
            exchange=getattr(client, f"EXCHANGE_{inst.exchange}"),
            segment=client.SEGMENT_CASH,
            groww_symbol=inst.groww,
            start_time=(end - timedelta(days=window)).strftime(_FMT),
            end_time=end.strftime(_FMT),
            candle_interval=getattr(client, iv.groww_const),
        )
    except Exception as exc:
        if not (is_forbidden(exc) and hasattr(client, "get_historical_candle_data")):
            raise
        minutes = {"1m": 1, "5m": 5, "15m": 15, "60m": 60, "1d": 1440}[iv.yf_interval]
        spec = MARKETS["IN"]
        df = legacy_candles(client, inst.exchange, inst.trading_symbol, end - timedelta(days=window), end, minutes, spec.tz,
                            spec.open[0] * 60 + spec.open[1])
        return _clean(df, iv)
    rows = (resp or {}).get("candles") or []
    if not rows:
        raise ValueError(f"Groww returned no candles for {inst.groww}")
    df = pd.DataFrame([r[:6] for r in rows], columns=["ts", *_COLUMNS])
    if pd.api.types.is_numeric_dtype(df["ts"]):   # epoch seconds
        ts = pd.to_datetime(df["ts"], unit="s", utc=True).dt.tz_convert(IST).dt.tz_localize(None)
    else:                                         # 'YYYY-MM-DDTHH:MM:SS' in IST
        ts = pd.to_datetime(df["ts"])
    return _clean(df.set_index(pd.DatetimeIndex(ts)).drop(columns="ts"), iv)


def _groww_quote(client, inst: Instrument) -> tuple[float | None, float | None]:
    q = client.get_quote(
        exchange=getattr(client, f"EXCHANGE_{inst.exchange}"),
        segment=client.SEGMENT_CASH,
        trading_symbol=inst.trading_symbol,
    ) or {}
    return q.get("last_price"), q.get("day_change_perc")


def fetch_symbol(inst: Instrument, label: str, sessions: int, client=None, market: str = "IN") -> SymbolData:
    iv = INTERVALS[label]
    out = SymbolData(inst)
    full, note = None, ""
    if market == "IN":
        if client is None:
            out.error = "Connect your Groww account (sidebar) to load market data."
            return out
        try:
            full = _groww_candles(client, inst, iv, sessions)
            out.source = "Groww"
            try:
                out.price, out.change_pct = _groww_quote(client, inst)
            except Exception:
                pass  # fall back to candle-derived price below
        except Exception as exc:
            out.error = f"Groww failed: {exc}"
            return out
    try:
        if full is None:
            full = _yahoo_candles(inst, iv, MARKETS[market].tz)
            out.source = "Yahoo"
    except Exception as exc:
        out.error = f"{note} {exc}".strip()
        return out

    prev = _prev_close(full)
    out.df = _trim(full, iv, sessions)
    if out.price is None and out.source == "Yahoo":
        q = yahoo_quote(inst.yahoo)
        if q:
            out.price, out.change_pct = q[0], q[1]
    if out.price is None:
        out.price = float(full["Close"].iloc[-1])
    if out.change_pct is None and prev:
        out.change_pct = (out.price / prev - 1) * 100
    if note:
        out.error = note
    return out


def fetch_all(insts: list[Instrument], label: str, sessions: int, client=None, market: str = "IN") -> list[SymbolData]:
    with ThreadPoolExecutor(max_workers=min(6, max(1, len(insts)))) as pool:
        return list(pool.map(lambda i: fetch_symbol(i, label, sessions, client, market), insts))


def fetch_holdings(client) -> pd.DataFrame:
    """Holdings joined with live LTP. Raises on API errors."""
    holdings = (client.get_holdings_for_user(timeout=10) or {}).get("holdings") or []
    if not holdings:
        return pd.DataFrame()
    holdings = [h for h in holdings if isinstance(h, dict)]
    symbols = [h["trading_symbol"] for h in holdings if h.get("trading_symbol")]
    ltp: dict = {}
    for i in range(0, len(symbols), 50):
        chunk = tuple(f"NSE_{s}" for s in symbols[i:i + 50])
        try:
            ltp.update(client.get_ltp(segment=client.SEGMENT_CASH, exchange_trading_symbols=chunk) or {})
        except Exception:
            pass
    rows = []
    for h in holdings:
        sym = h.get("trading_symbol")
        qty, avg = float(h.get("quantity") or 0), float(h.get("average_price") or 0)
        last = ltp.get(f"NSE_{sym}") if sym else None
        invested = qty * avg
        current = qty * last if last is not None else None
        rows.append({
            "Symbol": sym or h.get("isin") or "(no symbol)", "Charts": bool(sym), "Qty": qty, "Avg": avg, "LTP": last,
            "Invested": invested, "Current": current,
            "P&L": current - invested if current is not None else None,
            "P&L %": (current / invested - 1) * 100 if current is not None and invested else None,
        })
    return pd.DataFrame(rows)
