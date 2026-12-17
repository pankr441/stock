"""Tradable index-option contracts from Groww's public instruments file (no login, no API permission needed).

Gives expiries, exchange trading symbols, lot size and the exchange freeze quantity (maximum order size) for NIFTY, BANKNIFTY
and SENSEX options. Used when Groww's own expiry / option-chain endpoints refuse access (HTTP 403) and to size orders correctly.
The 22 MB file is filtered once a day and cached under data/.
"""
import io
import threading
import time
from datetime import date
from pathlib import Path

import pandas as pd
import requests

URL = "https://growwapi-assets.groww.in/instruments/instrument.csv"
UNDERLYINGS = {"NIFTY", "BANKNIFTY", "SENSEX"}
_COLS = ["exchange", "trading_symbol", "instrument_type", "segment", "underlying_symbol", "expiry_date", "strike_price", "lot_size", "freeze_quantity"]
_DIR = Path(__file__).parent / "data"

_lock = threading.Lock()
_cache: dict = {}
_retry_after = 0.0


class ContractsUnavailable(Exception):
    pass


def _load(today: date) -> pd.DataFrame:
    global _retry_after
    with _lock:
        if today in _cache:
            return _cache[today]
        if time.time() < _retry_after:
            raise ContractsUnavailable("Groww's instruments list is unavailable (will retry shortly)")
        path = _DIR / f"fno_contracts_{today:%Y%m%d}.csv"
        try:
            if path.exists():
                df = pd.read_csv(path, dtype=str)
            else:
                r = requests.get(URL, timeout=90)
                r.raise_for_status()
                raw = pd.read_csv(io.BytesIO(r.content), dtype=str, usecols=_COLS)
                df = raw[(raw["segment"] == "FNO") & raw["instrument_type"].isin(["CE", "PE"]) & raw["underlying_symbol"].isin(UNDERLYINGS)].copy()
                _DIR.mkdir(exist_ok=True)
                for old in _DIR.glob("fno_contracts_*.csv"):
                    old.unlink(missing_ok=True)
                df.to_csv(path, index=False)
        except Exception as exc:
            _retry_after = time.time() + 300
            raise ContractsUnavailable(f"Could not load Groww's instruments list: {exc}") from exc
        df["strike"] = df["strike_price"].astype(float)
        _cache.clear()
        _cache[today] = df
        return df


def _rows(underlying: str, exchange: str, today: date) -> pd.DataFrame:
    df = _load(today)
    return df[(df["underlying_symbol"] == underlying) & (df["exchange"] == exchange)]


def expiries(underlying: str, today: date, n: int = 4, exchange: str = "NSE") -> list[date]:
    rows = _rows(underlying, exchange, today)
    return sorted(e for e in (date.fromisoformat(x) for x in rows["expiry_date"].dropna().unique()) if e >= today)[:n]


def symbols(underlying: str, expiry: date, today: date, exchange: str = "NSE") -> dict:
    """{(strike, 'CE'|'PE'): trading_symbol} for one expiry."""
    rows = _rows(underlying, exchange, today)
    rows = rows[rows["expiry_date"] == expiry.isoformat()]
    return {(float(k), t): s for k, t, s in zip(rows["strike"], rows["instrument_type"], rows["trading_symbol"])}


def lot_size(underlying: str, today: date, exchange: str = "NSE") -> int | None:
    return _first_int(underlying, today, exchange, "lot_size")


def freeze_qty(underlying: str, today: date, exchange: str = "NSE") -> int | None:
    """Largest quantity the exchange accepts in one order."""
    return _first_int(underlying, today, exchange, "freeze_quantity")


def names_from(df: pd.DataFrame) -> list[tuple[str, str, int]]:
    """Unique F&O underlyings: (symbol, exchange, lot size). NSE wins when a name is listed twice."""
    need = {"segment", "instrument_type", "underlying_symbol", "exchange", "lot_size"}
    if not need <= set(df.columns):
        return []
    sub = df[(df["segment"] == "FNO") & df["instrument_type"].isin(["CE", "PE"])].dropna(subset=["underlying_symbol"])
    best: dict[str, tuple[str, int]] = {}
    for sym, exch, lot in zip(sub["underlying_symbol"], sub["exchange"], sub["lot_size"]):
        sym, exch = str(sym), str(exch)
        try:
            n = int(float(lot))
        except (TypeError, ValueError):
            n = 0
        prev = best.get(sym)
        if prev is None or (prev[0] != "NSE" and exch == "NSE"):
            best[sym] = (exch, n)
    return [(sym, exch, n) for sym, (exch, n) in best.items()]


def fno_names(today: date | None = None) -> list[tuple[str, str, int]]:
    """Every Indian F&O underlying from Groww's instruments file. Empty when the file cannot be loaded."""
    today = today or date.today()
    global _retry_after
    with _lock:
        hit = _cache.get(("names", today))
        if hit is not None:
            return hit
        if time.time() < _retry_after:
            return []
        path = _DIR / f"fno_names_{today:%Y%m%d}.csv"
        try:
            if path.exists():
                df = pd.read_csv(path, dtype=str)
            else:
                r = requests.get(URL, timeout=90)
                r.raise_for_status()
                raw = pd.read_csv(io.BytesIO(r.content), dtype=str, usecols=["exchange", "instrument_type", "segment", "underlying_symbol", "lot_size"])
                df = pd.DataFrame(names_from(raw), columns=["underlying_symbol", "exchange", "lot_size"])
                _DIR.mkdir(exist_ok=True)
                for old in _DIR.glob("fno_names_*.csv"):
                    old.unlink(missing_ok=True)
                df.to_csv(path, index=False)
        except Exception:
            _retry_after = time.time() + 300
            return []
        rows = [(str(s), str(e), int(float(n))) for s, e, n in zip(df["underlying_symbol"], df["exchange"], df["lot_size"])]
        _cache[("names", today)] = rows
        return rows


_EQ_FALLBACK = ("RELIANCE", "TCS", "HDFCBANK", "INFY", "ICICIBANK", "SBIN", "ITC", "AXISBANK", "LT", "BHARTIARTL")


def equity_from(df: pd.DataFrame) -> list[str]:
    """NSE cash shares (not options). Sorted trading symbols."""
    need = {"segment", "instrument_type", "exchange", "trading_symbol"}
    if not need <= set(df.columns):
        return []
    sub = df[(df["segment"] == "CASH") & (df["instrument_type"] == "EQ") & (df["exchange"] == "NSE")]
    if "series" in sub.columns:
        series = sub["series"].fillna("EQ")
        sub = sub[series.isin(["EQ", "BE"])]
    return sorted({str(s) for s in sub["trading_symbol"].dropna() if str(s).strip()})


def equity_names(today: date | None = None) -> list[str]:
    """NSE stock symbols from Groww's instruments file. A short list when the file cannot be loaded."""
    today = today or date.today()
    global _retry_after
    with _lock:
        hit = _cache.get(("equity", today))
        if hit is not None:
            return hit
        if time.time() < _retry_after:
            return list(_EQ_FALLBACK)
        path = _DIR / f"eq_names_{today:%Y%m%d}.csv"
        try:
            if path.exists():
                df = pd.read_csv(path, dtype=str)
                rows = [str(s) for s in df["trading_symbol"].dropna()]
            else:
                r = requests.get(URL, timeout=90)
                r.raise_for_status()
                raw = pd.read_csv(io.BytesIO(r.content), dtype=str, usecols=lambda c: c in {"exchange", "trading_symbol", "instrument_type", "segment", "series"})
                rows = equity_from(raw)
                _DIR.mkdir(exist_ok=True)
                for old in _DIR.glob("eq_names_*.csv"):
                    old.unlink(missing_ok=True)
                pd.DataFrame({"trading_symbol": rows}).to_csv(path, index=False)
        except Exception:
            _retry_after = time.time() + 300
            return list(_EQ_FALLBACK)
        _cache[("equity", today)] = rows or list(_EQ_FALLBACK)
        return _cache[("equity", today)]


def _first_int(underlying: str, today: date, exchange: str, col: str) -> int | None:
    try:
        rows = _rows(underlying, exchange, today)
        v = rows.sort_values("expiry_date")[col].dropna()
        return int(float(v.iloc[0])) if len(v) else None
    except (ContractsUnavailable, ValueError):
        return None
