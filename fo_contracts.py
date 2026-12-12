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


def _first_int(underlying: str, today: date, exchange: str, col: str) -> int | None:
    try:
        rows = _rows(underlying, exchange, today)
        v = rows.sort_values("expiry_date")[col].dropna()
        return int(float(v.iloc[0])) if len(v) else None
    except (ContractsUnavailable, ValueError):
        return None
