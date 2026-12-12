"""HTTP helpers for the Market Intelligence data layer (no Streamlit here; caching happens in the page).

NSE's public website API needs a browser-like session. It is created lazily, shared across threads, refreshed when it
expires, and every failure is raised as `SourceError` with a plain-English reason so the page can say what is missing.
"""
import threading
import time

import requests

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
      "Chrome/124.0 Safari/537.36")
NSE = "https://www.nseindia.com"
_HEADERS = {"User-Agent": UA, "Accept": "application/json,text/plain,*/*", "Accept-Language": "en-US,en;q=0.9",
            "Referer": NSE + "/"}

_lock = threading.Lock()
_nse: dict = {"s": None, "t": 0.0}


class SourceError(Exception):
    """A data source could not be read. The message is shown to the user as-is."""


def _new_nse_session() -> requests.Session:
    s = requests.Session()
    s.headers.update(_HEADERS)
    try:
        s.get(f"{NSE}/api/marketStatus", timeout=20)      # primes the cookies the other endpoints require
    except requests.RequestException as exc:
        raise SourceError(f"NSE website is not reachable ({type(exc).__name__})") from exc
    return s


def nse_session(max_age: float = 600.0, force: bool = False) -> requests.Session:
    with _lock:
        if force or _nse["s"] is None or time.time() - _nse["t"] > max_age:
            _nse["s"], _nse["t"] = _new_nse_session(), time.time()
        return _nse["s"]


def nse_json(path: str, params: dict | None = None, timeout: float = 30.0):
    """GET a JSON endpoint on nseindia.com (one retry with a fresh session if the cookies were rejected)."""
    last = ""
    for attempt in range(2):
        s = nse_session(force=attempt > 0)
        try:
            r = s.get(f"{NSE}{path}", params=params, timeout=timeout)
        except requests.RequestException as exc:
            last = f"{type(exc).__name__}"
            continue
        if r.status_code == 200:
            try:
                return r.json()
            except ValueError:
                last = "response was not JSON"
                continue
        last = f"HTTP {r.status_code}"
    raise SourceError(f"NSE {path.split('?')[0]} failed ({last})")


def nse_text(url: str, timeout: float = 45.0) -> str:
    """GET a text/CSV file from NSE's archive host."""
    s = nse_session()
    try:
        r = s.get(url, timeout=timeout)
    except requests.RequestException as exc:
        raise SourceError(f"NSE archive not reachable ({type(exc).__name__})") from exc
    if r.status_code != 200:
        raise SourceError(f"NSE archive returned HTTP {r.status_code}")
    return r.text


def get_json(url: str, timeout: float = 20.0, **kw):
    try:
        r = requests.get(url, headers={"User-Agent": UA}, timeout=timeout, **kw)
    except requests.RequestException as exc:
        raise SourceError(f"{url.split('/')[2]} not reachable ({type(exc).__name__})") from exc
    if r.status_code != 200:
        raise SourceError(f"{url.split('/')[2]} returned HTTP {r.status_code}")
    try:
        return r.json()
    except ValueError as exc:
        raise SourceError(f"{url.split('/')[2]} did not return JSON") from exc


def get_text(url: str, timeout: float = 20.0) -> str:
    try:
        r = requests.get(url, headers={"User-Agent": UA}, timeout=timeout)
    except requests.RequestException as exc:
        raise SourceError(f"{url.split('/')[2]} not reachable ({type(exc).__name__})") from exc
    if r.status_code != 200:
        raise SourceError(f"{url.split('/')[2]} returned HTTP {r.status_code}")
    return r.text
