"""Left panel: Groww login (official Trade API) and live holdings.

The login survives a browser refresh: the connected client is kept in the server process, and (if you tick "Remember")
the credentials are stored in Windows Credential Manager so a fresh start or the daily 6 AM token expiry logs in again by itself.
"""
import json
import socket
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import streamlit as st

from live import fetch_holdings
from live_view import add_to_watchlist

API_KEY_FLOW = "API key + secret (daily approval)"
TOTP_FLOW = "TOTP token (no expiry)"
_FIELDS = ("g_key", "g_secret", "g_totp_secret")
_SERVICE, _USER = "market-signals-groww", "login"
_IST = ZoneInfo("Asia/Kolkata")


def _groww_on_ipv4() -> None:
    """Groww checks the address an order comes from. This PC also has IPv6, and requests prefers it, so an order left as a different address than the IPv4 saved on the API key."""
    orig = getattr(socket, "_groww_getaddrinfo", None)
    if orig is None:
        orig = socket.getaddrinfo
        socket._groww_getaddrinfo = orig  # type: ignore[attr-defined]

    def _gai(host, port, family=0, type=0, proto=0, flags=0):
        name = host.decode() if isinstance(host, (bytes, bytearray)) else host
        if name and str(name).endswith("groww.in"):
            family = socket.AF_INET
        return orig(host, port, family, type, proto, flags)

    socket.getaddrinfo = _gai


_groww_on_ipv4()


# ----------------------------------------------------------------------------- saved credentials (Windows Credential Manager)
def keyring_available() -> bool:
    try:
        import keyring  # noqa: F401
        return True
    except ImportError:
        return False


def _saved() -> dict | None:
    try:
        import keyring

        raw = keyring.get_password(_SERVICE, _USER)
        return json.loads(raw) if raw else None
    except Exception:
        return None


def _save(creds: dict) -> str:
    try:
        import keyring

        keyring.set_password(_SERVICE, _USER, json.dumps(creds))
        return ""
    except Exception as exc:
        return f"Could not save the login: {exc}"


def forget_saved() -> None:
    try:
        import keyring

        keyring.delete_password(_SERVICE, _USER)
    except Exception:
        pass


# ----------------------------------------------------------------------------- login
@st.cache_resource
def _shared() -> dict:
    """One per server process: lets a browser refresh (a new session) reuse the connected client."""
    return {}


def _token_fresh(at: datetime | None) -> bool:
    """Groww access tokens expire at 06:00 IST every day."""
    if at is None:
        return False
    now = datetime.now(_IST).replace(tzinfo=None)
    last_reset = now.replace(hour=6, minute=0, second=0, microsecond=0)
    if now < last_reset:
        last_reset -= timedelta(days=1)
    return at >= last_reset


def _authenticate(method: str, key: str, secret: str):
    from growwapi import GrowwAPI

    if method == TOTP_FLOW:
        import pyotp

        token = GrowwAPI.get_access_token(api_key=key, totp=pyotp.TOTP(secret.replace(" ", "").strip()).now())
    else:
        token = GrowwAPI.get_access_token(api_key=key, secret=secret.strip())
    return GrowwAPI(token)


def _publish(client) -> None:
    st.session_state["groww"] = client
    _shared().update(client=client, at=datetime.now(_IST).replace(tzinfo=None))


_PIN_USER = "live-pin"


def _digits(pin: str) -> str:
    return "".join(ch for ch in (pin or "") if ch.isdigit())


def _pin_hash(pin: str) -> str:
    import hashlib
    return hashlib.sha256(f"{_SERVICE}:{pin}".encode()).hexdigest()


def _stored_pin_hash() -> str:
    if h := _shared().get("pin_hash"):
        return str(h)
    try:
        import keyring
        return keyring.get_password(_SERVICE, _PIN_USER) or ""
    except Exception:
        return ""


def groww_pin_ready() -> bool:
    """True once a 4-digit Groww PIN has been saved on this computer."""
    return bool(_stored_pin_hash())


def save_groww_pin(pin: str) -> bool:
    code = _digits(pin)
    if len(code) != 4:
        return False
    h = _pin_hash(code)
    _shared()["pin_hash"] = h
    try:
        import keyring
        keyring.set_password(_SERVICE, _PIN_USER, h)
    except Exception:
        pass
    return True


def verify_groww_pin(pin: str) -> bool:
    """True when `pin` is the saved 4-digit Groww PIN."""
    import hmac
    code = _digits(pin)
    stored = _stored_pin_hash()
    if len(code) != 4 or not stored:
        return False
    return hmac.compare_digest(stored, _pin_hash(code))


def restore_session() -> None:
    """Once per browser session: reuse the server's connected client, else log in from saved credentials."""
    ss = st.session_state
    if "groww" in ss or ss.get("g_restored"):
        return
    ss["g_restored"] = True
    shared = _shared()
    if shared.get("client") is not None and _token_fresh(shared.get("at")):
        ss["groww"] = shared["client"]
        return
    creds = _saved()
    if creds:
        try:
            _publish(_authenticate(creds["method"], creds["key"], creds["secret"]))
            ss["g_auto"] = True
        except Exception as exc:
            ss["groww_error"] = f"Saved login failed: {str(exc) or exc.__class__.__name__}"


def _connect() -> None:
    """Button callback: authenticate, keep only the client in memory, wipe the typed secrets."""
    ss = st.session_state
    method = ss.get("g_method")
    key = ss.get("g_key", "").strip()
    secret = ss.get("g_totp_secret", "") if method == TOTP_FLOW else ss.get("g_secret", "")
    try:
        _publish(_authenticate(method, key, secret))
        ss.pop("groww_error", None)
        ss.pop("g_save_error", None)
        if ss.get("g_remember"):
            if err := _save({"method": method, "key": key, "secret": secret}):
                ss["g_save_error"] = err
    except Exception as exc:
        ss["groww_error"] = str(exc) or exc.__class__.__name__
    for f in _FIELDS:
        ss[f] = ""


def _disconnect() -> None:
    st.session_state.pop("groww", None)
    st.session_state.pop("g_auto", None)
    _shared().clear()


def _forget() -> None:
    forget_saved()
    st.session_state["g_forgot"] = True


def _login_form() -> None:
    st.caption("Uses Groww's official Trade API. Your Groww password is never needed.")
    st.radio("Login method", [API_KEY_FLOW, TOTP_FLOW], key="g_method")
    totp = st.session_state.get("g_method") == TOTP_FLOW
    st.text_input("TOTP token" if totp else "API key", type="password", key="g_key")
    if totp:
        st.text_input("TOTP secret", type="password", key="g_totp_secret")
    else:
        st.text_input("API secret", type="password", key="g_secret")
    st.checkbox("Remember on this computer", key="g_remember", disabled=not keyring_available(),
                help="Stores the key in Windows Credential Manager (encrypted by Windows, tied to your Windows account) so a refresh, restart "
                     "or the daily token expiry logs in automatically. TOTP login can renew by itself; API key + secret still needs "
                     "the daily approval on Groww." if keyring_available() else "Install the 'keyring' package to enable this.")
    st.button("🔐 Connect to Groww", type="primary", width="stretch", on_click=_connect)
    if err := st.session_state.get("g_save_error"):
        st.warning(err)
    if err := st.session_state.get("groww_error"):
        st.error(f"Login failed: {err}")
        st.markdown(
            "**How to get credentials**  \n"
            "1. You need an active [Groww Trading API subscription](https://groww.in/user/profile/trading-apis).  \n"
            "2. Open [Groww Cloud API Keys](https://groww.in/trade-api/api-keys) and log in.  \n"
            "3. **API key + secret:** *Generate API key* (approve it there each day), or  \n"
            "4. **TOTP token:** *Generate TOTP token*, then copy the token and the secret."
        )


def _holdings_view(client) -> None:
    def holdings() -> None:
        try:
            df = fetch_holdings(client)
        except Exception as exc:
            st.error(f"Could not load holdings: {exc}")
            if "auth" in str(exc).lower() or "401" in str(exc) or "expired" in str(exc).lower():
                st.caption("Your session may have expired. Disconnect and log in again.")
            return
        if df.empty:
            st.info("No holdings found in your Groww account.")
            return
        invested, current = df["Invested"].sum(), df["Current"].sum(min_count=1)
        if current == current:  # not NaN
            pnl = current - invested
            c1, c2 = st.columns(2)
            c1.metric("Current value", f"₹{current:,.0f}")
            c2.metric("Total P&L", f"₹{pnl:,.0f}", delta=f"{pnl / invested * 100:+.2f}%")
        st.dataframe(
            df[["Symbol", "Qty", "Avg", "LTP", "P&L", "P&L %"]],
            hide_index=True, width="stretch",
            column_config={
                "Qty": st.column_config.NumberColumn(format="%g"),
                "Avg": st.column_config.NumberColumn(format="₹%.2f"),
                "LTP": st.column_config.NumberColumn(format="₹%.2f"),
                "P&L": st.column_config.NumberColumn(format="₹%.0f"),
                "P&L %": st.column_config.NumberColumn(format="%.2f%%"),
            },
        )
        st.button("➕ Add holdings to live charts", width="stretch",
                  on_click=add_to_watchlist, args=(df.loc[df["Charts"], "Symbol"].tolist(),))

    holdings()


def _test_access() -> None:
    """Button callback: try each Groww data call the app depends on and record the exact result (or error) of each."""
    from datetime import datetime, timedelta

    c = st.session_state.get("groww")
    out = []

    def attempt(label, fn):
        try:
            out.append((label, True, fn()))
        except Exception as exc:
            out.append((label, False, f"{exc.__class__.__name__}: {str(exc)[:300] or 'no message'}"))

    end = datetime.now()
    attempt("Live price (NIFTY)", lambda: f"last price {(c.get_quote(exchange=c.EXCHANGE_NSE, segment=c.SEGMENT_CASH, trading_symbol='NIFTY') or {}).get('last_price')}")
    attempt("Candles, 5 min (NIFTY)", lambda: "%d candles" % len((c.get_historical_candles(
        exchange=c.EXCHANGE_NSE, segment=c.SEGMENT_CASH, groww_symbol="NSE-NIFTY", start_time=(end - timedelta(days=4)).strftime("%Y-%m-%d %H:%M:%S"),
        end_time=end.strftime("%Y-%m-%d %H:%M:%S"), candle_interval=c.CANDLE_INTERVAL_MIN_5) or {}).get("candles") or []))
    attempt("Holdings", lambda: "%d holdings" % len((c.get_holdings_for_user(timeout=10) or {}).get("holdings") or []))
    if hasattr(c, "get_historical_candle_data"):
        attempt("Candles, 5 min, older Groww endpoint (NIFTY)", lambda: "%d candles" % len((c.get_historical_candle_data(
            trading_symbol="NIFTY", exchange=c.EXCHANGE_NSE, segment=c.SEGMENT_CASH, start_time=(end - timedelta(days=4)).strftime("%Y-%m-%d %H:%M:%S"),
            end_time=end.strftime("%Y-%m-%d %H:%M:%S"), interval_in_minutes=5) or {}).get("candles") or []))
    st.session_state["groww_diag"] = out


def render_sidebar() -> None:
    """Compact account box for the sidebar: status, and the login form only when needed."""
    restore_session()
    client = st.session_state.get("groww")
    if client is None:
        with st.expander("🔐 Connect Groww (live India data)", expanded=bool(st.session_state.get("groww_error"))):
            _login_form()
        st.caption("Not connected - Indian market data needs a Groww login.")
    else:
        st.success("🟢 Groww connected" + (" (auto-login)" if st.session_state.get("g_auto") else ""))
        st.caption("If a chart shows no data, press the test: it shows exactly which Groww data call fails and why.")
        st.button("Test Groww data access", on_click=_test_access, width="stretch", key="groww_test_btn")
        for label, ok, detail in st.session_state.get("groww_diag", []):
            (st.success if ok else st.error)(f"{label}: {detail}")
        st.button("Disconnect Groww", on_click=_disconnect, width="stretch")
        if _saved():
            st.caption("Your login is remembered on this computer.")
            st.button("Forget saved login", on_click=_forget, width="stretch", key="groww_forget_btn")
        if st.session_state.pop("g_forgot", False):
            st.toast("Saved Groww login removed from this computer")


def holdings_page() -> None:
    """Full page: live holdings and P&L from the connected Groww account."""
    client = st.session_state.get("groww")
    if client is None:
        st.info("Connect your Groww account from the sidebar (🔐 Connect Groww) to see your holdings here.")
        return
    _holdings_view(client)
