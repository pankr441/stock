"""Live watchlist: auto-refreshing candlestick grid. No button needed."""
import streamlit as st

from charts import live_candle_chart
from instruments import default_watchlist, presets, stock
from live import INTERVALS, fetch_all, market_status, now_in
from markets import MARKETS
from ui_kit import plot

REFRESH_OPTIONS = {"5 s": 5, "10 s": 10, "15 s": 15, "30 s": 30, "60 s": 60, "Off": None}


def _mk() -> str:
    return st.session_state.get("market_key", "IN")


def _options(market: str) -> dict:
    opts = dict(presets(market))
    for sym in st.session_state.get("custom_symbols", []):
        opts.setdefault(sym, stock(sym, market=market))
    return opts


def add_to_watchlist(symbols: list[str]) -> None:
    """Add trading symbols to the watchlist (safe to call from widget callbacks)."""
    ss = st.session_state
    market = _mk()
    custom = ss.setdefault("custom_symbols", [])
    watch = ss.setdefault("watch", default_watchlist(market))
    known = presets(market)
    for raw in symbols:
        if not isinstance(raw, str) or not raw.strip():      # holdings without a trading symbol (some funds / bonds) cannot be charted
            continue
        sym = stock(raw, market=market).trading_symbol
        if not sym:
            continue
        if sym not in known and sym not in custom:
            custom.append(sym)
        if sym not in watch:
            watch.append(sym)


def _add_from_input() -> None:
    raw = st.session_state.get("lv_add", "")
    if raw.strip():
        add_to_watchlist([raw])
    st.session_state["lv_add"] = ""


def render(market: str = "IN") -> None:
    ss = st.session_state
    spec = MARKETS[market]
    cur = spec.currency
    client = ss.get("groww") if market == "IN" else None
    ss.setdefault("watch", default_watchlist(market))
    options = _options(market)
    ss["watch"] = [w for w in ss["watch"] if w in options]

    with st.container(border=True):
        a, b, c, d = st.columns([4, 1.3, 1.3, 1.3])
        selected = a.multiselect("Watchlist", list(options), key="watch")
        label = b.selectbox("Candle", list(INTERVALS), index=1, key="lv_interval")
        iv = INTERVALS[label]
        sessions = c.selectbox("Sessions", iv.session_options, index=min(1, len(iv.session_options) - 1),
                               key=f"lv_sessions_{label}", help="Trading days of history (rows for daily candles)")
        refresh = d.selectbox("Auto-refresh", list(REFRESH_OPTIONS), index=1, key="lv_refresh")
        e, f = st.columns([3, 1])
        e.text_input("Add symbol", key="lv_add", on_change=_add_from_input,
                     placeholder="e.g. SBIN, ITC, ZOMATO — press Enter" if market == "IN" else "e.g. AMD, NFLX, COST — press Enter")
        per_row = f.selectbox("Charts per row", [1, 2, 3], index=1, key="lv_per_row")

    if not selected:
        st.info("Pick at least one instrument in the watchlist.")
        return

    insts = [options[s] for s in selected]
    every = REFRESH_OPTIONS[refresh]

    @st.fragment(run_every=f"{every}s" if every else None)
    def live_grid() -> None:
        results = fetch_all(insts, label, sessions, client, market)
        is_open, status = market_status(market)
        sources = {r.source for r in results if r.source}
        src = "🟢 Groww live" if sources == {"Groww"} else "🟡 Yahoo Finance (may be delayed)"
        st.caption(f"{'🟢' if is_open else '🔴'} {status} · {src} · "
                   f"updated {now_in(market):%H:%M:%S} {spec.tz_label}" + (f" · refreshing every {every}s" if every else ""))

        # Price strip
        for start in range(0, len(results), 6):
            row = results[start:start + 6]
            for col, r in zip(st.columns(6), row):
                if r.price is None:
                    col.metric(r.inst.name, "—")
                else:
                    pct = f"{r.change_pct:+.2f}%" if r.change_pct is not None else None
                    col.metric(r.inst.name, f"{cur}{r.price:,.2f}", delta=pct)

        # Candle grid
        for start in range(0, len(results), per_row):
            for col, r in zip(st.columns(per_row), results[start:start + per_row]):
                with col:
                    if r.df is None or r.df.empty:
                        st.warning(f"{r.inst.name}: {r.error or 'no data'}")
                        continue
                    if r.error:
                        st.caption(f"⚠️ {r.inst.name}: {r.error}")
                    prev = r.price / (1 + r.change_pct / 100) if r.change_pct is not None else None
                    fig = live_candle_chart(r.df, f"{r.inst.name} · {r.source}", not iv.daily, prev,
                                            height=340 if per_row > 1 else 460, session=(spec.open, spec.close), currency=cur)
                    plot(fig, key=f"live_{r.inst.name}")

    live_grid()
