"""Stocks page: normal NSE shares on Groww, separate from F&O.

Delivery (CNC) stays in holdings. Intraday (MIS) is for the same day. Every order needs the 4-digit Groww PIN.
The chart is the same candle graph as F&O, drawn for the selected share.
"""
import time
from dataclasses import replace

import streamlit as st

from analysis import analyze
from data_provider import cached_recent, client_token, market_open
from fo_broker import GrowwBroker
from fo_contracts import equity_names
from fo_view import get_board
from groww_panel import groww_pin_ready, save_groww_pin, verify_groww_pin
from live import fetch_holdings
from live_stream import feed_status, get_hub, tick_candles
from markets import build_config, custom_underlying
from tv_chart import chart_show, render_tv_chart, tv_payload
from ui_kit import esc, kpi, md

_CSS = """<style>
.st-key-stk_buy button{background:#00b386!important;border-color:#00b386!important;color:#fff!important;font-weight:700}
.st-key-stk_sell button{background:#eb5b3c!important;border-color:#eb5b3c!important;color:#fff!important;font-weight:700}
.stk-px{font-size:1.45rem;font-weight:700;margin:0 0 .2rem}
.stk-px .up{color:#00b386}.stk-px .dn{color:#eb5b3c}
.gp-card{border:1px solid var(--line);border-radius:12px;padding:10px 12px;margin:.45rem 0;background:var(--panel)}
.gp-card .top{display:flex;justify-content:space-between;gap:8px;align-items:center}
.gp-card .sym{font-weight:800}
.gp-card .meta{color:var(--mut);font-size:.8rem;margin-top:4px}
.gp-card .pnl.up{color:#00b386;font-weight:800;text-align:right}
.gp-card .pnl.dn{color:#eb5b3c;font-weight:800;text-align:right}
.gp-badge{display:inline-block;border-radius:6px;padding:0 6px;font-size:.72rem;font-weight:800}
.gp-badge.buy{background:rgba(0,179,134,.14);color:#00b386}
.gp-badge.sell{background:rgba(235,91,60,.14);color:#eb5b3c}
</style>"""


def _digits(text: str) -> str:
    return "".join(ch for ch in str(text) if ch.isdigit())


def _pin_ok() -> bool:
    pin = _digits(st.session_state.get("stk_pin", ""))
    if not groww_pin_ready():
        again = _digits(st.session_state.get("stk_pin2", ""))
        if len(pin) == 4 and pin == again:
            save_groww_pin(pin)
            return True
        st.error("Enter the same 4-digit Groww PIN in both boxes. No order was sent.")
        return False
    if not verify_groww_pin(pin):
        st.error("Groww PIN did not match. No order was sent.")
        return False
    return True


def _cfg(ctx, symbol: str):
    cfg = build_config(ctx.market, custom_underlying(ctx.market, symbol))
    return replace(cfg, data=replace(cfg.data, name=symbol, use_futures_volume=False))


def _chart(ctx, client, symbol: str, show: dict) -> None:
    """Candle chart for this share. Refreshes on its own so the rest of the page stays put."""
    @st.fragment(run_every="5s")
    def body() -> None:
        cfg = _cfg(ctx, symbol)
        try:
            a = analyze(ctx.pref, client_token(client), ctx.interval, cfg, _client=client)
        except Exception as exc:
            st.session_state["stk_px"] = None
            st.error(f"Chart unavailable: {exc}")
            return
        hub, is_open = get_hub(), market_open(cfg.data)
        key = f"groww:{symbol}"
        if is_open and client is not None:
            hub.watch_groww(key, client, "NSE", symbol)
        now_ts = time.time()
        ticks = hub.ticks(key, since=now_ts - 8 * 3600) if is_open else []
        last = hub.last(key) if is_open else None
        status, detail = feed_status(last.ts if last else None, is_open, now_ts, bool(hub.error(key)))
        seed = a.forming.iloc[-1] if len(a.forming) else None
        extra = tick_candles(ticks, a.interval_min, cfg.data, after=a.d.index[-1], forming_seed=seed)
        if extra.empty and len(a.forming):
            extra = a.forming[["Open", "High", "Low", "Close"]]
        price = last.price if last else a.price
        st.session_state["stk_px"] = price
        try:
            minutes = cached_recent(ctx.pref, client_token(client), "1m", 1200, cfg.data, _client=client).df
        except Exception:
            minutes = None
        chg = price - a.prev_close
        pct = chg / a.prev_close * 100 if a.prev_close else 0.0
        tone = "up" if chg >= 0 else "dn"
        md(f'<div class="stk-px">{esc(symbol)} &nbsp; ₹<span id="fo-live-px">{price:,.2f}</span> &nbsp; '
           f'<span id="fo-live-ch" data-prev="{a.prev_close or 0}" class="{tone}">{chg:+,.2f} ({pct:+.2f}%)</span></div>')
        quote_url = get_board().watch(client, "NSE", symbol, []) if client is not None else ""
        plan = a.decision.plan if status in ("LIVE", "QUIET") else None
        render_tv_chart(tv_payload(
            a.d, extra, cfg, a.interval_min, a.levels, plan, a.decision.signal_time, price, a.prev_close,
            ctx.view.get("bars", 150), height=470, minutes=minutes, quote_url=quote_url, index_symbol=symbol, show=show,
        ), key=f"stk_tv_{symbol}")
        if detail:
            st.caption(detail)
    body()


def _ticket(client, symbol: str, ltp: float | None) -> None:
    st.caption("Delivery keeps the shares in Holdings. Intraday is only for today.")
    delivery = st.radio("Product", ["Delivery", "Intraday"], horizontal=True, key="stk_product") == "Delivery"
    qty = int(st.number_input("Quantity", min_value=1, max_value=100_000, step=1, key="stk_qty"))
    otype = st.radio("Type", ["MARKET", "LIMIT"], horizontal=True, key="stk_type")
    price = None
    if otype == "LIMIT":
        price = float(st.number_input("Price", min_value=0.05, max_value=1_000_000.0, value=float(ltp or 1), step=0.05, key="stk_price"))
    st.text_input("Groww PIN", type="password", key="stk_pin", max_chars=4, help="The 4-digit PIN you use to open Groww.")
    if not groww_pin_ready():
        st.text_input("Enter the PIN again", type="password", key="stk_pin2", max_chars=4)
    cost = (price if price else ltp or 0) * qty
    st.caption(f"About ₹{cost:,.0f}" if cost else "Price unavailable, so the cost is not shown.")
    b = st.columns(2)
    with b[0], st.container(key="stk_buy"):
        buy = st.button("BUY", width="stretch")
    with b[1], st.container(key="stk_sell"):
        sell = st.button("SELL", width="stretch")
    if not (buy or sell):
        return
    if not _pin_ok():
        return
    broker = GrowwBroker(client, segment=client.SEGMENT_CASH)
    try:
        oid = broker.place(symbol, "BUY" if buy else "SELL", qty, otype, price, "CNC" if delivery else "MIS")
    except Exception as exc:
        st.error(f"Order failed: {exc}")
        return
    st.success(f"{'Bought' if buy else 'Sold'} {qty} {symbol}. Order {oid}.")


def _holdings(client) -> None:
    try:
        df = fetch_holdings(client)
    except Exception as exc:
        st.error(f"Could not load holdings: {exc}")
        return
    if df.empty:
        st.info("No shares in your Groww holdings.")
        return
    invested, current = float(df["Invested"].sum()), df["Current"].sum(min_count=1)
    c = st.columns(2)
    if current == current:
        pnl = float(current) - invested
        kpi(c[0], "Current value", f"₹{float(current):,.0f}")
        kpi(c[1], "P&L", f"₹{pnl:,.0f}", f"{pnl / invested * 100:+.2f}%" if invested else "", "up" if pnl >= 0 else "down")
    for _, row in df.iterrows():
        pnl, last = row["P&L"], row["LTP"]
        missing = pnl is None or pnl != pnl
        tone = "flat" if missing else "up" if pnl >= 0 else "dn"
        pnl_txt = "—" if missing else f"₹{pnl:,.0f}"
        ltp = "—" if last is None or last != last else f"₹{last:,.2f}"
        md(f'<div class="gp-card"><div class="top"><div class="sym">{esc(row["Symbol"])}</div>'
           f'<div class="pnl {tone}">{esc(pnl_txt)}</div></div>'
           f'<div class="meta">Qty {row["Qty"]:g} · Avg ₹{row["Avg"]:,.2f} · LTP {esc(ltp)}</div></div>')


def _orders(client) -> None:
    broker = GrowwBroker(client, segment=client.SEGMENT_CASH)
    try:
        orders = broker.orders()
    except Exception as exc:
        st.error(f"Could not load orders: {exc}")
        return
    if not orders:
        st.info("No stock orders yet today.")
        return
    for i, o in enumerate(orders):
        side = "buy" if str(o.side).upper() == "BUY" else "sell"
        open_ = str(o.status).upper() == "OPEN"
        card = (f'<div class="gp-card"><div class="top"><div class="sym">{esc(o.symbol)}</div>'
                f'<span class="gp-badge {side}">{esc(o.side)}</span></div>'
                f'<div class="meta">Qty {int(o.qty)} · {esc(o.order_type)} · {esc(o.status)}'
                + (f' · ₹{o.price:,.2f}' if o.price else "") + "</div></div>")
        if open_:
            left, right = st.columns([4, 1])
            with left:
                md(card)
            with right:
                if st.button("Cancel", key=f"stk_oc_{i}_{o.order_id}", width="stretch"):
                    try:
                        broker.cancel(o.order_id)
                        st.toast(f"Cancelled {o.symbol}")
                        st.rerun()
                    except Exception as exc:
                        st.toast(f"Cancel failed: {exc}")
        else:
            md(card)


def _positions(client) -> None:
    broker = GrowwBroker(client, segment=client.SEGMENT_CASH)
    try:
        rows = broker.positions()
        ltps = broker.ltp([p.symbol for p in rows]) if rows else {}
    except Exception as exc:
        st.error(f"Could not load positions: {exc}")
        return
    if not rows:
        st.info("No intraday stock positions.")
        return
    for p in rows:
        ltp = ltps.get(p.symbol, p.avg)
        pnl = (ltp - p.avg) * p.qty
        tone = "up" if pnl >= 0 else "dn"
        md(f'<div class="gp-card"><div class="top"><div class="sym">{esc(p.symbol)}</div>'
           f'<div class="pnl {tone}">₹{pnl:,.0f}</div></div>'
           f'<div class="meta">{esc(p.product)} · Qty {p.qty:g} · Avg ₹{p.avg:,.2f} · LTP ₹{ltp:,.2f}</div></div>')


def render(ctx) -> None:
    md(_CSS)
    client = st.session_state.get("groww")
    if client is None:
        st.info("Connect your Groww account from the sidebar to buy and sell shares.")
        return
    names = equity_names()
    if "stk_sym" not in st.session_state or st.session_state["stk_sym"] not in names:
        st.session_state["stk_sym"] = "RELIANCE" if "RELIANCE" in names else names[0]
    symbol = st.selectbox("Stock", names, key="stk_sym")
    show = chart_show(f"stk_{symbol}", _cfg(ctx, symbol).indicators.ema_periods)
    _chart(ctx, client, symbol, show)
    ltp = st.session_state.get("stk_px")
    left, right = st.columns([1, 1.15], gap="small")
    with left:
        with st.container(border=True):
            _ticket(client, symbol, ltp)
    with right:
        with st.container(border=True):
            hold, orders, pos = st.tabs(["Holdings", "Orders", "Positions"])
            with hold:
                _holdings(client)
            with orders:
                _orders(client)
            with pos:
                _positions(client)
    st.caption("These are real Groww orders for normal shares. F&O stays on the F&O Trading page.")
