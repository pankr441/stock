"""F&O Trading page: live chart and algo signal on the left, a Groww-style trading panel on the right.

Right panel: option chain with an order ticket, positions with live P&L, orders, funds.
Left: chart, what the algorithm sees right now, algorithm controls (Paper / Live, start / stop, risk limits) and the activity log.
Real orders are only possible after switching to Live and typing the arming phrase; the default is Paper (simulated).
"""
import re
import time
from dataclasses import fields, replace
from datetime import date

import pandas as pd
import streamlit as st

from analysis import analyze
import fo_contracts
from config import INTERVAL_MINUTES, DataConfig
from data_provider import cached_recent, client_token, market_open, now_local
from live_stream import feed_status, get_hub, tick_candles
from fo_algo import HARD_MAX_LOTS, LIVE_PHRASE, AlgoConfig
from fo_broker import GrowwBroker
from fo_engine import AutoTrader, make_analysis_fn, make_chain_fn
from markets import MARKETS, build_config
import oci_view
from options_chain import fetch_chain, list_expiries, moneyness
from tv_chart import render_tv_chart, tv_payload
from ui_kit import esc, kpi, md, pill

LABELS = ("NIFTY 50",)
_D = AlgoConfig()

_CSS = """<style>
.st-key-fo_buy button{background:#00b386!important;border-color:#00b386!important;color:#fff!important;font-weight:700}
.st-key-fo_sell button{background:#eb5b3c!important;border-color:#eb5b3c!important;color:#fff!important;font-weight:700}
.st-key-fo_live button{background:#b91c1c!important;border-color:#b91c1c!important;color:#fff!important;font-weight:700}
.fo-sig{border:1px solid var(--line);border-radius:12px;padding:14px 16px;background:var(--panel2)}
.fo-sig.up{border-color:#00b386;background:rgba(0,179,134,.08)}.fo-sig.dn{border-color:#eb5b3c;background:rgba(235,91,60,.08)}
.fo-sig .h{font-size:1.25rem;font-weight:800}.fo-sig .m{color:var(--mut);font-size:.84rem;margin-top:4px;line-height:1.5}
.fo-warn{border:1px solid #7f1d1d;background:rgba(185,28,28,.12);border-radius:10px;padding:10px 12px;font-size:.82rem;line-height:1.5}
.fo-tag{display:inline-block;padding:1px 8px;border-radius:999px;font-size:.7rem;font-weight:700;letter-spacing:.04em}
.fo-tag.live{background:#b91c1c;color:#fff}.fo-tag.paper{background:#1e3a5f;color:#93c5fd}
.fo-status{border:1px solid var(--line);border-left:4px solid var(--flat);border-radius:12px;padding:12px 16px;background:var(--panel)}
.fo-status.run{border-left-color:var(--up);background:var(--up-bg)}.fo-status.halt{border-left-color:var(--dn);background:var(--dn-bg)}
.fo-status .top{display:flex;gap:10px;align-items:center;font-size:1.02rem}
.fo-status .sub{color:var(--txt2);font-size:.86rem;margin-top:4px;line-height:1.45}
.fo-status .ck{margin-top:8px;display:grid;gap:3px;font-size:.8rem;color:var(--mut)}
.fo-status .ck span{display:inline-block;min-width:92px;font-weight:700;color:var(--txt)}
.fo-status .er{color:var(--dn);font-size:.8rem;margin-top:6px}.fo-status .wn{color:var(--warn);font-size:.8rem;margin-top:6px}
.fo-sum{border:1px solid var(--line);border-radius:12px;padding:6px 16px;background:var(--panel);font-size:.88rem;line-height:1.6;color:var(--txt2)}
.fo-sum p{margin:.55rem 0}.fo-sum b{color:var(--txt)}
</style>"""


@st.cache_resource
def get_trader() -> AutoTrader:
    dc = DataConfig()
    return AutoTrader(lambda: now_local(dc), market_open)


@st.cache_data(ttl=300, show_spinner=False)
def _expiries(token: str, label: str, day: str, _cfg, _client=None) -> list:
    return list_expiries(_client, _cfg, date.fromisoformat(day), 4)


@st.cache_data(ttl=8, show_spinner=False)
def _chain(token: str, label: str, expiry: str, _cfg, _client=None):
    return fetch_chain(_client, _cfg, date.fromisoformat(expiry))


def _underlying(label: str):
    return next(u for u in MARKETS["IN"].underlyings if u.label == label)


def _cfg_for(ctx, label: str):
    """Instrument defaults for this index with the user's indicator / signal / risk settings on top."""
    base = build_config(MARKETS["IN"], _underlying(label))
    c = ctx.cfg
    lot = fo_contracts.lot_size(base.data.groww_trading_symbol, now_local(base.data).date(), base.data.groww_exchange) or base.risk.lot_size
    risk = replace(c.risk, lot_size=lot, atm_premium_pct=base.risk.atm_premium_pct)
    return replace(base, signal=c.signal, indicators=c.indicators, patterns=c.patterns, sr=c.sr, risk=risk, costs=c.costs)


def _algo_cfg(ctx) -> AlgoConfig:
    ss = st.session_state
    names = {f.name for f in fields(AlgoConfig)} - {"underlyings", "interval", "no_entry_after", "square_off", "product", "pref", "poll_s"}
    vals = {n: ss.get(f"fo_{n}", getattr(_D, n)) for n in names}
    return replace(_D, underlyings=LABELS, interval=ctx.interval, pref=ctx.pref, **vals)


def _chain_gate(label: str, direction: str) -> tuple[bool, str]:
    if label != "NIFTY 50":
        return False, f"No option-chain signal for {label}"
    return oci_view.get_service().confirms(direction)


def _inr(x: float, sign: bool = False) -> str:
    return f"{'+' if sign and x > 0 else ''}{'-' if x < 0 else ''}₹{abs(x):,.0f}"


def _tone(x: float) -> str:
    return "up" if x > 0 else "down" if x < 0 else "flat"


# ============================================================================= left: chart, signal, algorithm
def _signal_card(a, label: str, trader: AutoTrader) -> None:
    dec, p = a.decision, a.decision.plan
    snap = trader.snapshot()
    why = snap["checks"].get(label) or snap["checks"].get("*") or ""
    if p:
        up = p.direction == "CE"
        word = "CALL" if up else "PUT"
        md(f'<div class="fo-sig {"up" if up else "dn"}"><div class="h">{"▲" if up else "▼"} BUY {word} signal · score {dec.score:.0f}/100</div>'
           f'<div class="m">Index entry {p.entry:,.2f} · stop-loss {p.stop:,.2f} · target 1 {p.t1:,.2f} · target 2 {p.t2:,.2f}<br>'
           f'Signal candle {dec.signal_time:%H:%M} · {dec.bars_ago} candle(s) ago<br>'
           f'Algo: <b>{esc(why or "waiting for its next check")}</b></div></div>')
    else:
        md(f'<div class="fo-sig"><div class="h">● No trade signal</div><div class="m">Best setup {dec.score:.0f}/100 '
           f'({"bullish" if dec.bull_score >= dec.bear_score else "bearish"} lean). '
           f'{esc(dec.blockers[0]) if dec.blockers else ""}<br>Algo: <b>{esc(why or "watching")}</b></div></div>')


def _chart_block(ctx, label: str, cfg, client, trader: AutoTrader) -> None:
    @st.fragment(run_every=3)
    def body() -> None:
        try:
            bias = oci_view.get_service().option_bias(INTERVAL_MINUTES[ctx.interval]) if label == "NIFTY 50" else None
            a = analyze(ctx.pref, client_token(client), ctx.interval, cfg, _client=client, option_bias=bias)
        except Exception as exc:
            st.error(f"Market data unavailable: {exc}")
            return
        # Same live feed as the Live Signal page: ticks build the forming candle, so the chart moves between candle closes.
        hub, is_open = get_hub(), market_open(cfg.data)
        use_groww = cfg.data.groww_enabled and client is not None and ctx.pref in ("auto", "groww")
        key = f"groww:{cfg.data.groww_trading_symbol}" if use_groww else cfg.data.yahoo_symbol
        if is_open and use_groww:
            hub.watch_groww(key, client, cfg.data.groww_exchange, cfg.data.groww_trading_symbol)
        now_ts = time.time()
        ticks = hub.ticks(key, since=now_ts - 8 * 3600) if is_open and use_groww else []
        last = hub.last(key) if is_open and use_groww else None
        status, detail = feed_status(last.ts if last else None, is_open, now_ts, bool(hub.error(key)))
        seed = a.forming.iloc[-1] if len(a.forming) else None
        extra = tick_candles(ticks, a.interval_min, cfg.data, after=a.d.index[-1], forming_seed=seed)
        if extra.empty and len(a.forming):
            extra = a.forming[["Open", "High", "Low", "Close"]]
        price = last.price if last else a.price
        try:
            minutes = cached_recent(ctx.pref, client_token(client), "1m", 1200, cfg.data, _client=client).df
        except Exception:
            minutes = None
        chg = price - a.prev_close
        pct = chg / a.prev_close * 100 if a.prev_close else 0.0
        st.markdown(f"### {label} &nbsp; ₹{price:,.2f} &nbsp; <span style='color:{'#22c55e' if chg >= 0 else '#ef4444'};font-size:1rem'>"
                    f"{chg:+,.2f} ({pct:+.2f}%)</span> &nbsp; {pill(status, 'up' if status == 'LIVE' else 'warn')}",
                    unsafe_allow_html=True)
        dec = a.decision
        plan = dec.plan if status in ("LIVE", "QUIET") else None
        render_tv_chart(tv_payload(a.d, extra, cfg, a.interval_min, a.levels, plan, dec.signal_time, price, a.prev_close,
                                   ctx.view["bars"], height=470, minutes=minutes), key=f"fo_tv_{label}")
        if detail:
            st.caption(detail)
        _signal_card(a, label, trader)
    body()


PRESETS = {
    "Careful": dict(min_score=75.0, lots=1, max_lots=1, sl_pct=20.0, target_pct=40.0, trail_activate_pct=15.0, trail_pct=10.0,
                    max_trades_per_day=2, max_daily_loss=2000.0, cooldown_min_after_loss=20, use_trailing=True),
    "Balanced": dict(min_score=_D.min_score, lots=_D.lots, max_lots=_D.max_lots, sl_pct=_D.sl_pct, target_pct=_D.target_pct,
                     trail_activate_pct=_D.trail_activate_pct, trail_pct=_D.trail_pct, max_trades_per_day=_D.max_trades_per_day,
                     max_daily_loss=_D.max_daily_loss, cooldown_min_after_loss=_D.cooldown_min_after_loss, use_trailing=_D.use_trailing),
    "Active": dict(min_score=65.0, lots=1, max_lots=3, sl_pct=30.0, target_pct=75.0, trail_activate_pct=25.0, trail_pct=20.0,
                   max_trades_per_day=6, max_daily_loss=5000.0, cooldown_min_after_loss=5, use_trailing=True),
}
PRESET_HINT = {"Careful": "fewer, higher-score trades, tighter stops, small daily loss limit",
               "Balanced": "the recommended starting point",
               "Active": "more trades, wider stops, bigger daily loss limit (more risk)"}


def _apply_preset(name: str) -> None:
    for k, v in PRESETS[name].items():
        st.session_state[f"fo_{k}"] = v


def _current_preset(a: AlgoConfig) -> str:
    for name, vals in PRESETS.items():
        if all(getattr(a, k) == v for k, v in vals.items()):
            return name
    return "Custom"


def _summary(a: AlgoConfig) -> str:
    """The algorithm's rules in plain English, from the current settings."""
    if not a.underlyings:
        return "**No index selected.** Pick at least one index under *When to buy* to let the algo trade."
    idx = " and ".join(a.underlyings)
    buy = (f"Buys a **CALL** when {idx} gives a bullish signal scoring at least **{a.min_score:.0f}/100**, and a **PUT** on a bearish one "
           f"- **{a.lots} lot(s)** at a time (up to {a.max_lots}), at most **{a.max_open_positions}** open position(s)."
           if a.auto_entry else "**Auto entry is off** - it will not open trades; you place them yourself.")
    exits = []
    if a.auto_exit:
        exits.append(f"stop-loss at **-{a.sl_pct:.0f}%** of the premium paid" + (f", target at **+{a.target_pct:.0f}%**" if a.target_pct else ", no fixed target"))
        if a.use_trailing:
            exits.append(f"once up **{a.trail_activate_pct:.0f}%** it trails the stop **{a.trail_pct:.0f}%** below the highest price")
        if a.exit_on_opposite:
            exits.append("exits if the signal flips direction")
        if a.exit_on_index_stop:
            exits.append("exits if the index breaks the signal's stop level")
        exits.append(f"squares off at {a.square_off[0]}:{a.square_off[1]:02d}")
        out = "Exits: " + "; ".join(exits) + "."
    else:
        out = "**Auto exit is off** - you must close positions yourself."
    limits = (f"For the day it stops after a loss of **₹{a.max_daily_loss:,.0f}** or **{a.max_trades_per_day}** trades, and rests "
              f"**{a.cooldown_min_after_loss} min** after a losing trade. No new entries after {a.no_entry_after[0]}:{a.no_entry_after[1]:02d}.")
    return f"{buy}\n\n{out}\n\n{limits}"


def _setting_widgets(ctx, trader: AutoTrader) -> None:
    algo = _algo_cfg(ctx)
    lots_info = {u: _cfg_for(ctx, u).risk.lot_size for u in LABELS}

    st.markdown("##### What the algo will do")
    md(f'<div class="fo-sum">{_md_inline(_summary(algo))}</div>')

    st.markdown("##### Quick setup")
    cur = _current_preset(algo)
    cols = st.columns(3)
    for col, name in zip(cols, PRESETS):
        col.button(name, key=f"fo_preset_{name}", on_click=_apply_preset, args=(name,), width="stretch",
                   type="primary" if cur == name else "secondary", help=PRESET_HINT[name])
    st.caption(f"Settings match: **{cur}**. " + (PRESET_HINT[cur] + "." if cur in PRESET_HINT else "You changed something below - that's fine."))

    with st.expander("When to buy", expanded=False):
        c = st.columns(2)
        c[0].toggle("Buy automatically on signals", _D.auto_entry, key="fo_auto_entry", help="Off = the algo watches only; you place trades yourself.")
        c[1].toggle("Avoid expiry day", _D.avoid_expiry_day, key="fo_avoid_expiry_day", help="Use the next expiry when the nearest one is today (options decay very fast on expiry day).")
        st.toggle("Confirm with option chain", _D.require_chain_confirm, key="fo_require_chain_confirm",
                  help="Buy only when Option Chain Intelligence gives the same direction (Call/Put). Otherwise the entry is skipped and the reason is logged.")
        c = st.columns(2)
        c[0].number_input("Minimum signal score", 50.0, 100.0, _D.min_score, 1.0, key="fo_min_score",
                          help="Only trade signals scoring at least this much out of 100. Higher = fewer but stronger setups.")
        c[1].selectbox("How to choose lots", ["fixed", "risk"], key="fo_sizing",
                       format_func=lambda k: "Fixed number of lots" if k == "fixed" else "From my risk limit (Settings → Risk)")
        c = st.columns(3)
        c[0].number_input("Lots per trade", 1, HARD_MAX_LOTS, _D.lots, 1, key="fo_lots")
        c[1].number_input("Never more than (lots)", 1, HARD_MAX_LOTS, _D.max_lots, 1, key="fo_max_lots")
        c[2].number_input("Open positions at once", 1, 5, _D.max_open_positions, 1, key="fo_max_open_positions")
        st.caption(f"1 lot = NIFTY {lots_info['NIFTY 50']} units (taken from Groww's contract list when available).")

    with st.expander("How to exit", expanded=False):
        c = st.columns(2)
        c[0].number_input("Stop-loss (% of price paid)", 5.0, 90.0, _D.sl_pct, 1.0, key="fo_sl_pct", help="Sell if the option falls this far below your buy price.")
        c[1].number_input("Target (% gain, 0 = none)", 0.0, 500.0, _D.target_pct, 5.0, key="fo_target_pct", help="Sell when the option is this far above your buy price.")
        c = st.columns(3)
        c[0].toggle("Trailing stop", _D.use_trailing, key="fo_use_trailing", help="After a profit, move the stop up behind the highest price so gains are protected.")
        c[1].number_input("Trail starts at (+%)", 5.0, 200.0, _D.trail_activate_pct, 1.0, key="fo_trail_activate_pct")
        c[2].number_input("Trail distance (%)", 3.0, 60.0, _D.trail_pct, 1.0, key="fo_trail_pct")
        c = st.columns(3)
        c[0].toggle("Sell automatically", _D.auto_exit, key="fo_auto_exit", help="Off = no automatic selling; you must exit yourself.")
        c[1].toggle("Exit on signal flip", _D.exit_on_opposite, key="fo_exit_on_opposite", help="Close the trade if the engine now signals the opposite direction.")
        c[2].toggle("Exit on index stop", _D.exit_on_index_stop, key="fo_exit_on_index_stop", help="Close the trade if the index crosses the stop-loss level of the signal.")
        st.caption(f"Always: squares off at {_D.square_off[0]}:{_D.square_off[1]:02d}; no new entries after {_D.no_entry_after[0]}:{_D.no_entry_after[1]:02d}.")

    with st.expander("Daily safety limits", expanded=False):
        c = st.columns(3)
        c[0].number_input("Stop for the day after losing (₹)", 100.0, 1_000_000.0, _D.max_daily_loss, 100.0, key="fo_max_daily_loss",
                          help="Realised plus open loss. When reached the algo sells everything and stops for the day.")
        c[1].number_input("Max trades per day", 1, 30, _D.max_trades_per_day, 1, key="fo_max_trades_per_day")
        c[2].number_input("Rest after a loss (min)", 0, 120, _D.cooldown_min_after_loss, 1, key="fo_cooldown_min_after_loss")


def _md_inline(text: str) -> str:
    """Tiny **bold** / paragraph renderer for the summary box (keeps the HTML free of blank lines)."""
    parts = [re.sub(r"\*(.+?)\*", r"<i>\1</i>", re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", esc(p))) for p in text.split("\n\n")]
    return "".join(f"<p>{p}</p>" for p in parts)


def _status_card(trader: AutoTrader) -> None:
    @st.fragment(run_every=3)
    def body() -> None:
        s = trader.snapshot()
        halted, running, live = s["day"]["halted"], s["running"], s["mode"] == "LIVE"
        if halted:
            cls, head = "halt", "HALTED"
            sub = s["day"]["halt_reason"] or "Stopped for safety"
        elif running:
            cls, head = "run", "RUNNING"
            sub = "Watching the market and trading by your rules." + (" Orders are REAL." if live else " Orders are simulated (paper).")
        else:
            cls, head = "stop", "STOPPED"
            sub = "The algo only watches the chart. Press Start to let it trade" + (" (real orders)." if live else " (simulated orders).")
        checks = s["checks"]
        lines = "".join(f"<div><span>{esc(u)}</span> {esc(checks.get(u) or checks.get('*') or ('waiting for a signal' if running else '-'))}</div>"
                        for u in s["cfg"].underlyings) if running or halted else ""
        err = f'<div class="er">Last error: {esc(s["last_error"])}</div>' if s["last_error"] else ""
        warn = ('<div class="wn">Exits are handled by this running app. If you close the app or the server stops, open positions are NOT protected.</div>'
                if running and any(p["status"] == "OPEN" for p in s["positions"]) else "")
        md(f'<div class="fo-status {cls}"><div class="top"><span class="fo-tag {"live" if live else "paper"}">{s["mode"]}</span>'
           f'<b>Algo {head}</b></div><div class="sub">{esc(sub)}</div>{lines and f"<div class=ck>{lines}</div>"}{err}{warn}</div>')
    body()


def _controls(ctx, trader: AutoTrader, client) -> None:
    _status_card(trader)

    mode = st.radio("Orders", ["Paper (simulated - no real orders)", "Live (real money)"], horizontal=True, key="fo_exec_mode",
                    index=1 if trader.mode == "LIVE" else 0, disabled=trader.running,
                    help="Stop the algo to change this. Paper uses live option prices but never sends a real order.")
    if mode.startswith("Paper") and trader.mode == "LIVE":
        trader.set_paper()
    if mode.startswith("Live") and not trader.live_armed:
        md('<div class="fo-warn"><b>Live mode sends real orders to your Groww account.</b> The algorithm can lose money, including the whole premium '
           'on every trade, and exits are managed by this app. Try Paper mode first and keep it to 1 lot. Type the phrase below to arm live trading.</div>')
        phrase = st.text_input(f"Type {LIVE_PHRASE} to arm", key="fo_phrase")
        with st.container(key="fo_live"):
            if st.button("Arm live trading", key="fo_arm"):
                if not trader.arm_live(phrase):
                    st.error("Phrase did not match. Live trading is NOT armed.")
                st.rerun()
    elif trader.live_armed:
        st.error("LIVE TRADING IS ARMED: orders are real.")

    no_index = not _algo_cfg(ctx).underlyings
    c = st.columns(4)
    if c[0].button("▶ Start", type="primary", width="stretch", disabled=trader.running or no_index,
                   help="Start the algorithm" if not no_index else "Select at least one index first (When to buy)"):
        try:
            trader.start()
        except Exception as exc:
            st.error(str(exc))
        st.rerun()
    if c[1].button("⏹ Stop", width="stretch", disabled=not trader.running, help="Stop the algorithm. Open positions are NOT monitored afterwards."):
        trader.stop()
        st.rerun()
    if c[2].button("⛔ Exit all", width="stretch", help="Sell every position the algo or you opened here"):
        n = trader.square_off_all("Manual square-off")
        st.toast(f"Exit orders sent for {n} position(s)")
    if c[3].button("Resume", width="stretch", disabled=not trader.day.halted, help="Clear a halt (daily loss limit or repeated errors)"):
        trader.resume()
        st.rerun()
    _setting_widgets(ctx, trader)


_LEVEL_ICON = {"info": "ℹ️", "warn": "⚠️", "error": "⛔"}


def _friendly(msg: str) -> str:
    for prefix, icon in (("ENTRY", "🟢"), ("Bought", "✅"), ("Sold", "✅"), ("EXIT", "🔴"), ("HALTED", "⛔"), ("Algo started", "▶️"), ("Algo stopped", "⏹")):
        if msg.startswith(prefix):
            return f"{icon} {msg}"
    return msg


def _activity(trader: AutoTrader) -> None:
    @st.fragment(run_every=4)
    def body() -> None:
        s = trader.snapshot()
        d = s["day"]
        c = st.columns(4)
        kpi(c[0], "Realised today", _inr(d["realized"], True), "after estimated charges", _tone(d["realized"]))
        kpi(c[1], "Open P&L", _inr(s["unrealized"], True), "unrealised", _tone(s["unrealized"]))
        kpi(c[2], "Trades today", f"{d['trades']}", f"of {s['cfg'].max_trades_per_day} allowed")
        kpi(c[3], "Orders sent", f"{d['orders']}", "today")
        ev = pd.DataFrame(s["events"][::-1])
        if ev.empty:
            st.info("Nothing yet. When the algo buys, sells or skips a signal it will appear here, newest first.")
        else:
            ev["msg"] = ev["msg"].map(_friendly)
            ev["level"] = ev["level"].map(lambda x: _LEVEL_ICON.get(x, ""))
            st.dataframe(ev[["t", "level", "mode", "msg"]].rename(columns={"t": "Time", "level": "", "mode": "Mode", "msg": "What happened"}),
                         hide_index=True, width="stretch", height=320, column_config={"": st.column_config.TextColumn(width="small")})
    body()


def _top_strip(trader: AutoTrader, data_broker: GrowwBroker) -> None:
    """One line of numbers that matter: mode, algo state, today's P&L against the loss limit, trades, funds."""
    @st.fragment(run_every=4)
    def body() -> None:
        s = trader.snapshot()
        d, cfg = s["day"], s["cfg"]
        pnl = d["realized"] + s["unrealized"]
        state = "Halted" if d["halted"] else "Running" if s["running"] else "Stopped"
        used = max(0.0, -pnl) / cfg.max_daily_loss * 100 if cfg.max_daily_loss else 0.0
        ss, now = st.session_state, time.time()
        hit = ss.get("fo_funds")
        if not hit or now - hit[0] > 20:
            try:
                hit = (now, data_broker.funds().available)
            except Exception:
                hit = (now, None)
            ss["fo_funds"] = hit
        c = st.columns(5, gap="small")
        kpi(c[0], "Orders", "LIVE" if s["mode"] == "LIVE" else "Paper", "real money" if s["mode"] == "LIVE" else "simulated", "down" if s["mode"] == "LIVE" else "flat")
        kpi(c[1], "Algo", state, "trading by your rules" if s["running"] else "watching only", "down" if d["halted"] else "up" if s["running"] else "flat")
        kpi(c[2], "Today's P&L", _inr(pnl, True), f"{used:.0f}% of the ₹{cfg.max_daily_loss:,.0f} loss limit", _tone(pnl), bar=min(used, 100))
        kpi(c[3], "Trades today", f"{d['trades']} / {cfg.max_trades_per_day}", f"{sum(p['status'] == 'OPEN' for p in s['positions'])} open now")
        kpi(c[4], "Groww funds", f"₹{hit[1]:,.0f}" if hit[1] is not None else "-", "available for F&O" if hit[1] is not None else "could not load")
    body()


# ============================================================================= right: Groww-style panel
def _pos_frame(trader: AutoTrader, source: str, data_broker: GrowwBroker) -> pd.DataFrame:
    s = trader.snapshot()
    if source == "Algo & paper":
        rows = [dict(Contract=p["symbol"], Side=p["kind"], Qty=p["qty"], Entry=p["entry"], LTP=p["last_ltp"] or p["entry"],
                     PnL=(p["last_ltp"] - p["entry"]) * p["qty"] if p["last_ltp"] else 0.0, SL=p["sl"], Target=p["target"] or None,
                     By=p["source"] + ("" if p["managed"] else " (unmanaged)"))
                for p in s["positions"] if p["status"] == "OPEN"]
        return pd.DataFrame(rows)
    pos = data_broker.positions()
    ltps = data_broker.ltp([p.symbol for p in pos]) if pos else {}
    return pd.DataFrame([dict(Contract=p.symbol, Side="", Qty=p.qty, Entry=p.avg, LTP=ltps.get(p.symbol, p.avg),
                              PnL=(ltps.get(p.symbol, p.avg) - p.avg) * p.qty, SL=None, Target=None, By="Groww account") for p in pos])


_POS_CFG = {"Entry": st.column_config.NumberColumn(format="%.2f"), "LTP": st.column_config.NumberColumn(format="%.2f"),
            "PnL": st.column_config.NumberColumn("P&L ₹", format="%.0f"), "SL": st.column_config.NumberColumn(format="%.2f"),
            "Target": st.column_config.NumberColumn(format="%.2f")}


def _positions_tab(trader: AutoTrader, data_broker: GrowwBroker) -> None:
    source = st.radio("Show", ["Algo & paper", "My Groww account"], horizontal=True, key="fo_src", label_visibility="collapsed")
    try:
        df = _pos_frame(trader, source, data_broker)
    except Exception as exc:
        st.error(f"Could not load positions: {exc}")
        return
    if df.empty:
        st.info("No open positions." + (" Your Groww F&O account has none." if source != "Algo & paper" else ""))
    else:
        total = df["PnL"].sum()
        st.markdown(f"**Open P&L** <span style='color:{'#22c55e' if total >= 0 else '#ef4444'}'>{_inr(total, True)}</span>", unsafe_allow_html=True)
        ev = st.dataframe(df, hide_index=True, width="stretch", column_config=_POS_CFG,
                          on_select="rerun", selection_mode="single-row", key=f"fo_pos_{source}")
        c = st.columns(2)
        if c[0].button("Exit selected", width="stretch", disabled=not ev.selection.rows, key=f"fo_exit_{source}"):
            st.toast(trader.exit_symbol(df.iloc[ev.selection.rows[0]]["Contract"]))
        if c[1].button("Exit all shown", width="stretch", key=f"fo_exit_all_{source}"):
            for sym in df["Contract"]:
                st.toast(trader.exit_symbol(sym))
    closed = [p for p in trader.snapshot()["positions"] if p["status"] == "CLOSED"]
    if closed and source == "Algo & paper":
        with st.expander(f"Closed today ({len(closed)})"):
            st.dataframe(pd.DataFrame([dict(Contract=p["symbol"], Entry=p["entry"], Exit=p["exit_price"], PnL=p["pnl"], Why=p["exit_reason"])
                                       for p in closed]), hide_index=True, width="stretch")


def _orders_tab(trader: AutoTrader, data_broker: GrowwBroker) -> None:
    source = st.radio("Show", ["Algo & paper", "My Groww account"], horizontal=True, key="fo_src_o", label_visibility="collapsed")
    try:
        orders = (trader.paper.orders() if trader.paper else []) if source == "Algo & paper" else data_broker.orders()
    except Exception as exc:
        st.error(f"Could not load orders: {exc}")
        return
    if not orders:
        st.info("No orders yet.")
        return
    st.dataframe(pd.DataFrame([dict(Time=o.created[-8:], Contract=o.symbol, Side=o.side, Qty=o.qty, Filled=o.filled, Price=o.price or None,
                                    Avg=o.avg_price or None, Status=o.status, Type=o.order_type) for o in orders]),
                 hide_index=True, width="stretch", height=360)


def _funds_tab(trader: AutoTrader, data_broker: GrowwBroker, client) -> None:
    try:
        f = data_broker.funds()
        c = st.columns(2)
        kpi(c[0], "Groww · available for F&O", f"₹{f.available:,.0f}", "option-buying balance")
        kpi(c[1], "Groww · margin used", f"₹{f.used:,.0f}", "")
    except Exception as exc:
        st.error(f"Could not load Groww funds: {exc}")
    if trader.paper:
        pf = trader.paper.funds()
        c = st.columns(2)
        kpi(c[0], "Paper · cash", f"₹{pf.available:,.0f}", "simulated")
        kpi(c[1], "Paper · realised", _inr(trader.paper.realized, True), "net of charges", _tone(trader.paper.realized))
        if st.button("Reset paper account", key="fo_reset_paper"):
            trader.paper.restore({"cash": trader.paper.start_cash, "start_cash": trader.paper.start_cash, "realized": 0.0, "pos": {}, "orders": []})
            st.rerun()
    with st.expander("Test account access (read-only)"):
        if st.button("Run read-only test", key="fo_test"):
            for name, fn in (("Margin", lambda: client.get_available_margin_details(timeout=10)),
                             ("F&O positions", lambda: client.get_positions_for_user(segment=client.SEGMENT_FNO, timeout=10)),
                             ("Orders", lambda: client.get_order_list(page=0, page_size=5, segment=client.SEGMENT_FNO, timeout=10))):
                try:
                    out = fn()
                    st.success(name)
                    st.json(out, expanded=False)
                except Exception as exc:
                    st.error(f"{name}: {exc}")
        st.caption("Shows the raw Groww replies so you can confirm the figures above match your account before using Live mode.")


def _chain_tab(ctx, label: str, cfg, client, trader: AutoTrader) -> None:
    token = client_token(client)
    try:
        exps = _expiries(token, label, now_local(cfg.data).date().isoformat(), cfg, _client=client)
    except Exception as exc:
        st.error(f"Could not load option expiries: {exc}")
        return
    expiry = st.selectbox("Expiry", exps, format_func=lambda d: f"{d:%d %b %Y}", key=f"fo_exp_{label}")
    try:
        snap = _chain(token, label, expiry.isoformat(), cfg, _client=client)
    except Exception as exc:
        st.error(f"Could not load the option chain for {expiry:%d %b}: {exc}")
        return
    for note in snap.notes[:1]:
        st.caption(f"ℹ️ {note}")
    df = snap.df[(snap.df.index >= snap.atm - 8 * snap.step) & (snap.df.index <= snap.atm + 8 * snap.step)]
    view = pd.DataFrame({"CE OI": df["ce_oi"], "CE Vol": df["ce_vol"], "CE LTP": df["ce_ltp"], "Strike": df.index, "PE LTP": df["pe_ltp"],
                         "PE Vol": df["pe_vol"], "PE OI": df["pe_oi"]}).reset_index(drop=True)
    view.insert(0, "ATM", ["●" if k == snap.atm else "" for k in df.index])
    st.caption(f"Spot ₹{snap.spot:,.2f} · PCR {snap.pcr_oi:.2f} · call wall {snap.call_wall:,.0f} · put wall {snap.put_wall:,.0f}" if snap.pcr_oi
               else f"Spot ₹{snap.spot:,.2f}")
    ev = st.dataframe(view, hide_index=True, width="stretch", height=330, on_select="rerun", selection_mode="single-row", key=f"fo_chain_{label}",
                      column_config={"CE LTP": st.column_config.NumberColumn(format="%.2f"), "PE LTP": st.column_config.NumberColumn(format="%.2f"),
                                     "Strike": st.column_config.NumberColumn(format="%g"), "CE OI": st.column_config.NumberColumn(format="%d"),
                                     "PE OI": st.column_config.NumberColumn(format="%d")})
    if not ev.selection.rows:
        st.caption("Select a strike row to open the order ticket.")
        return
    _ticket(label, cfg, trader, snap, float(df.index[ev.selection.rows[0]]))


def _ticket(label: str, cfg, trader: AutoTrader, snap, strike: float) -> None:
    with st.container(border=True):
        kind = st.radio("Option", ["CE", "PE"], horizontal=True, key="fo_kind", format_func=lambda k: "CALL (CE)" if k == "CE" else "PUT (PE)")
        p = kind.lower()
        row = snap.df.loc[strike]
        symbol, ltp = row.get(f"{p}_sym"), float(row[f"{p}_ltp"] or 0)
        if not isinstance(symbol, str) or not symbol:
            st.warning("The chain did not provide a tradable symbol for this contract.")
            return
        lot = cfg.risk.lot_size
        st.markdown(f"**{label} {strike:g} {kind}** · {moneyness(strike, snap.atm, kind)} · LTP **₹{ltp:,.2f}** · lot {lot}")
        c = st.columns(3)
        lots = c[0].number_input("Lots", 1, HARD_MAX_LOTS, 1, 1, key="fo_t_lots")
        otype = c[1].radio("Type", ["LIMIT", "MARKET"], horizontal=True, key="fo_t_type")
        price = c[2].number_input("Price", 0.05, 100000.0, max(ltp, 0.05), 0.05, key=f"fo_t_price_{symbol}", disabled=otype == "MARKET")
        manage = st.checkbox("Let the algo manage stop-loss / target / trailing for this trade", False, key="fo_t_manage")
        st.caption(f"Approx. cost ₹{(price if otype == 'LIMIT' else ltp) * lot * lots:,.0f}")
        confirmed = True
        if trader.mode == "LIVE":
            confirmed = st.checkbox("I confirm this is a REAL order", False, key="fo_t_confirm")
        b = st.columns(2)
        with b[0], st.container(key="fo_buy"):
            buy = st.button("BUY", width="stretch", disabled=not confirmed)
        with b[1], st.container(key="fo_sell"):
            sell = st.button("SELL (exit)", width="stretch", disabled=not confirmed)
        if buy or sell:
            with st.spinner("Placing order…"):
                try:
                    st.session_state["fo_msg"] = trader.manual_order(
                        label, symbol, "BUY" if buy else "SELL", int(lots), lot, otype, float(price) if otype == "LIMIT" else None,
                        kind, strike, snap.expiry.isoformat(), ltp, manage)
                except Exception as exc:
                    st.session_state["fo_msg"] = f"Order failed: {exc}"
        if msg := st.session_state.get("fo_msg"):
            (st.success if msg.startswith(("Bought", "Sold")) else st.warning)(msg)


def _right_panel(ctx, label: str, cfg, client, trader: AutoTrader, data_broker: GrowwBroker) -> None:
    @st.fragment(run_every=5)
    def body() -> None:
        with st.container(border=True):
            tabs = st.tabs(["📈 Option chain", "💼 Positions", "🧾 Orders", "💰 Funds"])
            with tabs[0]:
                _chain_tab(ctx, label, cfg, client, trader)
            with tabs[1]:
                _positions_tab(trader, data_broker)
            with tabs[2]:
                _orders_tab(trader, data_broker)
            with tabs[3]:
                _funds_tab(trader, data_broker, client)
    body()


# ============================================================================= page
def _toggle_drawer() -> None:
    st.session_state["fo_drawer"] = not st.session_state.get("fo_drawer", False)


def render(ctx) -> None:
    md(_CSS)
    client = st.session_state.get("groww")
    if ctx.market_key != "IN":
        st.info("F&O Trading is built for the Indian market (NIFTY options on Groww). Switch the market in the sidebar to India.")
        return
    if client is None:
        st.info("Connect your Groww account from the sidebar (🔐 Connect Groww) to see your F&O account, option chain and run the algo. "
                "Paper mode also needs the connection, because it uses live option prices.")
        return

    trader, algo = get_trader(), _algo_cfg(ctx)
    app_cfgs = {u: _cfg_for(ctx, u) for u in LABELS}
    feed_key = (client_token(client), algo.interval, algo.pref, tuple(sorted((k, v.risk.lot_size, v.signal.moderate_threshold) for k, v in app_cfgs.items())))
    if st.session_state.get("fo_feed_key") != feed_key:
        st.session_state["fo_feed_key"] = feed_key
        st.session_state["fo_feeds"] = (make_analysis_fn(client, app_cfgs, algo, bias_fn=oci_view.get_service().option_bias), make_chain_fn(client, app_cfgs))
    data_broker = GrowwBroker(client)
    trader.chain_gate = _chain_gate
    trader.configure(algo, app_cfgs, *st.session_state["fo_feeds"], data_broker)

    _top_strip(trader, data_broker)
    label = st.segmented_control("Index", list(LABELS), default=LABELS[0], key="fo_u", label_visibility="collapsed") or LABELS[0]
    open_ = st.session_state.get("fo_drawer", False)
    left, right = st.columns([1.55, 1], gap="medium") if open_ else st.columns([24, 1], gap="small")
    with left:
        _chart_block(ctx, label, app_cfgs[label], client, trader)
        t_algo, t_log, t_oci = st.tabs(["⚙️ Algorithm", "📋 Activity & P&L", "🧠 Chain intelligence"])
        with t_algo:
            _controls(ctx, trader, client)
        with t_log:
            _activity(trader)
        with t_oci:
            oci_view.render(ctx)
    with right:
        st.button("▶" if open_ else "◀", key="fo_drawer_btn", on_click=_toggle_drawer, width="stretch",
                  help="Hide the option chain, positions, orders and funds panel" if open_ else "Open the option chain, positions, orders and funds panel")
        if open_:
            _right_panel(ctx, label, app_cfgs[label], client, trader, data_broker)
    st.caption("Educational tool, not investment advice. Options can lose their entire premium. Backtests of this signal engine have been modest "
               "(roughly 45% win rate), so start in Paper mode and verify the results yourself before using real money.")
