"""F&O Trading page: live chart and algo signal on the left, a Groww-style trading panel on the right.

Right panel: option chain with an order ticket, positions with live P&L, orders, funds.
Left: chart, what the algorithm sees right now, algorithm controls (Paper / Live, start / stop, risk limits) and the activity log.
Real orders are only possible after switching to Live and entering the 4-digit Groww PIN; the default is Paper (simulated).
"""
import json
import re
import time
from dataclasses import fields, replace
from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st

from analysis import analyze
import fo_contracts
from config import INTERVAL_MINUTES, DataConfig
from data_provider import cached_recent, client_token, market_open, now_local
from live_stream import feed_status, get_hub, tick_candles
from quote_board import QuoteBoard
from fo_algo import HARD_MAX_LOTS, AlgoConfig
from fo_broker import ChainQuoteBroker, GrowwBroker
from groww_panel import groww_pin_ready, save_groww_pin, verify_groww_pin
from fo_engine import EVENT_FILE, STATE_FILE, AutoTrader, make_analysis_fn, make_chain_fn
from signal_engine import strat_cross
from markets import MARKETS, Underlying, build_config
import oci_view
from options_chain import fetch_chain, list_expiries, moneyness
from candlestick_patterns import pattern_catalog
from tv_chart import chart_show, pattern_state_key, render_pattern_info, render_tv_chart, tv_payload
from ui_kit import esc, kpi, md

_D = AlgoConfig()
# Groww underlying symbol -> (dropdown label, Yahoo symbol, strike step). Stocks use the symbol itself.
_INDEX = {
    "NIFTY": ("NIFTY 50", "^NSEI", 50.0),
    "BANKNIFTY": ("BANK NIFTY", "^NSEBANK", 100.0),
    "FINNIFTY": ("FIN NIFTY", "NIFTY_FIN_SERVICE.NS", 50.0),
    "MIDCPNIFTY": ("MIDCAP NIFTY", "NIFTY_MID_SELECT.NS", 25.0),
    "NIFTYNXT50": ("NIFTY NEXT 50", "NIFTY_NEXT_50.NS", 50.0),
    "SENSEX": ("SENSEX", "^BSESN", 100.0),
    "BANKEX": ("BANKEX", "^BSEBANK", 100.0),
}
_INDEX_ORDER = tuple(v[0] for v in _INDEX.values())

_CSS = """<style>
[data-testid="stCustomComponentV1"] iframe{border:none!important;border-radius:12px;background:#151a24}
.st-key-fo_buy button{background:#00b386!important;border-color:#00b386!important;color:#fff!important;font-weight:700}
.st-key-fo_sell button{background:#eb5b3c!important;border-color:#eb5b3c!important;color:#fff!important;font-weight:700}
.st-key-fo_live button{background:#b91c1c!important;border-color:#b91c1c!important;color:#fff!important;font-weight:700}
[class*="st-key-fo_x_"] button,[class*="st-key-fo_exit_all_"] button{background:#eb5b3c!important;border-color:#eb5b3c!important;color:#fff!important;font-weight:700;min-height:2.4rem!important}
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
.gc{font-size:12.5px;color:var(--txt);font-variant-numeric:tabular-nums}
.gc-top{display:flex;justify-content:space-between;align-items:baseline;gap:8px;margin:2px 0 8px;color:var(--mut);font-size:.78rem}
.gc-top b{color:var(--txt);font-size:1.02rem}
.gc-bar{position:absolute;top:7px;bottom:7px;border-radius:3px;opacity:.45;pointer-events:none}
.gc-oi.ce .gc-bar{left:4px;background:#00b386}.gc-oi.pe .gc-bar{right:4px;background:#eb5b3c}
.gc-oi>span:last-child{position:relative}
.gc-na{color:var(--dim);text-align:center}
.gc-oi{position:relative;min-height:28px;display:flex;align-items:center;font-size:.72rem;color:var(--txt2)}
.gc-oi.ce{justify-content:flex-end;padding-right:4px}.gc-oi.pe{justify-content:flex-start;padding-left:4px}
.gc-oi.itm,.gc-k.itm{background:rgba(148,163,184,.2)}
.gc-k{font-weight:800;text-align:center;min-height:28px;display:flex;flex-direction:column;align-items:center;justify-content:center;background:color-mix(in srgb, var(--txt) 5%, transparent);border-radius:4px}
.gc-k em{font-style:normal;font-size:.58rem;letter-spacing:.05em;font-weight:800;color:#d97706}
.gc-k.atm{background:rgba(245,185,66,.2)}
.gc-lab{font-size:.72rem;letter-spacing:.08em;font-weight:800}
.gc-lab.ce{color:#00b386}.gc-lab.pe{color:#eb5b3c;text-align:right}
.gc-col{color:var(--mut);font-size:.68rem;font-weight:600;text-align:center}
.gc-spotline{position:relative;text-align:center;padding:7px 0}
.gc-spotline::before{content:"";position:absolute;left:10px;right:10px;top:50%;border-top:1px solid #3b82f6}
.gc-spotline span{position:relative;z-index:1;display:inline-block;background:#3b82f6;color:#fff;border-radius:999px;padding:1px 8px;font-size:.68rem;font-weight:800}
.st-key-fo_chain_board [data-testid="stVerticalBlock"]{gap:0.12rem !important}
.st-key-fo_chain_board [data-testid="stColumn"]{min-width:0 !important}
.st-key-fo_chain_board .stButton>button{background:transparent !important;border:1px solid transparent !important;box-shadow:none !important;min-height:0 !important;min-width:0 !important;height:auto !important;padding:2px 0 !important;font-weight:800 !important;font-size:12.5px !important;line-height:1.15 !important;white-space:pre-line !important;color:var(--txt) !important}
.st-key-fo_chain_board [class*="st-key-foup_"] button,.st-key-fo_chain_board [class*="st-key-foonup_"] button,.st-key-fo_chain_board [class*="st-key-foup_"] button:hover,.st-key-fo_chain_board [class*="st-key-foonup_"] button:hover{color:#00b386 !important}
.st-key-fo_chain_board [class*="st-key-fodn_"] button,.st-key-fo_chain_board [class*="st-key-foondn_"] button,.st-key-fo_chain_board [class*="st-key-fodn_"] button:hover,.st-key-fo_chain_board [class*="st-key-foondn_"] button:hover{color:#eb5b3c !important}
.st-key-fo_chain_board [class*="st-key-foon"] button{outline:1.5px solid #3b82f6 !important;background:rgba(59,130,246,.14) !important;border-radius:6px !important}
.gc-pick{border-radius:10px;padding:8px 12px;margin:0 0 8px;background:var(--panel2);border:1px solid var(--line)}
.gc-pick.up{border-color:#00b386}.gc-pick.dn{border-color:#eb5b3c}
.gc-pick b{display:block;font-size:1rem}.gc-pick span{color:var(--mut);font-size:.8rem}
.gc-row{display:grid;grid-template-columns:1.15fr 1.05fr .8fr 1.05fr 1.15fr;gap:2px;align-items:center;margin:1px 0}
.gc-px{display:flex;flex-direction:column;align-items:center;justify-content:center;width:100%;background:transparent;border:1px solid transparent;border-radius:6px;font-weight:800;font-size:12.5px;line-height:1.15;color:var(--txt);cursor:pointer;padding:2px 0;font-variant-numeric:tabular-nums}
.gc-px small{font-size:.62rem;font-weight:700}
.gc-px.up,.gc-px.up small{color:#00b386}.gc-px.dn,.gc-px.dn small{color:#eb5b3c}
.gc-px.on{outline:1.5px solid #3b82f6;background:rgba(59,130,246,.14)}
.gc-px.tickup{background:rgba(0,179,134,.28)}.gc-px.tickdn{background:rgba(235,91,60,.28)}
.fo-px{font-size:1.45rem;font-weight:700;margin:0;line-height:2.4rem}
.st-key-fo_head{margin:.85rem 0 .35rem}
.st-key-fo_head [data-testid="stVerticalBlock"]{gap:0 !important}
.st-key-fo_board [data-testid="stVerticalBlock"]{gap:.35rem !important}
.st-key-fo_board [data-testid="stHorizontalBlock"]{align-items:flex-start !important}
.st-key-fo_side_toggle{display:flex;justify-content:flex-end}
.st-key-fo_side_toggle button{width:2.4rem;min-width:2.4rem;min-height:2.4rem;padding:0}
.st-key-fo_board_shut [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"] .st-key-fo_side_toggle) > [data-testid="stColumn"]:last-child{flex:0 0 46px !important;width:46px !important;min-width:46px !important;max-width:46px !important}
.fo-px span{font-size:1rem;font-weight:600}
.gp-sum{border:1px solid var(--line);border-radius:12px;padding:12px 14px;background:var(--panel);margin:0 0 10px}
.gp-sum .l{font-size:.72rem;color:var(--mut);font-weight:700;letter-spacing:.04em;text-transform:uppercase}
.gp-sum .v{font-size:1.55rem;font-weight:800;font-variant-numeric:tabular-nums;margin-top:2px}
.gp-sum .v.up{color:#00b386}.gp-sum .v.dn{color:#eb5b3c}.gp-sum .v.flat{color:var(--txt)}
.gp-sum .s{font-size:.78rem;color:var(--mut);margin-top:2px}
.gp-card{border:1px solid var(--line);border-radius:12px;padding:10px 12px;background:var(--panel);margin:0 0 8px}
.gp-card .top{display:flex;justify-content:space-between;align-items:flex-start;gap:8px}
.gp-card .sym{font-weight:800;font-size:.92rem;line-height:1.25;word-break:break-word}
.gp-card .meta{display:flex;flex-wrap:wrap;gap:6px;align-items:center;margin-top:4px;font-size:.74rem;color:var(--mut)}
.gp-badge{display:inline-block;padding:1px 7px;border-radius:4px;font-size:.68rem;font-weight:800;letter-spacing:.04em}
.gp-badge.buy{background:rgba(0,179,134,.14);color:#00b386}.gp-badge.sell{background:rgba(235,91,60,.14);color:#eb5b3c}
.gp-card .px{display:flex;justify-content:space-between;gap:10px;margin-top:8px;font-variant-numeric:tabular-nums}
.gp-card .px .avg{font-size:.8rem;color:var(--txt2);line-height:1.45}
.gp-card .px .avg b{color:var(--txt);font-weight:700}
.gp-card .pnl{text-align:right;font-weight:800;font-size:1.02rem;line-height:1.2}
.gp-card .pnl.up{color:#00b386}.gp-card .pnl.dn{color:#eb5b3c}.gp-card .pnl.flat{color:var(--txt)}
.gp-card .pnl small{display:block;font-size:.72rem;font-weight:700;opacity:.9}
.gp-card .sl{margin-top:6px;font-size:.72rem;color:var(--mut)}
.gp-card .sl b{color:var(--txt2);font-weight:700}
.gp-st{display:inline-block;padding:1px 7px;border-radius:4px;font-size:.68rem;font-weight:800;letter-spacing:.03em}
.gp-st.ok{background:rgba(0,179,134,.14);color:#00b386}
.gp-st.open{background:rgba(59,130,246,.14);color:#3b82f6}
.gp-st.bad{background:rgba(235,91,60,.14);color:#eb5b3c}
.gp-st.mut{background:color-mix(in srgb, var(--txt) 8%, transparent);color:var(--mut)}
[class*="st-key-fo_oc_"] button{background:transparent!important;border:1px solid #eb5b3c!important;color:#eb5b3c!important;font-weight:700;min-height:2.2rem!important}
[data-testid="stStatusWidget"]{display:none}
</style>"""


@st.cache_resource
def get_board() -> QuoteBoard:
    return QuoteBoard()


def live_quotes() -> QuoteBoard:
    """The running app keeps the first QuoteBoard. Drop it when the class has gained methods."""
    board = get_board()
    if hasattr(board, "follow"):
        return board
    get_board.clear()
    return get_board()


@st.cache_resource
def get_trader() -> AutoTrader:
    dc = DataConfig()
    return AutoTrader(lambda: now_local(dc), market_open)


@st.cache_resource
def get_us_trader() -> AutoTrader:
    """Separate paper book so a US trade never mixes with the Indian Groww book."""
    us = MARKETS["US"]
    dc = DataConfig(market="US", tz=us.tz, tz_label=us.tz_label, session_open=us.open, session_close=us.close, currency="$")
    return AutoTrader(lambda: now_local(dc), market_open, state_file=STATE_FILE.with_name("fo_state_us.json"),
                      event_file=EVENT_FILE.with_name("fo_events_us.jsonl"))


@st.cache_data(ttl=300, show_spinner=False)
def _expiries(token: str, label: str, day: str, _cfg, _client=None) -> list:
    return list_expiries(_client, _cfg, date.fromisoformat(day), 4)


@st.cache_data(ttl=8, show_spinner=False)
def _chain(token: str, label: str, expiry: str, _cfg, _client=None):
    return fetch_chain(_client, _cfg, date.fromisoformat(expiry))


def _fallback_rows() -> list[tuple[str, str, int]]:
    return [(u.groww_trading_symbol or "", u.groww_exchange, int(u.lot_size or 0))
            for u in MARKETS["IN"].underlyings if u.groww_trading_symbol]


def _fo_underlyings(rows: list[tuple[str, str, int]]) -> list:
    """Index names first, then every other F&O stock, as chart/algo choices."""
    by_sym = {sym: (exch, lot) for sym, exch, lot in rows}
    out = []
    used = set()
    for sym, (label, yahoo, step) in _INDEX.items():
        if sym not in by_sym:
            continue
        exch, lot = by_sym[sym]
        out.append(Underlying(label, yahoo, label, strike_step=step, groww_symbol=f"{exch}-{sym}",
                              groww_trading_symbol=sym, groww_exchange=exch, lot_size=lot or None, premium_pct=0.5))
        used.add(sym)
    for sym in sorted(by_sym):
        if sym in used:
            continue
        exch, lot = by_sym[sym]
        if exch != "NSE":
            continue
        out.append(Underlying(sym, f"{sym}.NS", sym, strike_step=1.0, groww_symbol=f"NSE-{sym}",
                              groww_trading_symbol=sym, lot_size=lot or 1, premium_pct=2.5))
    return out


def _catalog(ctx=None) -> list:
    if ctx is not None and getattr(ctx, "market_key", "IN") == "US":
        return list(MARKETS["US"].underlyings)
    rows = fo_contracts.fno_names() or _fallback_rows()
    names = _fo_underlyings(rows)
    return names or list(MARKETS["IN"].underlyings)


def _choice_labels(ctx=None) -> list[str]:
    return [u.label for u in _catalog(ctx)]


def _underlying(label: str, ctx=None):
    for u in _catalog(ctx):
        if u.label == label:
            return u
    raise KeyError(label)


def _cfg_for(ctx, label: str):
    """Instrument defaults for this name, with the user's signal settings on top."""
    us = getattr(ctx, "market_key", "IN") == "US"
    base = build_config(MARKETS["US" if us else "IN"], _underlying(label, ctx))
    c = ctx.cfg
    if us:
        return replace(base, signal=c.signal, indicators=c.indicators, patterns=c.patterns, sr=c.sr)
    lot = fo_contracts.lot_size(base.data.groww_trading_symbol, now_local(base.data).date(), base.data.groww_exchange) or base.risk.lot_size
    risk = replace(c.risk, lot_size=lot, atm_premium_pct=base.risk.atm_premium_pct)
    return replace(base, signal=c.signal, indicators=c.indicators, patterns=c.patterns, sr=c.sr, risk=risk, costs=c.costs)


def _entered(name: str, when_empty):
    """A blank algo field. `when_empty` is what the engine uses until the user types a number."""
    value = st.session_state.get(f"fo_in_{name}")
    return when_empty if value is None or value == "" else value


def _algo_cfg(ctx) -> AlgoConfig:
    ss = st.session_state
    names = {f.name for f in fields(AlgoConfig)} - {"underlyings", "interval", "no_entry_after", "square_off", "product", "pref", "poll_s"}
    vals = {n: ss.get(f"fo_{n}", getattr(_D, n)) for n in names}
    vals.update({n: bool(ss.get(f"fo_on_{n}", n in _ON_BY_DEFAULT)) for n in _OFF_UNLESS_ON})
    vals.update(lots=_entered("lots", 1), max_lots=_entered("max_lots", HARD_MAX_LOTS),
                max_open_positions=_entered("max_open_positions", 10), sl_pct=_entered("sl_pct", 0.0),
                target_pct=_entered("target_pct", 0.0), trail_activate_pct=_entered("trail_activate_pct", 0.0),
                trail_pct=_entered("trail_pct", 0.0), cooldown_min_after_loss=_entered("cooldown_min_after_loss", 0))
    us = ctx.market_key == "US"
    labels = _choice_labels(ctx)
    key = "fo_underlyings_us" if us else "fo_underlyings"
    default = [labels[0]] if us and labels else ["NIFTY 50"]
    chosen = [x for x in (ss.get(key) or default) if x in set(labels)]
    if us and not chosen:
        chosen = default
    return replace(_D, underlyings=tuple(chosen), interval=ctx.interval, pref="yahoo" if us else ctx.pref, **vals)


def _chain_gate(label: str, direction: str) -> tuple[bool, str]:
    if label != "NIFTY 50":
        return True, "Option-chain check is used for NIFTY 50"
    return oci_view.get_service().confirms(direction)


def _ccy() -> str:
    return st.session_state.get("fo_ccy", "₹")


def _inr(x: float, sign: bool = False) -> str:
    return f"{'+' if sign and x > 0 else ''}{'-' if x < 0 else ''}{_ccy()}{abs(x):,.0f}"


def _tone(x: float) -> str:
    return "up" if x > 0 else "down" if x < 0 else "flat"


# ============================================================================= left: chart, signal, algorithm
def _strat_line(a) -> str:
    """The chart's STRAT BUY / STRAT SELL tag on the latest completed candle, if it just appeared."""
    d = getattr(a, "d", None)
    if d is None or "strat_score" not in getattr(d, "columns", []) or len(d) < 2:
        return ""
    side = strat_cross(float(d["strat_score"].iloc[-2]), float(d["strat_score"].iloc[-1]))
    if side == "CE":
        n = int(d["strat_buy_n"].iloc[-1]) if "strat_buy_n" in d.columns else 0
        return f"BUY {n} on this candle: {n} strategies agree. Buy a call.<br>"
    if side == "PE":
        n = int(d["strat_sell_n"].iloc[-1]) if "strat_sell_n" in d.columns else 0
        return f"SELL {n} on this candle: {n} strategies agree. Buy a put.<br>"
    return ""


def _signal_card(a, label: str, trader: AutoTrader) -> None:
    dec, p = a.decision, a.decision.plan
    snap = trader.snapshot()
    why = snap["checks"].get(label) or snap["checks"].get("*") or ""
    strat = _strat_line(a)
    if p:
        up = p.direction == "CE"
        word = "CALL" if up else "PUT"
        md(f'<div class="fo-sig {"up" if up else "dn"}"><div class="h">{"▲" if up else "▼"} BUY {word} signal · score {dec.score:.0f}/100</div>'
           f'<div class="m">Index entry {p.entry:,.2f} · stop-loss {p.stop:,.2f} · target 1 {p.t1:,.2f} · target 2 {p.t2:,.2f}<br>'
           f'Signal candle {dec.signal_time:%H:%M} · {dec.bars_ago} candle(s) ago<br>'
           f'{strat}'
           f'Algo: <b>{esc(why or "waiting for its next check")}</b></div></div>')
    else:
        md(f'<div class="fo-sig"><div class="h">● No trade signal</div><div class="m">Best setup {dec.score:.0f}/100 '
           f'({"bullish" if dec.bull_score >= dec.bear_score else "bearish"} lean). '
           f'{esc(dec.blockers[0]) if dec.blockers else ""}<br>{strat}Algo: <b>{esc(why or "watching")}</b></div></div>')


def _keep_quotes(client, exchange: str, symbol: str) -> None:
    """Ask Groww for the chart symbol every few seconds. The quote feed otherwise sleeps after 90s."""
    @st.fragment(run_every=4)
    def body() -> None:
        if client is not None and symbol:
            live_quotes().watch(client, exchange, symbol)
    body()


def _chart_block(ctx, label: str, cfg, client, trader: AutoTrader, price_slot) -> None:
    if cfg.data.groww_enabled and cfg.data.groww_trading_symbol:
        _keep_quotes(client, cfg.data.groww_exchange, cfg.data.groww_trading_symbol)

    def body() -> None:
        try:
            bias = oci_view.get_service().option_bias(INTERVAL_MINUTES[ctx.interval]) if label == "NIFTY 50" else None
            pref = ctx.pref if cfg.data.groww_enabled else "yahoo"
            a = analyze(pref, client_token(client), ctx.interval, cfg, _client=client, option_bias=bias)
        except Exception as exc:
            st.error(f"Market data unavailable: {exc}")
            return
        # Same live feed as the Live Signal page: ticks build the forming candle, so the chart moves between candle closes.
        hub, is_open = get_hub(), market_open(cfg.data)
        use_groww = cfg.data.groww_enabled and client is not None and ctx.pref in ("auto", "groww")
        key = f"groww:{cfg.data.groww_trading_symbol}" if use_groww else cfg.data.yahoo_symbol
        if is_open and use_groww:
            hub.watch_groww(key, client, cfg.data.groww_exchange, cfg.data.groww_trading_symbol)
        elif is_open and cfg.data.yahoo_symbol:
            hub.watch_yahoo(key)
        now_ts = time.time()
        # Only Groww ticks are folded into new candles. Yahoo ticks update the current candle in place,
        # so a delayed candle and a live tick are not redrawn on top of each other.
        ticks = hub.ticks(key, since=now_ts - 8 * 3600) if is_open and use_groww else []
        last = hub.last(key) if is_open and use_groww else None
        status, detail = feed_status(last.ts if last else None, is_open, now_ts, bool(hub.error(key)))
        seed = a.forming.iloc[-1] if len(a.forming) else None
        extra = tick_candles(ticks, a.interval_min, cfg.data, after=a.d.index[-1], forming_seed=seed)
        if extra.empty and len(a.forming):
            extra = a.forming[["Open", "High", "Low", "Close"]]
        price = last.price if last else a.price
        try:
            minutes = cached_recent(pref, client_token(client), "1m", 1200, cfg.data, _client=client).df
        except Exception:
            minutes = None
        chg = price - a.prev_close
        pct = chg / a.prev_close * 100 if a.prev_close else 0.0
        quote_url, index_symbol = "", cfg.data.groww_trading_symbol
        if use_groww:
            quote_url = live_quotes().watch(client, cfg.data.groww_exchange, cfg.data.groww_trading_symbol)
        elif cfg.data.yahoo_symbol:
            quote_url = live_quotes().follow(cfg.data.yahoo_symbol)
            index_symbol = cfg.data.yahoo_symbol
        tone = "#22c55e" if chg >= 0 else "#ef4444"
        price_slot.html(f'<div class="fo-px">{esc(label)} &nbsp; {_ccy()}<span id="fo-live-px">{price:,.2f}</span> &nbsp; '
                        f'<span id="fo-live-ch" data-prev="{a.prev_close or 0}" style="color:{tone}">{chg:+,.2f} ({pct:+.2f}%)</span></div>')
        dec = a.decision
        plan = dec.plan if status in ("LIVE", "QUIET") else None
        show = chart_show(f"fo_{label}", cfg.indicators.ema_periods)
        render_tv_chart(tv_payload(a.d, extra, cfg, a.interval_min, a.levels, plan, dec.signal_time, price, a.prev_close,
                                   ctx.view["bars"], height=470, minutes=minutes, quote_url=quote_url,
                                   index_symbol=index_symbol, show=show), key=f"fo_tv_{label}")
        if detail:
            st.caption(detail)
        _signal_card(a, label, trader)
    body()


def _summary(a: AlgoConfig) -> str:
    """The algorithm's rules in plain English, from the current settings."""
    if not a.underlyings:
        return "**No index selected.** Pick at least one index to let the algo trade."
    idx = ", ".join(a.underlyings)
    if a.auto_entry:
        size = f"**{a.lots} lot(s)** at a time" if a.lots else "no lot size until you enter one"
        cap = f" (up to {a.max_lots})" if 0 < a.max_lots < HARD_MAX_LOTS else ""
        opens = f", at most **{a.max_open_positions}** open position(s)" if a.max_open_positions else ""
        buy = (f"On a **BUY** it buys a **CALL**. Another **BUY** buys another call and does not sell the one already open. "
               f"A **SELL** sells the open calls and buys a **PUT**. Another **SELL** buys another put. "
               f"The next **BUY** sells those puts and buys a call. "
               f"(**BUY**, **BUY CE**, **SELL**, **BUY PE**) on {idx}. {size}{cap}{opens}.")
    else:
        buy = "**Auto entry is off** - it will not open trades; you place them yourself."
    exits = []
    if a.auto_exit:
        stop = f"stop-loss at **-{a.sl_pct:.0f}%** of the premium paid" if a.sl_pct else "no stop-loss until you enter one"
        exits.append(stop + (f", target at **+{a.target_pct:.0f}%**" if a.target_pct else ", no fixed target"))
        if a.use_trailing and a.trail_activate_pct > 0 and a.trail_pct > 0:
            exits.append(f"once up **{a.trail_activate_pct:.0f}%** it trails the stop **{a.trail_pct:.0f}%** below the highest price")
        if a.exit_on_opposite:
            exits.append("exits if the signal flips direction")
        if a.exit_on_index_stop:
            exits.append("exits if the index breaks the signal's stop level")
        exits.append(f"squares off at {a.square_off[0]}:{a.square_off[1]:02d}")
        out = "Exits: " + "; ".join(exits) + "."
    else:
        out = "**Auto exit is off** - you must close positions yourself."
    rest = f"Rests **{a.cooldown_min_after_loss} min** after a losing trade. " if a.cooldown_min_after_loss else ""
    limits = f"{rest}No new entries after {a.no_entry_after[0]}:{a.no_entry_after[1]:02d}."
    return f"{buy}\n\n{out}\n\n{limits}"


_SETTINGS_SKIP = {"underlyings", "interval", "no_entry_after", "square_off", "product", "pref", "poll_s"}
# Number boxes start empty. Switches start off. Nothing here applies until the user fills it in.
_OPTIONAL_NUMBERS = (
    "lots", "max_lots", "max_open_positions", "sl_pct", "target_pct",
    "trail_activate_pct", "trail_pct", "cooldown_min_after_loss",
)
_OFF_UNLESS_ON = (
    "auto_entry", "auto_exit", "use_trailing", "exit_on_opposite", "exit_on_index_stop",
    "avoid_expiry_day", "require_chain_confirm",
)
_ON_BY_DEFAULT = {"auto_entry", "auto_exit"}


def _settings_path() -> Path:
    return Path(__file__).parent / "data" / "fo_settings.json"


def _setting_names() -> list[str]:
    return [f.name for f in fields(AlgoConfig) if f.name not in _SETTINGS_SKIP]


def _touch_switch(name: str) -> None:
    """The user moved this switch. That choice is kept."""
    st.session_state[f"_touched_{name}"] = True
    _save_settings()


def _load_settings(ctx=None) -> None:
    """Put the last saved choices into the session once. Number boxes stay empty until the user types."""
    saved = {}
    try:
        saved = json.loads(_settings_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass
    if not st.session_state.get("_fo_settings_loaded"):
        for name in _setting_names():
            if name in _OPTIONAL_NUMBERS or name in _OFF_UNLESS_ON:
                continue
            key = f"fo_{name}"
            if key not in st.session_state:
                st.session_state[key] = saved[key] if key in saved else getattr(_D, name)
        if "fo_underlyings" not in st.session_state:
            known = set(_choice_labels())
            picked = [x for x in (saved.get("fo_underlyings") or ["NIFTY 50"]) if x in known]
            st.session_state["fo_underlyings"] = picked or ["NIFTY 50"]
        if "fo_underlyings_us" not in st.session_state:
            us_labels = _choice_labels(ctx) if ctx is not None and ctx.market_key == "US" else []
            kept = [x for x in (saved.get("fo_underlyings_us") or []) if not us_labels or x in us_labels]
            st.session_state["fo_underlyings_us"] = kept or ([us_labels[0]] if us_labels else [])
        if "fo_u_us" not in st.session_state and saved.get("fo_u_us"):
            st.session_state["fo_u_us"] = saved["fo_u_us"]
        for name in _OPTIONAL_NUMBERS:
            key = f"fo_in_{name}"
            if key not in st.session_state and saved.get(key) not in (None, ""):
                number = float(saved[key])
                st.session_state[key] = int(number) if name in ("lots", "max_lots", "max_open_positions", "cooldown_min_after_loss") else number
        for name in _OFF_UNLESS_ON:
            key = f"fo_on_{name}"
            touched_key = f"_touched_{name}"
            if touched_key not in st.session_state and touched_key in saved:
                st.session_state[touched_key] = bool(saved[touched_key])
            if key not in st.session_state:
                # Buy and sell start on. A switch the user has moved keeps that choice.
                user_set = bool(st.session_state.get(touched_key))
                if name in _ON_BY_DEFAULT and not user_set:
                    st.session_state[key] = True
                else:
                    st.session_state[key] = bool(saved[key]) if key in saved else name in _ON_BY_DEFAULT
        if "fo_in_lots" not in st.session_state:
            st.session_state["fo_in_lots"] = 1
        if "fo_in_max_open_positions" not in st.session_state:
            st.session_state["fo_in_max_open_positions"] = 10
        st.session_state["_fo_settings_loaded"] = True
    if not st.session_state.get("_buy_sell_default_applied"):
        changed = False
        for name in _ON_BY_DEFAULT:
            if st.session_state.get(f"_touched_{name}"):
                continue
            key = f"fo_on_{name}"
            if st.session_state.get(key) is not True:
                st.session_state[key] = True
                changed = True
        st.session_state["_buy_sell_default_applied"] = True
        if changed:
            _save_settings()
    if (ctx is None or getattr(ctx, "market_key", "IN") != "US") and not st.session_state.get("fo_underlyings"):
        st.session_state["fo_underlyings"] = ["NIFTY 50"]


def _save_settings() -> None:
    path = _settings_path()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = {}
    for name in _setting_names():
        if name in _OPTIONAL_NUMBERS:
            key = f"fo_in_{name}"
        elif name in _OFF_UNLESS_ON:
            key = f"fo_on_{name}"
        else:
            key = f"fo_{name}"
        if key in st.session_state:
            value = st.session_state.get(key)
            data[key] = bool(value) if name in _OFF_UNLESS_ON else value
    data["_buy_default_on"] = True
    data["_sell_default_on"] = True
    for name in _ON_BY_DEFAULT:
        data[f"_touched_{name}"] = bool(st.session_state.get(f"_touched_{name}"))
    if "fo_underlyings" in st.session_state:
        data["fo_underlyings"] = list(st.session_state["fo_underlyings"])
    if "fo_underlyings_us" in st.session_state:
        data["fo_underlyings_us"] = list(st.session_state["fo_underlyings_us"])
    if st.session_state.get("fo_u_us"):
        data["fo_u_us"] = st.session_state["fo_u_us"]
    path.parent.mkdir(exist_ok=True)
    text = json.dumps(data)
    try:
        if path.exists() and path.read_text(encoding="utf-8") == text:
            return
        path.write_text(text, encoding="utf-8")
    except OSError:
        pass


def _blank_number(label: str, name: str, lo, hi, step, disabled: bool = False, help: str = "") -> None:
    """Empty until the user types. The number is ignored while the box is blank."""
    key = f"fo_in_{name}"
    kw = dict(min_value=lo, max_value=hi, step=step, key=key, placeholder="Enter to use", disabled=disabled)
    if help:
        kw["help"] = help
    kw["on_change"] = _save_settings
    if key not in st.session_state:
        kw["value"] = None
    st.number_input(label, **kw)


def _setting_widgets(ctx, trader: AutoTrader) -> None:
    _load_settings(ctx)
    algo = _algo_cfg(ctx)
    us = ctx.market_key == "US"
    lot = _cfg_for(ctx, _choice_labels(ctx)[0] if us else "NIFTY 50").risk.lot_size
    stop_at = 100 * (1 - algo.sl_pct / 100)
    goal = 100 * (1 + algo.target_pct / 100)
    md(f'<div class="fo-sum">{_md_inline(_summary(algo))}</div>')
    names = _choice_labels(ctx)
    pick = "fo_underlyings_us" if us else "fo_underlyings"
    chosen = [x for x in (st.session_state.get(pick) or []) if x in names]
    if not chosen:
        chosen = (["NIFTY 50"] if "NIFTY 50" in names else names[:1]) if not us else names[:1]
    if chosen:
        st.session_state[pick] = chosen
    with st.expander("Buying and selling", expanded=True):
        st.multiselect("Buy and sell these", names, key=pick, on_change=_save_settings,
                       help="The algo only trades the names you tick. Starts with NIFTY 50. The chart stays on the symbol in the dropdown.")
        st.toggle("Buy as soon as a tag appears", key="fo_on_auto_entry", on_change=_touch_switch, args=("auto_entry",),
                  help="On: BUY or BUY CE buys a call, and SELL or BUY PE buys a put, when that candle closes. Off: nothing is bought for you.")
        st.toggle("Let the algo sell", key="fo_on_auto_exit", on_change=_touch_switch, args=("auto_exit",),
                  help=f"On: it sells at the stop, the target, the trailing stop, a flipped signal, or at {_D.square_off[0]}:{_D.square_off[1]:02d}. Off: it never sells. No new buy after {_D.no_entry_after[0]}:{_D.no_entry_after[1]:02d}.")
    with st.expander("When it buys"):
        st.toggle("Skip the expiry that ends today", key="fo_on_avoid_expiry_day", on_change=_save_settings,
                  help="On expiry day an option can lose value quickly. On: use the next expiry. Off: use the nearest expiry, including today.")
        st.toggle("Also require the option chain to agree", key="fo_on_require_chain_confirm", on_change=_save_settings,
                  help="On: a call is bought only if Option Chain Intelligence also says call, and the same for a put. Off: the chart tag alone is enough.")
    fixed = st.session_state.get("fo_sizing", _D.sizing) == "fixed"
    lot_help = (f"Starts at 1 contract. 1 contract is {lot} shares." if us else f"Starts at 1 lot. 1 lot of NIFTY is {lot} units.") if fixed else "Risk mode uses Settings → Risk instead of this box."
    with st.expander("How big each buy is"):
        st.selectbox("How many lots", ["fixed", "risk"], key="fo_sizing", on_change=_save_settings,
                     format_func=lambda k: "Same number every trade" if k == "fixed" else "Worked out from my risk %",
                     help="Same number uses the lots box. Risk uses the % in Settings → Risk, and still cannot go above the cap.")
        _blank_number("Lots on each buy", "lots", 1, HARD_MAX_LOTS, 1, disabled=not fixed, help=lot_help)
        _blank_number("Never buy more than this many lots", "max_lots", 1, HARD_MAX_LOTS, 1,
                      help="Blank means no extra cap. Enter a number to limit one order.")
        _blank_number("Trades open at the same time", "max_open_positions", 1, 30, 1,
                      help="Starts at 10, so up to 10 trades can be open together.")
    with st.expander("When it sells"):
        _blank_number("Stop-loss, % below the price you paid", "sl_pct", 5.0, 90.0, 1.0,
                      help=(f"Paid ₹100, this sells near ₹{stop_at:.0f}." if algo.sl_pct else "Blank means no stop-loss."))
        _blank_number("Profit target, % above the price you paid", "target_pct", 1.0, 500.0, 5.0,
                      help=(f"Paid ₹100, this sells near ₹{goal:.0f}." if algo.target_pct else "Blank means no profit target."))
        st.toggle("Move the stop up once you are in profit", key="fo_on_use_trailing", on_change=_save_settings,
                  help="After the option is up enough, the stop follows the highest price. If price falls back to the stop, it sells. The stop only moves up.")
        _blank_number("Start trailing after the option is up by %", "trail_activate_pct", 5.0, 200.0, 1.0,
                      help="Blank means trailing does not start.")
        _blank_number("Keep the stop this % under the highest price", "trail_pct", 3.0, 60.0, 1.0,
                      help=(f"If the option peaks at ₹120, the stop sits near ₹{120 * (1 - algo.trail_pct / 100):.0f}." if algo.trail_pct else "Blank means the stop is not trailed."))
        st.toggle("Sell if the opposite tag appears", key="fo_on_exit_on_opposite", on_change=_save_settings,
                  help="On: a SELL closes open calls and buys the put. A BUY closes open puts and buys the call. A second BUY while a call is open buys another call and does not sell the first.")
        st.toggle("Sell if NIFTY crosses the signal's stop", key="fo_on_exit_on_index_stop", on_change=_save_settings,
                  help="The tag that opened the trade has a stop on the index. If NIFTY goes through that level, the option is sold.")
        _blank_number("Minutes to wait after a losing trade", "cooldown_min_after_loss", 1, 120, 1,
                      help="Blank means the next tag can buy immediately.")
    _save_settings()
    if trader.analysis_fn is not None and trader.data_broker is not None:
        algo = _algo_cfg(ctx)
        for name in algo.underlyings:
            trader.app_cfgs.setdefault(name, _cfg_for(ctx, name))
        trader.configure(algo, trader.app_cfgs, trader.analysis_fn, trader.chain_fn, trader.data_broker)


def _md_inline(text: str) -> str:
    """Tiny **bold** / paragraph renderer for the summary box (keeps the HTML free of blank lines)."""
    parts = [re.sub(r"\*(.+?)\*", r"<i>\1</i>", re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", esc(p))) for p in text.split("\n\n")]
    return "".join(f"<p>{p}</p>" for p in parts)


def _order_ipv4() -> str:
    ip = st.session_state.get("_order_ipv4") or ""
    if ip:
        return str(ip)
    try:
        import urllib.request
        ip = urllib.request.urlopen("https://api.ipify.org", timeout=3).read().decode().strip()
    except Exception:
        ip = ""
    if ip:
        st.session_state["_order_ipv4"] = ip
    return ip


def _status_card(trader: AutoTrader) -> None:
    def body() -> None:
        s = trader.snapshot()
        halted, running, live = s["day"]["halted"], s["running"], s["mode"] == "LIVE"
        if halted:
            cls, head = "halt", "HALTED"
            sub = s["day"]["halt_reason"] or "Stopped for safety"
        elif running and not s["cfg"].auto_entry:
            cls, head = "run", "RUNNING"
            sub = "Running, but Buy as soon as a tag appears is off, so a BUY on the chart is not bought."
        elif running:
            cls, head = "run", "RUNNING"
            sub = "Watching the market and trading by your rules." + (" Orders are REAL." if live else " Orders are simulated (paper).")
        else:
            cls, head = "stop", "STOPPED"
            sub = "The algo only watches the chart. Press Start to let it trade" + (" (real orders)." if live else " (simulated orders).")
        checks = s["checks"]
        lines = "".join(f"<div><span>{esc(u)}</span> {esc(checks.get(u) or checks.get('*') or ('waiting for a signal' if running else '-'))}</div>"
                        for u in s["cfg"].underlyings) if running or halted else ""
        err_txt = s["last_error"]
        if err_txt and ("unregistered IP" in err_txt or "registered IPs" in err_txt):
            ip = _order_ipv4()
            if ip:
                err_txt = f"{err_txt} Save {ip} as the primary IP on the Groww API keys page, then press Stop and Start."
        err = f'<div class="er">Last error: {esc(err_txt)}</div>' if err_txt else ""
        warn = ('<div class="wn">Exits are handled by this running app. If you close the app or the server stops, open positions are NOT protected.</div>'
                if running and any(p["status"] == "OPEN" for p in s["positions"]) else "")
        md(f'<div class="fo-status {cls}"><div class="top"><span class="fo-tag {"live" if live else "paper"}">{"Live" if live else "Paper"}</span>'
           f'<b>Algo {head}</b></div><div class="sub">{esc(sub)}</div>{lines and f"<div class=ck>{lines}</div>"}{err}{warn}</div>')
    body()


_PAPER_CHOICE = "Paper (simulated - no real orders)"
_LIVE_CHOICE = "Live (real money)"


def _sync_exec_mode(trader: AutoTrader) -> None:
    """Apply Paper before the page is drawn.

    The radio stores the choice before this run starts. Switching the trader here
    means the Orders label and the status tag match the button the user just pressed.
    """
    if "fo_exec_mode" not in st.session_state:
        st.session_state["fo_exec_mode"] = _LIVE_CHOICE if trader.mode == "LIVE" else _PAPER_CHOICE
    if str(st.session_state.get("fo_exec_mode") or "").startswith("Paper") and trader.mode == "LIVE":
        trader.set_paper()


def _on_exec_mode() -> None:
    """Paper / Live changed. Refresh the labels only, not the chart."""
    _sync_exec_mode(get_trader())
    st.session_state.pop("fo_groww_sum", None)
    st.rerun(["fo_controls", "fo_top", "fo_side", "fo_activity"])


def _enable_live() -> None:
    """Button callback: runs before the PIN boxes are drawn, so their values can be cleared."""
    pin = "".join(ch for ch in str(st.session_state.get("fo_pin", "")) if ch.isdigit())
    again = "".join(ch for ch in str(st.session_state.get("fo_pin2", "")) if ch.isdigit())
    st.session_state["fo_pin"] = ""
    st.session_state["fo_pin2"] = ""
    if not groww_pin_ready():
        if len(pin) != 4 or pin != again:
            st.session_state["fo_pin_err"] = "Enter the same 4-digit Groww PIN in both boxes."
            return
        save_groww_pin(pin)
    elif not verify_groww_pin(pin):
        st.session_state["fo_pin_err"] = "Groww PIN did not match. Live trading is NOT on."
        return
    st.session_state.pop("fo_pin_err", None)
    trader = get_trader()
    # A trader kept alive since before the PIN change still requires the old phrase argument.
    if "phrase" in getattr(trader.arm_live, "__code__").co_varnames:
        trader.arm_live("ENABLE LIVE TRADING")
    else:
        trader.arm_live()
    st.rerun(["fo_controls", "fo_top", "fo_side"])


@st.fragment(key="fo_controls")
def _controls(ctx, trader: AutoTrader, client) -> None:
    _status_card(trader)

    if ctx.market_key == "US":
        st.caption("Paper only. BUY buys a call and SELL buys a put, the same as India. Yahoo prices are about 15 minutes delayed. Nothing is sent to a broker.")
        mode = _PAPER_CHOICE
    else:
        mode = st.radio("Orders", [_PAPER_CHOICE, _LIVE_CHOICE], horizontal=True, key="fo_exec_mode",
                        on_change=_on_exec_mode, disabled=trader.running,
                        help="Stop the algo to change this. Paper uses live option prices but never sends a real order.")
    with st.container(key="fo_mode_note"):
        if ctx.market_key != "US":
            _mode_note(trader, mode)
    with st.container(key="fo_actions"):
        _action_buttons(ctx, trader)


def _mode_note(trader: AutoTrader, mode: str) -> None:
    if mode.startswith("Live") and not trader.live_armed:
        md('<div class="fo-warn"><b>Live mode sends real orders to your Groww account.</b> The algorithm can lose money, including the whole premium '
           'on every trade, and exits are managed by this app. Try Paper mode first and keep it to 1 lot. Enter your 4-digit Groww PIN to turn it on.</div>')
        first = not groww_pin_ready()
        st.text_input("Groww PIN", type="password", key="fo_pin", max_chars=4,
                      help="The 4-digit PIN you use to open Groww.")
        if first:
            st.text_input("Enter the PIN again", type="password", key="fo_pin2", max_chars=4)
        if err := st.session_state.get("fo_pin_err"):
            st.error(err)
        with st.container(key="fo_live"):
            st.button("Enable live trading", key="fo_arm", on_click=_enable_live)
    elif trader.live_armed:
        st.error("LIVE TRADING IS ARMED: orders are real.")


def _action_buttons(ctx, trader: AutoTrader) -> None:
    no_index = not _algo_cfg(ctx).underlyings
    c = st.columns(4)
    if c[0].button("▶ Start", type="primary", width="stretch", key="fo_start", disabled=trader.running or no_index,
                   help="Start the algorithm" if not no_index else "Select at least one index first"):
        try:
            trader.start()
        except Exception as exc:
            st.error(str(exc))
        st.rerun()
    if c[1].button("⏹ Stop", width="stretch", key="fo_stop", disabled=not trader.running, help="Stop the algorithm. Open positions are NOT monitored afterwards."):
        trader.stop()
        st.rerun()
    if c[2].button("⛔ Exit all", width="stretch", key="fo_sq", help="Sell every position the algo or you opened here"):
        try:
            n = trader.square_off_all("Manual square-off")
            st.toast(f"Exit orders sent for {n} position(s)")
        except Exception as exc:
            st.error(str(exc))
    if c[3].button("Resume", width="stretch", key="fo_resume", disabled=not trader.day.halted, help="Clear a halt caused by repeated errors"):
        trader.resume()
        st.rerun()


_LEVEL_ICON = {"info": "ℹ️", "warn": "⚠️", "error": "⛔"}


def _friendly(msg: str) -> str:
    for prefix, icon in (("ENTRY", "🟢"), ("Bought", "✅"), ("Sold", "✅"), ("EXIT", "🔴"), ("HALTED", "⛔"), ("Algo started", "▶️"), ("Algo stopped", "⏹")):
        if msg.startswith(prefix):
            return f"{icon} {msg}"
    return msg


def _view_groww(data_broker) -> bool:
    """The Orders switch. Live shows the Groww account. Paper shows the simulated account."""
    return getattr(data_broker, "name", "") == "Groww" and str(st.session_state.get("fo_exec_mode") or "").startswith("Live")


def _paper_book(trader: AutoTrader) -> dict:
    """The simulated account only. Live Groww fills are not included."""
    paper = trader.paper
    if paper is None:
        return {"realised": 0.0, "unreal": 0.0, "open": 0, "filled": 0, "orders": 0, "cash": None}
    pos = paper.positions()
    ltps = paper.ltp([p.symbol for p in pos]) if pos else {}
    unreal = sum(((ltps.get(p.symbol) or p.avg) - p.avg) * p.qty for p in pos)
    orders = paper.orders()
    filled = sum(1 for o in orders if str(o.status).upper() == "FILLED" and str(o.side).upper() == "BUY")
    return {"realised": paper.realized, "unreal": unreal, "open": len(pos), "filled": filled,
            "orders": len(orders), "cash": paper.funds().available}


def _groww_summary(data_broker) -> dict | None:
    ss, now = st.session_state, time.time()
    hit = ss.get("fo_groww_sum")
    if hit and now - hit["t"] < 10:
        return hit
    try:
        realised, unreal, opens = data_broker.book_pnl()
        orders = data_broker.orders()
        funds = data_broker.funds()
    except Exception:
        return None
    hit = {"t": now, "realised": realised, "unreal": unreal, "open": opens,
           "orders": len(orders), "filled": sum(1 for o in orders if str(o.status).upper() == "FILLED"),
           "funds": funds.available, "used": funds.used}
    ss["fo_groww_sum"] = hit
    return hit


def _activity(trader: AutoTrader, data_broker) -> None:
    @st.fragment(key="fo_activity")
    def body() -> None:
        s = trader.snapshot()
        groww = _view_groww(data_broker)
        c = st.columns(4)
        if groww:
            g = _groww_summary(data_broker)
            if g is None:
                st.error("Could not load the Groww account.")
                return
            kpi(c[0], "Realised today", _inr(g["realised"], True), "Groww account", _tone(g["realised"]))
            kpi(c[1], "Open P&L", _inr(g["unreal"], True), "Groww, still open", _tone(g["unreal"]))
            kpi(c[2], "Trades today", f"{g['filled']}", "filled on Groww")
            kpi(c[3], "Orders", f"{g['orders']}", f"{g['open']} open now")
            want = "LIVE"
        else:
            p = _paper_book(trader)
            kpi(c[0], "Realised today", _inr(p["realised"], True), "paper, after estimated charges", _tone(p["realised"]))
            kpi(c[1], "Open P&L", _inr(p["unreal"], True), "paper, unrealised", _tone(p["unreal"]))
            kpi(c[2], "Trades today", f"{p['filled']}", "opened on paper")
            kpi(c[3], "Orders sent", f"{p['orders']}", "paper")
            want = "PAPER"
        rows = [e for e in s["events"] if e.get("mode", "PAPER") == want][::-1]
        ev = pd.DataFrame(rows)
        if ev.empty:
            st.info("Nothing on this account yet. Buys, sells and skipped signals show here, newest first.")
        else:
            ev["msg"] = ev["msg"].map(_friendly)
            ev["level"] = ev["level"].map(lambda x: _LEVEL_ICON.get(x, ""))
            st.dataframe(ev[["t", "level", "mode", "msg"]].rename(columns={"t": "Time", "level": "", "mode": "Mode", "msg": "What happened"}),
                         hide_index=True, width="stretch", height=320, column_config={"": st.column_config.TextColumn(width="small")})
    body()


def _refresh_open_prices(trader: AutoTrader) -> None:
    """Stamp the latest price on each open trade. Works on a trader cached before mark_open existed."""
    mark = getattr(trader, "mark_open", None)
    if callable(mark):
        mark()
        return
    try:
        open_pos = trader._open()
        broker = trader.broker
        ltps = broker.ltp([p.symbol for p in open_pos]) if open_pos and broker is not None else {}
    except Exception:
        return
    for p in open_pos:
        px = ltps.get(p.symbol)
        if px:
            p.last_ltp = px


def _top_strip(trader: AutoTrader, data_broker: GrowwBroker) -> None:
    """One line of numbers that matter: mode, algo state, today's P&L, trades, funds."""
    @st.fragment(key="fo_top", run_every=4)
    def body() -> None:
        _refresh_open_prices(trader)
        s = trader.snapshot()
        d = s["day"]
        state = "Halted" if d["halted"] else "Running" if s["running"] else "Stopped"
        c = st.columns(5, gap="small")
        groww = _view_groww(data_broker)
        kpi(c[0], "Orders", "LIVE" if groww else "Paper", "Groww account" if groww else "simulated", "down" if groww else "flat")
        algo_note = "buy switch is off" if s["running"] and not s["cfg"].auto_entry else ("trading by your rules" if s["running"] else "watching only")
        kpi(c[1], "Algo", state, algo_note, "down" if d["halted"] else "up" if s["running"] else "flat")
        if groww:
            g = _groww_summary(data_broker)
            val = None if g is None else g["realised"] + g["unreal"]
            kpi(c[2], "Groww P&L", _inr(val, True) if val is not None else "-", "real money, realised + open", _tone(val) if val is not None else "flat")
            kpi(c[3], "Trades today", f"{g['filled']}" if g else "-", f"{g['open']} open now" if g else "could not load")
            kpi(c[4], "Groww funds", f"₹{g['funds']:,.0f}" if g else "-", "available for F&O" if g else "could not load")
        else:
            p = _paper_book(trader)
            pnl = p["realised"] + p["unreal"]
            kpi(c[2], "Today's P&L", _inr(pnl, True), "paper, realised + open", _tone(pnl))
            kpi(c[3], "Trades today", f"{p['filled']}", f"{p['open']} open now")
            ccy = "$" if data_broker.name == "Yahoo" else "₹"
            kpi(c[4], "Paper cash", f"{ccy}{p['cash']:,.0f}" if p["cash"] is not None else "-", "simulated")
    body()


# ============================================================================= right: Groww-style panel
def _pos_rows(trader: AutoTrader, source: str, data_broker: GrowwBroker, status: str = "OPEN") -> list[dict]:
    """Rows shaped like Groww's Positions list: contract, B/S, qty, avg, LTP, P&L."""
    if source != "groww":
        paper = trader.paper
        snap = {p["symbol"]: p for p in trader.snapshot()["positions"]}
        if status != "OPEN":
            symbols = {o.symbol for o in paper.orders()} if paper is not None else set()
            out = []
            for p in snap.values():
                if p["status"] != "CLOSED" or p["symbol"] not in symbols:
                    continue
                entry, qty = float(p["entry"]), int(p["qty"])
                ltp = float(p["exit_price"] if p.get("exit_price") is not None else entry)
                pnl = float(p["pnl"] if p.get("pnl") is not None else (ltp - entry) * qty)
                out.append(dict(symbol=p["symbol"], side="BUY" if qty >= 0 else "SELL", qty=abs(qty), entry=entry, ltp=ltp,
                                pnl=pnl, sl=p.get("sl"), target=p.get("target") or None,
                                note="paper", why=p.get("exit_reason") or "", kind=p.get("kind") or ""))
            return out
        held = paper.positions() if paper is not None else []
        ltps = paper.ltp([p.symbol for p in held]) if held else {}
        rows = []
        for p in held:
            extra = snap.get(p.symbol) or {}
            ltp = float(ltps.get(p.symbol) or p.avg)
            rows.append(dict(symbol=p.symbol, side="BUY" if p.qty >= 0 else "SELL", qty=abs(int(p.qty)), entry=float(p.avg),
                             ltp=ltp, pnl=(ltp - p.avg) * p.qty, sl=extra.get("sl"), target=extra.get("target") or None,
                             note="paper", why="", kind=extra.get("kind") or ""))
        return rows
    if status != "OPEN":
        return []
    pos = data_broker.positions()
    ltps = data_broker.ltp([p.symbol for p in pos]) if pos else {}
    rows = []
    for p in pos:
        ltp = float(ltps.get(p.symbol, p.avg))
        rows.append(dict(symbol=p.symbol, side="BUY" if p.qty >= 0 else "SELL", qty=abs(int(p.qty)), entry=float(p.avg),
                         ltp=ltp, pnl=(ltp - p.avg) * p.qty, sl=None, target=None, note=p.product or "MIS", why="", kind=""))
    return rows


def _pnl_pct(entry: float, ltp: float, side: str) -> float | None:
    if not entry:
        return None
    move = (ltp - entry) / entry * 100
    return move if side == "BUY" else -move


def _pos_card_html(row: dict, closed: bool = False) -> str:
    side = row["side"]
    badge = "buy" if side == "BUY" else "sell"
    pct = _pnl_pct(row["entry"], row["ltp"], side)
    tone = _tone(row["pnl"])
    pct_txt = f"{pct:+.2f}%" if pct is not None else ""
    right_label = "Exit" if closed else "LTP"
    bits = [f'<span class="gp-badge {badge}">{esc(side[0])}</span>', f"Qty {row['qty']}"]
    if row.get("kind"):
        bits.append(esc(row["kind"]))
    if row.get("note"):
        bits.append(esc(row["note"]))
    sl = ""
    if not closed and (row.get("sl") or row.get("target")):
        parts = []
        if row.get("sl"):
            parts.append(f"SL <b>{_ccy()}{row['sl']:,.2f}</b>")
        if row.get("target"):
            parts.append(f"TGT <b>{_ccy()}{row['target']:,.2f}</b>")
        sl = f'<div class="sl">{" · ".join(parts)}</div>'
    why = f'<div class="sl">{esc(row["why"])}</div>' if closed and row.get("why") else ""
    return (
        f'<div class="gp-card"><div class="top"><div class="sym">{esc(row["symbol"])}</div></div>'
        f'<div class="meta">{" · ".join(bits)}</div>'
        f'<div class="px"><div class="avg">Avg <b>{_ccy()}{row["entry"]:,.2f}</b><br>{right_label} <b>{_ccy()}{row["ltp"]:,.2f}</b></div>'
        f'<div class="pnl {tone}">{esc(_inr(row["pnl"], True))}<small>{esc(pct_txt)}</small></div></div>'
        f'{sl}{why}</div>'
    )


def _positions_tab(trader: AutoTrader, data_broker: GrowwBroker) -> None:
    source = "groww" if _view_groww(data_broker) else "paper"
    status = "OPEN"
    if source != "groww":
        status = st.radio("Status", ["Open", "Closed"], horizontal=True, key="fo_pos_status", label_visibility="collapsed")
        status = "OPEN" if status == "Open" else "CLOSED"
    try:
        rows = _pos_rows(trader, source, data_broker, status)
    except Exception as exc:
        st.error(f"Could not load positions: {exc}")
        return
    total = sum(r["pnl"] for r in rows)
    label = "Total P&L" if status == "OPEN" else "Realised P&L"
    sub = f"{len(rows)} position{'s' if len(rows) != 1 else ''}" + (" · open" if status == "OPEN" else " · closed today")
    md(f'<div class="gp-sum"><div class="l">{esc(label)}</div>'
       f'<div class="v {_tone(total)}">{esc(_inr(total, True))}</div><div class="s">{esc(sub)}</div></div>')
    if not rows:
        msg = "No open positions." if status == "OPEN" else "No closed positions today."
        if source == "groww" and status == "OPEN":
            msg += " Your Groww F&O account has none."
        st.info(msg)
        return
    for i, row in enumerate(rows):
        if status == "CLOSED":
            md(_pos_card_html(row, closed=True))
            continue
        left, right = st.columns([5, 1.15], gap="small")
        with left:
            md(_pos_card_html(row))
        with right:
            if st.button("Exit", width="stretch", key=f"fo_x_{source}_{i}_{row['symbol']}"):
                try:
                    st.toast(trader.exit_symbol(row["symbol"]))
                except Exception as exc:
                    st.error(str(exc))
    if status == "OPEN" and st.button("Exit all", width="stretch", key=f"fo_exit_all_{source}"):
        for row in rows:
            try:
                st.toast(trader.exit_symbol(row["symbol"]))
            except Exception as exc:
                st.error(f"{row['symbol']}: {exc}")


def _order_status_view(status: str) -> tuple[str, str]:
    s = (status or "").upper()
    if s == "FILLED":
        return "Executed", "ok"
    if s == "OPEN":
        return "Open", "open"
    if s == "CANCELLED":
        return "Cancelled", "mut"
    if s == "REJECTED":
        return "Rejected", "bad"
    return status or "—", "mut"


def _opt_parts(symbol: str) -> tuple[str, float | None, str]:
    """Parse 'NIFTY26DEC26500CE' or 'SPY|2026-12-19|C|590.0000'."""
    parts = (symbol or "").split("|")
    if len(parts) == 4:
        try:
            return parts[0], float(parts[3]), "CALL" if parts[2] == "C" else "PUT"
        except ValueError:
            pass
    m = re.search(r"^([A-Z]+).*?(\d+)(CE|PE)$", (symbol or "").upper())
    if not m:
        return symbol or "", None, ""
    under, digits, kind = m.group(1), m.group(2), m.group(3)
    strike = float(digits)
    if strike >= 100_000:                          # date digits glued on, e.g. 1823400 → 23400
        strike = float(digits[-5:])
    return under, strike, kind


def _strike_txt(strike: float | None) -> str:
    return "—" if strike is None else f"{strike:,.0f}"


def _order_title(symbol: str) -> str:
    under, strike, kind = _opt_parts(symbol)
    if strike is None:
        return symbol
    word = "CE" if kind == "CE" else "PE" if kind == "PE" else kind
    return f"{under} {_strike_txt(strike)} {word}"


def _first_buy_sell(orders) -> tuple[str, str]:
    """Earliest filled buy and sell strikes, e.g. ('26500 BUY', '26550 SELL')."""
    filled = [o for o in orders if str(o.status).upper() == "FILLED"]
    filled.sort(key=lambda o: o.created or "")
    buy = sell = ""
    for o in filled:
        _, strike, _ = _opt_parts(o.symbol)
        if strike is None:
            continue
        side = str(o.side or "").upper()
        if side == "BUY" and not buy:
            buy = f"{_strike_txt(strike)} BUY"
        elif side == "SELL" and not sell:
            sell = f"{_strike_txt(strike)} SELL"
        if buy and sell:
            break
    return buy, sell


def _order_card_html(o) -> str:
    side = str(o.side or "").upper()
    badge = "buy" if side == "BUY" else "sell"
    label, tone = _order_status_view(o.status)
    time_s = (o.created or "")[-8:]
    qty = f"{int(o.filled)}/{int(o.qty)}" if o.filled and o.filled != o.qty else f"{int(o.qty)}"
    otype = str(o.order_type or "LIMIT").upper()
    ccy = _ccy()
    type_line = otype + (f" · {ccy}{float(o.price):,.2f}" if otype == "LIMIT" and o.price and not o.avg_price else "")
    if o.avg_price:
        px_txt = f'Avg <b>{ccy}{float(o.avg_price):,.2f}</b>'
    elif o.price:
        px_txt = f'Price <b>{ccy}{float(o.price):,.2f}</b>'
    else:
        px_txt = esc(otype)
    _, strike, kind = _opt_parts(o.symbol)
    strike_bit = f'{_strike_txt(strike)} {kind}'.strip() if strike is not None else ""
    meta = [f'<span class="gp-badge {badge}">{esc(side[:1] or "?")}</span>', esc(side)]
    if strike_bit:
        meta.append(f'<b>{esc(strike_bit)}</b>')
    meta += [f"Qty {esc(qty)}", esc(time_s)]
    remark = f'<div class="sl">{esc(o.remark)}</div>' if getattr(o, "remark", "") else ""
    return (
        f'<div class="gp-card"><div class="top"><div class="sym">{esc(_order_title(o.symbol))}</div>'
        f'<span class="gp-st {tone}">{esc(label)}</span></div>'
        f'<div class="meta">{" · ".join(meta)}</div>'
        f'<div class="px"><div class="avg">{esc(type_line)}<br>{px_txt}</div>'
        + (f'<div class="pnl {"up" if side == "BUY" else "dn"}">{esc(_strike_txt(strike))}'
           f'<small>{esc(side)}</small></div>' if strike is not None else "")
        + f'</div>{remark}</div>'
    )


def _orders_tab(trader: AutoTrader, data_broker: GrowwBroker) -> None:
    source = "groww" if _view_groww(data_broker) else "paper"
    try:
        broker = data_broker if source == "groww" else trader.paper
        orders = broker.orders() if broker else []
    except Exception as exc:
        st.error(f"Could not load orders: {exc}")
        return
    filt = st.radio("Status", ["All", "Executed", "Open", "Cancelled", "Rejected"], horizontal=True,
                    key="fo_ord_status", label_visibility="collapsed")
    want = {"Executed": "FILLED", "Open": "OPEN", "Cancelled": "CANCELLED", "Rejected": "REJECTED"}.get(filt)
    shown = [o for o in orders if want is None or str(o.status).upper() == want]
    buy, sell = _first_buy_sell(orders)
    nifty_line = " · ".join(x for x in (buy, sell) if x) or "no filled NIFTY strikes yet"
    book = "Groww" if source == "groww" else "Paper"
    md(f'<div class="gp-sum"><div class="l">Orders</div>'
       f'<div class="v flat">{len(shown)}</div>'
       f'<div class="s">{esc(book)} · {esc(filt.lower())}</div>'
       f'<div class="s" style="margin-top:6px;font-size:.92rem;color:var(--txt)">'
       f'<b>NIFTY</b> {esc(nifty_line)}</div></div>')
    if not shown:
        st.info("No orders yet." if not orders else f"No {filt.lower()} orders.")
        return
    for i, o in enumerate(shown):
        open_ = str(o.status).upper() == "OPEN" and broker is not None
        if open_:
            left, right = st.columns([5, 1.15], gap="small")
            with left:
                md(_order_card_html(o))
            with right:
                if st.button("Cancel", width="stretch", key=f"fo_oc_{source}_{i}_{o.order_id}"):
                    try:
                        broker.cancel(o.order_id)
                        st.toast(f"Cancelled {o.symbol}")
                        st.rerun()
                    except Exception as exc:
                        st.toast(f"Cancel failed: {exc}")
        else:
            md(_order_card_html(o))


def _funds_tab(trader: AutoTrader, data_broker: GrowwBroker, client) -> None:
    if _view_groww(data_broker):
        try:
            f = data_broker.funds()
            c = st.columns(2)
            kpi(c[0], "Groww · available for F&O", f"₹{f.available:,.0f}", "option-buying balance")
            kpi(c[1], "Groww · margin used", f"₹{f.used:,.0f}", "")
        except Exception as exc:
            st.error(f"Could not load Groww funds: {exc}")
    elif trader.paper:
        pf = trader.paper.funds()
        c = st.columns(2)
        kpi(c[0], "Paper · cash", f"{_ccy()}{pf.available:,.0f}", "simulated")
        kpi(c[1], "Paper · realised", _inr(trader.paper.realized, True), "net of charges", _tone(trader.paper.realized))
        if st.button("Reset paper account", key="fo_reset_paper"):
            trader.paper.restore({"cash": trader.paper.start_cash, "start_cash": trader.paper.start_cash, "realized": 0.0, "pos": {}, "orders": []})
            st.rerun()
        return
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


def _num(v) -> float | None:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return None if x != x else x


def _oi_txt(n) -> str:
    n = _num(n) or 0.0
    if n >= 1_00_00_000:
        return f"{n / 1_00_00_000:.2f}Cr"
    if n >= 1_00_000:
        return f"{n / 1_00_000:.2f}L"
    if n >= 1000:
        return f"{n / 1000:.1f}K"
    return f"{n:.0f}"


def _parse_pick(raw: str) -> tuple[float, str] | None:
    """'25900-CE' from a chain price tap. None when it is not a call or put strike."""
    if not raw or "-" not in raw:
        return None
    strike_s, kind = raw.rsplit("-", 1)
    if kind not in ("CE", "PE"):
        return None
    strike = _num(strike_s)
    return None if strike is None else (strike, kind)


def _strike_hit(index, strike: float) -> float | None:
    for k in index:
        if abs(float(k) - strike) < 1e-4:
            return float(k)
    return None


def _oi_cell(oi, mx: float, side: str, itm: bool) -> str:
    n = _num(oi) or 0.0
    w = 0 if n <= 0 else min(100, round(100 * n / mx))
    itm_c = " itm" if itm else ""
    exact = f"{n:,.0f}"
    return (f'<div class="gc-oi {side}{itm_c}"><span class="gc-bar" style="width:{w}%"></span>'
            f'<span title="{exact}">{_oi_txt(n)}</span></div>')


def chain_rows(df: pd.DataFrame, spot: float, atm: float) -> list[dict]:
    """One dict per strike, plus a spot marker between the two strikes the index sits between."""
    if df is None or len(df) == 0:
        return []
    ce_max = max((_num(v) or 0.0) for v in df["ce_oi"]) or 1.0
    pe_max = max((_num(v) or 0.0) for v in df["pe_oi"]) or 1.0
    keys = [float(k) for k in df.index]
    rows: list[dict] = []
    for i, k in enumerate(keys):
        if i and keys[i - 1] < spot < k:
            rows.append({"spot": spot})
        r = df.iloc[i]
        rows.append({
            "k": k, "call_itm": k < spot - 1e-6, "put_itm": k > spot + 1e-6, "atm": abs(k - atm) < 1e-6,
            "ce_oi": r["ce_oi"], "pe_oi": r["pe_oi"], "ce_max": ce_max, "pe_max": pe_max,
            "ce_ltp": r["ce_ltp"], "pe_ltp": r["pe_ltp"],
            "ce_chg": _num(r["ce_chg_pct"]) if "ce_chg_pct" in df.columns else None,
            "pe_chg": _num(r["pe_chg_pct"]) if "pe_chg_pct" in df.columns else None,
        })
    return rows


_chain_ui = None


def _chain_component():
    global _chain_ui
    if _chain_ui is None:
        js = (Path(__file__).parent / "assets" / "fo_chain.js").read_text(encoding="utf-8")
        _chain_ui = st.components.v2.component("fo_chain", js=js, isolate_styles=False)
    return _chain_ui


def _prev(ltp, chg) -> float | None:
    n = _num(ltp)
    c = _num(chg) if chg is not None else None
    if not n or c is None:
        return None
    den = 1 + c / 100
    return round(n / den, 4) if den else None


def _show_chain(df: pd.DataFrame, spot: float, atm: float, pcr: float | None, name: str, selected: str | None, client, cfg):
    """The chain is one component. Prices tick from the local quote feed; a tap reruns only this panel."""
    if df is None or len(df) == 0:
        st.caption("No strikes around the spot.")
        return None
    rows, syms = [], []
    for row in chain_rows(df, spot, atm):
        if "spot" in row:
            rows.append({"spot": float(row["spot"])})
            continue
        k = row["k"]
        src = df.loc[k]
        def sym(col, src=src):
            v = src.get(col) if col in src.index else ""
            return v if isinstance(v, str) else ""
        ce, pe = sym("ce_sym"), sym("pe_sym")
        syms += [s for s in (ce, pe) if s]
        rows.append({
            "k": k, "atm": bool(row["atm"]), "call_itm": bool(row["call_itm"]), "put_itm": bool(row["put_itm"]),
            "ce_sym": ce, "pe_sym": pe,
            "ce_ltp": _num(row["ce_ltp"]) or 0, "pe_ltp": _num(row["pe_ltp"]) or 0,
            "ce_prev": _prev(row["ce_ltp"], row["ce_chg"]), "pe_prev": _prev(row["pe_ltp"], row["pe_chg"]),
            "ce_oi": _oi_cell(row["ce_oi"], row["ce_max"], "ce", row["call_itm"]),
            "pe_oi": _oi_cell(row["pe_oi"], row["pe_max"], "pe", row["put_itm"]),
        })
    url = live_quotes().watch(client, cfg.data.groww_exchange, cfg.data.groww_trading_symbol, syms) if client is not None else ""
    data = {"sig": f"{name}|{[r.get('k') for r in rows]}", "rows": rows, "spot": float(spot), "pcr": None if pcr is None else float(pcr),
            "name": name, "selected": selected or "", "url": url, "index": cfg.data.groww_trading_symbol}
    return _chain_component()(data=data, on_pick_change=lambda: None, key="fo_chain_live")


def _book_pressure(df: pd.DataFrame) -> None:
    """Bid size is buyers waiting, ask size is sellers waiting. Not trades already filled."""
    rows = []
    for k, r in df.iterrows():
        for side, name in (("ce", "Call"), ("pe", "Put")):
            bcol, acol = f"{side}_bid_qty", f"{side}_ask_qty"
            b = _num(r[bcol]) if bcol in df.columns else None
            a = _num(r[acol]) if acol in df.columns else None
            if not b and not a:
                continue
            rows.append({"Strike": f"{float(k):g} {name}", "Buyers": b or 0.0, "Sellers": a or 0.0})
    if not rows:
        st.caption("Buyer and seller size is not on this chain. It shows for strikes near the money once Groww quotes load.")
        return
    chart = pd.DataFrame(rows)
    buy, sell = float(chart["Buyers"].sum()), float(chart["Sellers"].sum())
    st.caption(f"Orders waiting: buyers {buy / (buy + sell):.0%}, sellers {sell / (buy + sell):.0%}. This is the book, not trades already done.")
    st.bar_chart(chart, x="Strike", y=["Buyers", "Sellers"], color=["#22c55e", "#ef4444"], height=240, sort=False)


def _chain_tab(ctx, label: str, cfg, client, trader: AutoTrader) -> None:
    token = client_token(client)
    try:
        exps = _expiries(token, label, now_local(cfg.data).date().isoformat(), cfg, _client=client)
    except Exception as exc:
        st.error(f"Could not load option expiries: {exc}")
        return
    if not exps:
        st.error("No option expiries returned.")
        return
    expiry = st.pills("Expiry", exps, format_func=lambda d: f"{d:%d %b}", default=exps[0], key=f"fo_exp_pill_{label}") or exps[0]
    try:
        snap = _chain(token, label, expiry.isoformat(), cfg, _client=client)
    except Exception as exc:
        st.error(f"Could not load the option chain for {expiry:%d %b}: {exc}")
        return
    for note in snap.notes[:1]:
        st.caption(note)
    df = snap.df[(snap.df.index >= snap.atm - 8 * snap.step) & (snap.df.index <= snap.atm + 8 * snap.step)]
    _book_pressure(df)
    slot = st.empty()
    res = _show_chain(df, snap.spot, snap.atm, snap.pcr_oi, label, st.session_state.get("fo_pick"), client, cfg)
    if res is not None and getattr(res, "pick", None):
        st.session_state["fo_pick"] = res.pick
    picked = _parse_pick(st.session_state.get("fo_pick") or "")
    strike = _strike_hit(snap.df.index, picked[0]) if picked else None
    with slot:
        if picked and strike is not None:
            _ticket(label, cfg, trader, snap, strike, picked[1])
        elif picked:
            st.caption("That strike is not in this expiry. Tap a price below.")
        else:
            st.caption("Tap a price to place that contract. Calls are on the left (green), puts on the right (red). The amber strike is ATM.")


def _ticket(label: str, cfg, trader: AutoTrader, snap, strike: float, kind: str) -> None:
    with st.container(border=True):
        p = kind.lower()
        row = snap.df.loc[strike]
        symbol, ltp = row.get(f"{p}_sym"), float(row[f"{p}_ltp"] or 0)
        if not isinstance(symbol, str) or not symbol:
            st.warning("The chain did not provide a tradable symbol for this contract.")
            return
        lot = cfg.risk.lot_size
        word = "CALL" if kind == "CE" else "PUT"
        where = {"ATM": "At the money", "ITM": "In the money", "OTM": "Out of the money"}.get(moneyness(strike, snap.atm, kind), "")
        md(f'<div class="gc-pick {"up" if kind == "CE" else "dn"}"><b>{esc(label)} {strike:g} {word}</b>'
           f'<span>{esc(where)} · <span data-live-sym="{esc(symbol)}">{_ccy()}{ltp:,.2f}</span> · 1 lot = {lot}</span></div>')
        c = st.columns(3)
        lots = c[0].number_input("Lots", 1, HARD_MAX_LOTS, 1, 1, key="fo_t_lots")
        otype = c[1].radio("Type", ["LIMIT", "MARKET"], horizontal=True, key="fo_t_type")
        price = c[2].number_input("Price", 0.05, 100000.0, max(ltp, 0.05), 0.05, key=f"fo_t_price_{symbol}", disabled=otype == "MARKET")
        manage = st.checkbox("Let the algo manage stop-loss / target / trailing for this trade", False, key="fo_t_manage")
        st.caption(f"Approx. cost {_ccy()}{(price if otype == 'LIMIT' else ltp) * lot * lots:,.0f}")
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


_INFO_TAB = "🕯 Candle info"


def _open_clicked_pattern(label: str) -> None:
    """A new click on the chart selects that pattern and switches to Candle info."""
    clicked = st.session_state.get(pattern_state_key(f"fo_tv_{label}"))
    if not isinstance(clicked, dict) or clicked.get("name") not in pattern_catalog():
        return
    sig = (clicked.get("name"), clicked.get("t"))
    if sig == st.session_state.get("fo_candle_sig"):
        return
    st.session_state["fo_candle_sig"] = sig
    st.session_state["fo_candle_pick"] = clicked["name"]
    st.session_state["fo_side_tab"] = _INFO_TAB
    st.session_state["fo_side_open"] = True
    st.session_state[f"fo_cinfo_{clicked['name']}"] = True


def _candle_info(label: str) -> None:
    """Pattern picture and the plain-language read. A click on the chart selects that pattern."""
    clicked = st.session_state.get(pattern_state_key(f"fo_tv_{label}"))
    names = list(pattern_catalog())
    if st.session_state.get("fo_candle_pick") not in names:
        st.session_state["fo_candle_pick"] = names[0]
    choice = st.selectbox("Pattern", names, key="fo_candle_pick")
    with st.expander(choice, expanded=True, key=f"fo_cinfo_{choice}"):
        render_pattern_info(choice, clicked if isinstance(clicked, dict) else None)
    st.caption("Click a name on the chart. This box opens on that pattern.")


def _right_panel(ctx, label: str, cfg, client, trader: AutoTrader, data_broker: GrowwBroker) -> None:
    @st.fragment(key="fo_side")
    def body() -> None:
        with st.container(border=True):
            _open_clicked_pattern(label)
            tabs = st.tabs(
                ["📈 Option chain", "💼 Positions", "🧾 Orders", "💰 Funds", "⚙️ Algo settings", _INFO_TAB],
                key="fo_side_tab", default="📈 Option chain", on_change="rerun")
            with tabs[0]:
                _chain_tab(ctx, label, cfg, client, trader)
            with tabs[1]:
                _positions_tab(trader, data_broker)
            with tabs[2]:
                _orders_tab(trader, data_broker)
            with tabs[3]:
                _funds_tab(trader, data_broker, client)
            with tabs[4]:
                _setting_widgets(ctx, trader)
            with tabs[5]:
                _candle_info(label)
    body()


# ============================================================================= page
def render(ctx) -> None:
    md(_CSS)
    us = ctx.market_key == "US"
    st.session_state["fo_ccy"] = "$" if us else "₹"
    client = None if us else st.session_state.get("groww")
    if not us and ctx.market_key != "IN":
        st.info("F&O Trading is built for India (Groww) and the US (paper). Switch the market in the sidebar.")
        return
    if not us and client is None:
        st.info("Connect your Groww account from the sidebar (🔐 Connect Groww) to see your F&O account, option chain and run the algo. "
                "Paper mode also needs the connection, because it uses live option prices.")
        return

    trader = get_us_trader() if us else get_trader()
    if us:
        if trader.mode != "PAPER":
            trader.set_paper()
    else:
        _sync_exec_mode(trader)
    _load_settings(ctx)
    # A session halted by the old daily loss / trade cap should trade again. Error halts stay put.
    if trader.day.halted and any(s in (trader.day.halt_reason or "") for s in ("Daily loss", "Max trades", "₹5,000")):
        trader.resume()
    names = _choice_labels(ctx)
    pick_key = "fo_u_us" if us else "fo_u"
    if pick_key not in st.session_state or st.session_state[pick_key] not in names:
        st.session_state[pick_key] = names[0]
    label = st.session_state[pick_key]
    algo = _algo_cfg(ctx)
    needed = list(dict.fromkeys([label, *algo.underlyings]))
    app_cfgs = {u: _cfg_for(ctx, u) for u in needed}
    feed_key = (ctx.market_key, client_token(client), algo.interval, algo.pref, tuple(sorted((k, v.risk.lot_size, v.signal.moderate_threshold) for k, v in app_cfgs.items())))
    feed_slot = "fo_feeds_us" if us else "fo_feeds"
    if st.session_state.get("fo_feed_key") != feed_key:
        st.session_state["fo_feed_key"] = feed_key
        bias = None if us else oci_view.get_service().option_bias
        st.session_state[feed_slot] = (make_analysis_fn(client, app_cfgs, algo, bias_fn=bias), make_chain_fn(client, app_cfgs))
    data_broker = ChainQuoteBroker(app_cfgs) if us else GrowwBroker(client)
    trader.chain_gate = _chain_gate
    trader.configure(algo, app_cfgs, *st.session_state[feed_slot], data_broker)
    if us and trader.paper is not None:
        trader.paper.slippage = app_cfgs[label].costs.slippage_points

    _top_strip(trader, data_broker)
    with st.container(key="fo_head"):
        pick, px = st.columns([1.1, 3], gap="small", vertical_alignment="center")
        with pick:
            label = st.selectbox("F&O", names, key=pick_key, label_visibility="collapsed")
        with px:
            price_slot = st.empty()
    _open_clicked_pattern(label)
    side_open = st.session_state.get("fo_side_open", True)
    with st.container(key="fo_board" if side_open else "fo_board_shut"):
        left, right = st.columns([1.55, 1] if side_open else [1, 0.04], gap="small", vertical_alignment="top")
        with left:
            _chart_block(ctx, label, app_cfgs[label], client, trader, price_slot)
            if us:
                t_algo, t_log = st.tabs(["⚙️ Algorithm", "📋 Activity & P&L"])
            else:
                t_algo, t_log, t_oci = st.tabs(["⚙️ Algorithm", "📋 Activity & P&L", "🧠 Chain intelligence"])
        with t_algo:
            _controls(ctx, trader, client)
        with t_log:
            _activity(trader, data_broker)
        if not us:
            with t_oci:
                oci_view.render(ctx, auto_refresh=False)
        with right:
            if st.button(">" if side_open else "<", key="fo_side_toggle", help="Hide the side panel" if side_open else "Show the side panel"):
                st.session_state["fo_side_open"] = not side_open
                st.rerun()
            if side_open:
                _right_panel(ctx, label, app_cfgs[label], client, trader, data_broker)
    st.caption("Educational tool, not investment advice. Options can lose their entire premium. Backtests of this signal engine have been modest "
               "(roughly 45% win rate), so start in Paper mode and verify the results yourself before using real money.")
