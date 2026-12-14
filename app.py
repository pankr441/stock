"""Market Signals - Indian and US markets. Run with: streamlit run app.py

Sidebar : logo, market + instrument (with a live status card), navigation, chart options, Groww account.
Main    : one page at a time; each page answers one question (see ui_pages.py).
"""
import streamlit as st

import groww_panel
import ui_pages as pg
from data_provider import market_open
from markets import MARKETS, build_config
from ui_context import build_context, choose_instrument, quick_settings
from ui_kit import esc, inject_css, md, nav_group, theme_sync, theme_toggle

st.set_page_config(page_title="Market Signals", page_icon=":material/candlestick_chart:", layout="wide", initial_sidebar_state="expanded")
inject_css()

# Widget/state prefixes that hold market-specific values (currency, symbols, risk sizes).
_MARKET_STATE_PREFIXES = ("sg_", "lv_", "pr_", "live_", "cfg_", "tr_", "mi_", "bm_", "oci_")
_MARKET_STATE_KEYS = ("watch", "custom_symbols", "out")

_LOGO = ('<svg width="20" height="20" viewBox="0 0 20 20" fill="none"><path d="M5 2v16M15 4v13" stroke="#22c55e" stroke-width="1.4"/>'
         '<rect x="3" y="6" width="4" height="7" rx="1" fill="#22c55e"/><rect x="13" y="8" width="4" height="6" rx="1" fill="#ef4444"/>'
         '<path d="M10 1v18" stroke="#3b82f6" stroke-width="1.4"/><rect x="8" y="5" width="4" height="9" rx="1" fill="#3b82f6"/></svg>')


def build_pages(market_key: str) -> dict[str, list]:
    P = lambda fn, title, icon, path, **kw: st.Page(fn, title=title, icon=f":material/{icon}:", url_path=path, **kw)
    return {
        "Trade": [P(pg.fo_trading, "F&O Trading", "bolt", "fo-trading")] if market_key == "IN" and MARKETS[market_key].has_groww else [],
        "Market": [P(pg.home, "Live Signal", "sensors", "live-signal", default=True)]
                  + ([P(pg.market_intel, "Market Overview", "hub", "market-intelligence"), P(pg.option_chain_intel, "Option Chain Intelligence", "query_stats", "option-chain-intelligence"),
                      P(pg.benchmark, "Quick Checklist", "checklist", "benchmark-call-put")]
                     if market_key == "IN" else [])
                  + [P(pg.prediction, "Tomorrow's Prediction", "auto_graph", "tomorrow"), P(pg.track, "Track Record", "fact_check", "track-record")],
        "Explore": [P(pg.watchlist, "Watchlist", "visibility", "watchlist"), P(pg.options, "Options Chain", "table_chart", "options-chain"),
                    P(pg.indicators, "Indicators", "show_chart", "indicators"), P(pg.trader_details, "Signal Details", "receipt_long", "trader-details")],
        "Practice": [P(pg.paper, "Practice Trading", "shield", "paper-trades"), P(pg.backtest, "Backtest", "science", "backtest")],
        "Account": ([P(pg.holdings, "My Holdings", "account_balance_wallet", "holdings")] if MARKETS[market_key].has_groww else [])
                   + [P(pg.settings, "Settings", "tune", "settings"), P(pg.help_page, "Help", "help", "help")],
    }


# One plain-English line under each menu item.
NAV_HINT = {
    "fo-trading": "Groww F&O account, option chain, auto-trading algo",
    "live-signal": "Buy a Call or Put right now?",
    "market-intelligence": "World markets, FII/DII, news: where may Nifty go?",
    "option-chain-intelligence": "Live NIFTY option chain: Call, Put or no trade?",
    "benchmark-call-put": "Simple checklist: gap, trend, VWAP... gives Call or Put",
    "tomorrow": "Will the market close up or down tomorrow?",
    "track-record": "How many past signals won or lost",
    "watchlist": "Charts of many stocks together",
    "options-chain": "Call and Put prices for every strike",
    "indicators": "The chart readings behind the signal",
    "trader-details": "All the numbers behind the signal",
    "paper-trades": "Trade with pretend money. No real orders",
    "backtest": "Would these rules have worked in the past?",
    "holdings": "Your Groww shares, live",
    "settings": "Change the rules (optional)",
    "help": "Start here",
}


def context_card(market, underlying) -> None:
    """Which market and instrument everything on screen refers to, and whether the market is open."""
    cfg = build_config(market, underlying)
    is_open = market_open(cfg.data)
    where = "India · NSE" if market.key == "IN" else "United States · NYSE / Nasdaq"
    hours = f"{market.open[0]:02d}:{market.open[1]:02d}-{market.close[0]:02d}:{market.close[1]:02d} {market.tz_label}"
    md(f'<div class="ctx"><div class="top"><span>{esc(where)}</span><span class="pill p-{"up" if is_open else "flat"}">{"OPEN" if is_open else "CLOSED"}</span></div>'
       f'<div class="sym">{esc(underlying.label)}</div>'
       f'<div class="meta"><span class="dot {"on" if is_open else ""}"></span>{esc(hours)} · {esc(market.currency)}</div></div>')


with st.sidebar:
    md(f'<div class="brand"><div class="lg">{_LOGO}</div><div class="nm">Market<b>Signals</b>'
       '<small>Options signal terminal</small></div></div>')

    labels = {spec.label: key for key, spec in MARKETS.items()}
    choice = st.selectbox("Market", list(labels), key="market_choice")
    market_key = labels[choice]
    market = MARKETS[market_key]
    if st.session_state.get("market_key") not in (None, market_key):
        for k in list(st.session_state.keys()):
            if k.startswith(_MARKET_STATE_PREFIXES) or k in _MARKET_STATE_KEYS:
                del st.session_state[k]
    st.session_state["market_key"] = market_key

    underlying = choose_instrument(market)
    context_card(market, underlying)

    groups = build_pages(market_key)
    current = st.navigation([p for g in groups.values() for p in g], position="hidden")
    active = next(p.url_path for g in groups.values() for p in g if p is current)
    theme_sync(["/"] + [f"/{p.url_path}" for g in groups.values() for p in g if p.url_path])
    # Highlight the open page (page links expose no "current" attribute, so each link sits in a keyed container).
    md(f'<style>.st-key-nav_{active} [data-testid="stPageLink-NavLink"]{{background:rgba(59,130,246,.15);border-left-color:#3b82f6;'
       f'color:var(--txt)!important}}.st-key-nav_{active} [data-testid="stPageLink-NavLink"] p{{font-weight:700}}</style>')
    for title, pages in groups.items():
        if not pages:
            continue
        nav_group(title)
        for p in pages:
            with st.container(key=f"nav_{p.url_path}"):
                st.page_link(p, label=p.title, icon=p.icon)
                md(f'<div class="navhint">{esc(NAV_HINT.get(p.url_path or "live-signal", ""))}</div>')

    st.markdown("<div style='height:.4rem'></div>", unsafe_allow_html=True)
    theme_toggle()
    interval, pref, refresh, view = quick_settings(market)
    if market.has_groww:
        groww_panel.render_sidebar()
    md(f'<div class="foot">Educational use only - not investment advice'
       f'{" and not SEBI-registered advice" if market_key == "IN" else ""}. Signals and predictions can be wrong. '
       'Real orders are sent only from the F&O Trading page, and only after you arm Live mode.</div>')

st.session_state["_ctx"] = build_context(market_key, underlying, interval, pref, refresh, view)
current.run()
