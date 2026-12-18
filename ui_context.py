"""What the sidebar selects (market, instrument, candle size...) and the resulting configuration."""
from dataclasses import dataclass

import streamlit as st

from config import INTERVAL_MINUTES, AppConfig
from database import get_store
from markets import MARKETS, MarketSpec, Underlying, build_config, custom_underlying

_SIDEBAR_KEYS = {"sg_underlying_IN", "sg_underlying_US", "sg_custom_sym_IN", "sg_custom_sym_US", "sg_interval", "sg_provider", "sg_refresh", "sg_bars", "sg_v_bb", "sg_v_sr", "sg_v_pat"}


@dataclass
class Ctx:
    market_key: str
    market: MarketSpec
    underlying: Underlying
    base: AppConfig
    cfg: AppConfig            # base + any settings the user saved
    store: object
    interval: str
    pref: str
    refresh: int
    view: dict


def choose_instrument(market: MarketSpec) -> Underlying:
    """Sidebar instrument picker. Hidden when the market only offers one instrument."""
    custom_label = market.custom_label
    labels = [u.label for u in market.underlyings]
    choices = labels + [custom_label]
    # Per-market keys: a shared key makes the browser keep showing the other market's selection.
    pick = st.selectbox("Instrument", choices, key=f"sg_underlying_{market.key}",
                        help="Indices and popular F&O stocks, or type any symbol under 'Custom'.")
    if pick == custom_label:
        sym = st.text_input("NSE symbol" if market.key == "IN" else "US ticker", market.default_custom, key=f"sg_custom_sym_{market.key}",
                            help="For NSE stocks type the plain symbol, e.g. WIPRO, SBIN, TATASTEEL.")
        u = custom_underlying(market, sym or market.default_custom)
        if market.key == "IN" and u.lot_size == 1:
            st.caption("⚠️ Lot size for this stock isn't known. Set the real value in Settings → Risk ('Units per lot').")
        return u
    return market.underlyings[labels.index(pick)]


def saved_config(base: AppConfig) -> AppConfig:
    """The user's saved settings if they belong to this instrument, else the market defaults."""
    saved = st.session_state.get("cfg_saved")
    sig = (base.data.market, base.data.yahoo_symbol)
    return saved[1] if saved and saved[0] == sig else base


def save_config(base: AppConfig, cfg: AppConfig) -> None:
    st.session_state["cfg_saved"] = ((base.data.market, base.data.yahoo_symbol), cfg)


def reset_settings() -> None:
    ss = st.session_state
    ss.pop("cfg_saved", None)
    for k in list(ss.keys()):
        if k.startswith("sg_") and k not in _SIDEBAR_KEYS:
            del ss[k]


def quick_settings(market: MarketSpec) -> tuple[str, str, int, dict]:
    """Candle size and chart options (sidebar). Returns (interval, provider, refresh_seconds, view)."""
    with st.expander("Chart & data options"):
        if not st.session_state.get("_candle_default_1m"):
            st.session_state["sg_interval"] = "1m"
            st.session_state["_candle_default_1m"] = True
        interval = st.selectbox("Candle size", list(INTERVAL_MINUTES), index=0, key="sg_interval",
                                help="Each candle summarises this much time. Starts at 1 minute.")
        if market.has_groww:
            pref = "groww"
            st.caption("Data source: Groww")
        else:
            pref = "yahoo"
            st.caption("Data source: Yahoo Finance (may be delayed)")
        if not st.session_state.get("_refresh_default_5s"):
            st.session_state["sg_refresh"] = 5
            st.session_state["_refresh_default_5s"] = True
        refresh = st.selectbox("Auto-refresh (detail pages)", [5, 10, 15, 30, 60], index=0, format_func=lambda s: f"{s} s", key="sg_refresh")
        bars = st.slider("Candles shown", 60, 400, 150, 10, key="sg_bars")
        view = {"bars": bars, "bb": st.checkbox("Bollinger Bands", True, key="sg_v_bb"),
                "sr": st.checkbox("Support / resistance", True, key="sg_v_sr"),
                "patterns": st.checkbox("Candle patterns", True, key="sg_v_pat"), "signals": True}
    return interval, pref, refresh, view


def build_context(market_key: str, underlying: Underlying, interval: str, pref: str, refresh: int, view: dict) -> Ctx:
    market = MARKETS[market_key]
    base = build_config(market, underlying)
    cfg = saved_config(base)
    store, warn = get_store(cfg.db)
    if warn:
        st.sidebar.warning(warn)
    return Ctx(market_key, market, underlying, base, cfg, store, interval, pref, refresh, view)
