"""The pages of the app. Each page answers one question and says so at the top."""
import streamlit as st

import bm_view
import fo_view
import groww_panel
import stock_view
import live_view
import mi_view
import oci_view
import prediction_view
import signals_view as sv
from signal_explainer import GLOSSARY
from ui_context import Ctx, reset_settings, save_config
from ui_kit import page_header, pill


def _ctx() -> Ctx:
    return st.session_state["_ctx"]


def _hours(c: Ctx) -> str:
    m = c.market
    return f"{m.open[0]:02d}:{m.open[1]:02d}-{m.close[0]:02d}:{m.close[1]:02d} {m.tz_label}"


def _header(c: Ctx, title: str, subtitle: str) -> None:
    """Same header on every page: title, one-line purpose, and the instrument + session hours it refers to."""
    page_header(title, subtitle, pill(c.cfg.data.name, "acc") + pill(_hours(c), "flat"))


# ---------------------------------------------------------------- trade
def _word(label: str) -> str:
    """'CE'/'PE' stay as they are; 'CALL'/'PUT' become 'Call'/'Put'."""
    return label if len(label) == 2 else label.title()


def fo_trading() -> None:
    c = _ctx()
    if c.market_key == "US":
        page_header("F&O Trading", "US options on paper, with the same algo as India. No real US orders.",
                    pill("Paper only", "acc") + pill("Same BUY / SELL rules", "flat"))
    else:
        page_header("F&O Trading", "Groww account, option chain and the algo. Paper until you arm Live mode.",
                    pill("Paper by default", "acc") + pill("Manual always available", "flat"))
    fo_view.render(c)


def stocks() -> None:
    c = _ctx()
    page_header("Stocks", "Normal NSE shares on Groww. Delivery or intraday. Not F&O.",
                pill("Real orders", "down") + pill("PIN required", "flat"))
    stock_view.render(c)


def home() -> None:
    c = _ctx()
    _header(c, "Live Signal", f"Buy a {_word(c.cfg.data.call_label)} or a {_word(c.cfg.data.put_label)}, or wait.")
    sv.live_signal_page(c.cfg, c.pref, c.interval, c.view, c.store)


def option_chain_intel() -> None:
    c = _ctx()
    _header(c, "Option Chain Intelligence", "Call, Put, or no trade, from the live chain and the price.")
    oci_view.render(c)


def market_intel() -> None:
    c = _ctx()
    _header(c, "Market Overview", "World markets, FII/DII, news and charts, added into one score.")
    if c.market_key != "IN":
        st.info("Market Overview is built for the Indian market (NIFTY 50). Switch the market in the sidebar to India.")
        return
    mi_view.render(c.cfg, c.pref, c.interval, c.store)


def benchmark() -> None:
    c = _ctx()
    _header(c, "Quick Checklist", "Gap, yesterday's high and low, VWAP and trend. One Call or Put.")
    if c.market_key != "IN":
        st.info("The Quick Checklist is built for the Indian market (NIFTY 50). Switch the market in the sidebar to India.")
        return
    bm_view.render(c.cfg, c.pref, c.interval, c.store)


def prediction() -> None:
    c = _ctx()
    _header(c, "Tomorrow's Prediction", "Next-day up or down, only when the model is confident.")
    prediction_view.render(c.market_key)


def track() -> None:
    c = _ctx()
    _header(c, "Track Record", "How often the past signals were right.")
    sv.track_record_page(c.cfg, c.pref, c.interval, c.store)


# ---------------------------------------------------------------- explore
def watchlist() -> None:
    c = _ctx()
    _header(c, "Watchlist", "Several charts on one screen.")
    live_view.render(c.market_key)


def options() -> None:
    c = _ctx()
    _header(c, "Options Chain", "Price, open interest and volume at each strike.")
    sv.options_page(c.cfg, c.pref, c.interval)


def indicators() -> None:
    c = _ctx()
    _header(c, "Indicators", "The readings behind the signal.")
    sv.indicators_page(c.cfg, c.pref, c.interval, c.refresh)


def trader_details() -> None:
    c = _ctx()
    _header(c, "Signal Details", "The numbers behind the current signal.")
    sv.trader_details_page(c.cfg, c.pref, c.interval, c.refresh, c.view, c.store)


# ---------------------------------------------------------------- practice
def paper() -> None:
    c = _ctx()
    _header(c, "Practice Trading", "Pretend money only. No real orders.")
    sv.risk_paper_page(c.cfg, c.pref, c.interval, c.refresh, c.store)


def backtest() -> None:
    c = _ctx()
    _header(c, "Backtest", "Replay the rules on past days, after costs.")
    sv.backtest_page(c.cfg, c.pref, c.interval)


# ---------------------------------------------------------------- account
def holdings() -> None:
    page_header("My Holdings", "Groww shares, live price and profit or loss.")
    groww_panel.holdings_page()


def settings() -> None:
    c = _ctx()
    page_header("Settings", "Indicators, signal rules, risk and costs. Applies on every page.")
    if st.button("Reset everything to defaults"):
        reset_settings()
        st.rerun()
    cfg = sv.settings_form(c.cfg, as_page=True)
    save_config(c.base, cfg)
    st.success("Settings are applied automatically.")


def help_page() -> None:
    c = _ctx()
    page_header("Help", "How to read a Call, a Put, or a wait.")
    st.markdown(f"""
#### Start in 3 steps
1. **Pick the market and instrument** in the sidebar (India or US).
2. Open **Live Signal**. A big **green** card means *buy a {_word(c.cfg.data.call_label)}* (price expected to rise), a **red** card means *buy a {_word(c.cfg.data.put_label)}* (price expected to fall), and a **grey** card means *no trade - wait*.
3. Follow the numbered steps: the price to enter, the **stop-loss** (where to get out if wrong) and the **targets** (where to take profit).

#### What each page is for
The sidebar shows **Stocks**, **F&O Trading** and **Live Signal**. Everything else is under **More tools**.

| Page | Question it answers |
|---|---|
| **Stocks** | Buy or sell a normal share (delivery or intraday). |
| **F&O Trading** | Groww account, option chain and the algo. |
| **Live Signal** | Buy a Call, buy a Put, or wait? |
| **More tools** | Tomorrow's prediction, settings, help, market overview, option chain, checklist, track record, watchlist, practice, backtest and holdings. |

#### Good to know
- **Stocks** sends real share orders after your Groww PIN. **F&O Trading** sends real option orders only after you switch it to Live mode and enter the same PIN. Everything else is a learning and decision-support tool, **not investment advice**{" and not SEBI-registered advice" if c.market_key == "IN" else ""}.
- Markets are unpredictable. The app shows its real accuracy so you can judge it for yourself - it is modest, not magic.
- Light or dark look: press **◐ Light / dark mode** in the sidebar (or use the ⋮ menu → Theme if you see it).
- Prices from Yahoo can be delayed; every screen says whether data is LIVE, DELAYED or from a closed market.
""")
    st.markdown("#### Glossary")
    st.markdown(GLOSSARY)
    with st.expander("How the signal is built (for the curious)"):
        sv.method_page(c.cfg)
