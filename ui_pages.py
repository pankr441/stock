"""The pages of the app. Each page answers one question and says so at the top."""
import streamlit as st

import bm_view
import fo_view
import groww_panel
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
    page_header("F&O Trading", "Your Groww F&O account with live NIFTY charts and option chain, plus an algorithm that can buy Calls and Puts "
                "and manage the exits. Paper mode by default; real orders only after you arm Live mode.",
                pill("Paper by default", "acc") + pill("Manual mode always available", "flat"))
    fo_view.render(c)


def home() -> None:
    c = _ctx()
    _header(c, "Live Signal", f"Is now a good time to buy a {_word(c.cfg.data.call_label)} or a {_word(c.cfg.data.put_label)}? "
                              "The answer below updates live.")
    sv.live_signal_page(c.cfg, c.pref, c.interval, c.view, c.store)


def option_chain_intel() -> None:
    c = _ctx()
    _header(c, "Option Chain Intelligence", "Reads the live NIFTY option chain (open interest, change in OI, PCR, IV, volume) together with price action and indicators, "
                                            "and tells you whether conditions favour BUY CALL, BUY PUT or NO TRADE - with the reasons.")
    oci_view.render(c)


def market_intel() -> None:
    c = _ctx()
    _header(c, "Market Overview", "Everything that could move Nifty, in one place: world markets, big investors (FII/DII), options, the economy, news and charts. "
                                  "It adds them up into a score and explains why.")
    if c.market_key != "IN":
        st.info("Market Overview is built for the Indian market (NIFTY 50). Switch the market in the sidebar to India.")
        return
    mi_view.render(c.cfg, c.pref, c.interval, c.store)


def benchmark() -> None:
    c = _ctx()
    _header(c, "Quick Checklist", "A simple checklist: today's gap, yesterday's high / low, VWAP, trend, moving averages and the 52-week range. "
                                  "Each point leans Call or Put and together they give a verdict, tested on 15 years of past data.")
    if c.market_key != "IN":
        st.info("The Quick Checklist is built for the Indian market (NIFTY 50). Switch the market in the sidebar to India.")
        return
    bm_view.render(c.cfg, c.pref, c.interval, c.store)


def prediction() -> None:
    c = _ctx()
    _header(c, "Tomorrow's Prediction", "Will the market close higher or lower next trading day? "
            "Shown only when the model is confident - and always with its real track record.")
    prediction_view.render(c.market_key)


def track() -> None:
    c = _ctx()
    _header(c, "Track Record", "How often were the signals right? Every past signal is scored - nothing is hidden.")
    sv.track_record_page(c.cfg, c.pref, c.interval, c.store)


# ---------------------------------------------------------------- explore
def watchlist() -> None:
    c = _ctx()
    _header(c, "Watchlist", "Candlestick charts for several stocks at once, refreshing on their own.")
    live_view.render(c.market_key)


def options() -> None:
    c = _ctx()
    _header(c, "Options Chain", "Every strike with its price, open interest and volume. Used to pick the option to buy.")
    sv.options_page(c.cfg, c.pref, c.interval)


def indicators() -> None:
    c = _ctx()
    _header(c, "Indicators & Patterns", "The technical readings behind the signal, in one table.")
    sv.indicators_page(c.cfg, c.pref, c.interval, c.refresh)


def trader_details() -> None:
    c = _ctx()
    _header(c, "Signal Details", "All the numbers and the full analysis chart behind the current signal.")
    sv.trader_details_page(c.cfg, c.pref, c.interval, c.refresh, c.view, c.store)


# ---------------------------------------------------------------- practice
def paper() -> None:
    c = _ctx()
    _header(c, "Practice Trading", "Practice with pretend money, plus a calculator for how many lots to trade. No real orders are ever placed.")
    sv.risk_paper_page(c.cfg, c.pref, c.interval, c.refresh, c.store)


def backtest() -> None:
    c = _ctx()
    _header(c, "Backtest", "Replay the rules on past days, including brokerage, slippage and charges.")
    sv.backtest_page(c.cfg, c.pref, c.interval)


# ---------------------------------------------------------------- account
def holdings() -> None:
    page_header("My Holdings", "Your Groww portfolio with live prices and profit/loss.")
    groww_panel.holdings_page()


def settings() -> None:
    c = _ctx()
    page_header("Settings", "Fine-tune indicators, signal rules, risk limits and costs. Changes apply to every page. "
                "The defaults are sensible - most people never need this.")
    if st.button("Reset everything to defaults"):
        reset_settings()
        st.rerun()
    cfg = sv.settings_form(c.cfg, as_page=True)
    save_config(c.base, cfg)
    st.success("Settings are applied automatically.")


def help_page() -> None:
    c = _ctx()
    page_header("Help", "New here? Start with these three steps.")
    st.markdown(f"""
#### Start in 3 steps
1. **Pick the market and instrument** in the sidebar (India or US).
2. Open **Live Signal**. A big **green** card means *buy a {_word(c.cfg.data.call_label)}* (price expected to rise), a **red** card means *buy a {_word(c.cfg.data.put_label)}* (price expected to fall), and a **grey** card means *no trade - wait*.
3. Follow the numbered steps: the price to enter, the **stop-loss** (where to get out if wrong) and the **targets** (where to take profit).

#### What each page is for
| Page | Question it answers |
|---|---|
| **Live Signal** | Should I buy a Call or a Put right now? (For Nifty 50 it also shows whether Market Overview agrees - for information only.) |
| **Market Overview** (India) | What are world markets, big investors (FII/DII), options, the economy and news saying, all added up into one score? |
| **Option Chain Intelligence** (India) | What is the live NIFTY option chain saying (support, resistance, PCR, OI build-up)? Does it favour BUY CALL, BUY PUT or NO TRADE, and why? |
| **Quick Checklist** (India) | A simple checklist (gap, yesterday's high/low, VWAP, trend, moving averages...). Does it say Call or Put, and did that work in the past? |
| **Tomorrow's Prediction** | Will the market go up or down next day? How reliable is that? |
| **Track Record** | How often have the signals been right? |
| **Watchlist** | How are several stocks moving? |
| **Options Chain / Indicators / Signal Details** | The detailed numbers behind a signal. |
| **Practice Trading / Backtest** | Practise with pretend money, and test the rules on past data. |
| **F&O Trading** (India) | Your Groww F&O account, option chain, order ticket, and the auto-trading algorithm (Paper or Live). |

#### Good to know
- Nothing here places real orders except the **F&O Trading** page, and only after you switch it to Live mode and type the arming phrase. Everything else is a learning and decision-support tool, **not investment advice**{" and not SEBI-registered advice" if c.market_key == "IN" else ""}.
- Markets are unpredictable. The app shows its real accuracy so you can judge it for yourself - it is modest, not magic.
- Light or dark look: press **◐ Light / dark mode** in the sidebar (or use the ⋮ menu → Theme if you see it).
- Prices from Yahoo can be delayed; every screen says whether data is LIVE, DELAYED or from a closed market.
""")
    st.markdown("#### Glossary")
    st.markdown(GLOSSARY)
    with st.expander("How the signal is built (for the curious)"):
        sv.method_page(c.cfg)
