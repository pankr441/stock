"""Candlestick pattern study UI: train on history, check on unseen data, and (optionally) let validated patterns join the signals.

The maths lives in pattern_stats.py; this module only asks for the data, runs the study on request and lays out the result.
"""
from dataclasses import replace
from datetime import timedelta

import pandas as pd
import streamlit as st

from candlestick_patterns import CORE_PATTERNS, active_patterns
from config import INTERVAL_MINUTES, AppConfig
from data import fetch_history
from data_provider import DataUnavailable, cached_history, client_token, completed_only, now_local
from pattern_stats import run_study
from technical_indicators import compute_indicators
from ui_components import render_metric_row
from ui_kit import DOWN, FLAT, GREEN_BG, UP, WARN, md

_SOURCES = ["Daily candles (10 years)", "Recent candles (current candle size)"]


@st.cache_data(ttl=3600, show_spinner=False)
def _daily(symbol: str) -> pd.DataFrame:
    return fetch_history(symbol, "10y")


def _set_extra(cfg: AppConfig, names: tuple) -> None:
    """Enable (or reset) the extended patterns for every page; the saved settings belong to this instrument."""
    new = replace(cfg, patterns=replace(cfg.patterns, extra=tuple(names)))
    st.session_state["cfg_saved"] = ((cfg.data.market, cfg.data.yahoo_symbol), new)


def _style(t: pd.DataFrame, used: set):
    def verdict(v):
        return {"Validated": f"background-color:{GREEN_BG};color:{UP};font-weight:700", "No edge": f"color:{FLAT}",
                "Too few examples": f"color:{WARN}"}.get(v, "")

    def sign(v):
        return "" if pd.isna(v) else f"color:{UP}" if v > 0 else f"color:{DOWN}" if v < 0 else ""

    t = t.assign(**{"In signals": ["Yes" if p in used else "No" for p in t["Pattern"]]})
    cols = ["Pattern", "Direction", "Seen", "Hit %", "Baseline %", "Edge (pts)", "Avg move %", "Train edge", "Test n", "Test edge", "Verdict", "In signals"]
    fmt = {"Hit %": "{:.1f}", "Baseline %": "{:.1f}", "Edge (pts)": "{:+.1f}", "Avg move %": "{:+.2f}", "Train edge": "{:+.1f}", "Test edge": "{:+.1f}"}
    return (t[cols].style.map(verdict, subset=["Verdict"]).map(sign, subset=["Edge (pts)", "Train edge", "Test edge", "Avg move %"])
            .format(fmt, na_rep="-"))


def render_pattern_study(cfg: AppConfig, pref: str, interval: str, client) -> None:
    @st.fragment
    def body():
        st.markdown("##### Candlestick pattern study")
        st.caption("Do candlestick patterns actually predict price on this instrument? Each directional pattern is measured on the first 60% of the "
                   "history, then re-checked on the unseen last 40%. A hit is the price moving the way the pattern claims within the next few candles, "
                   "compared with how often that happens after any candle. Doji and spinning tops are indecision, so they are shown and not scored.")
        c = st.columns([2.2, 1.2, 1.1], vertical_alignment="bottom")
        source = c[0].selectbox("History used", _SOURCES, key="sg_pat_src")
        horizon = c[1].selectbox("Judge by the next", [1, 3, 5], index=1, format_func=lambda n: f"{n} candle{'s' if n > 1 else ''}", key="sg_pat_h")
        run = c[2].button("Run study", type="primary", key="sg_pat_run", width="stretch")
        key = (cfg.data.market, cfg.data.yahoo_symbol, source, interval if source == _SOURCES[1] else "1d", horizon)

        if run:
            try:
                with st.spinner("Measuring every pattern on history…"):
                    if source == _SOURCES[0]:
                        d, intraday = compute_indicators(_daily(cfg.data.yahoo_symbol), cfg.indicators), False
                    else:
                        today = now_local(cfg.data)
                        md_ = cached_history(pref, client_token(client), interval, (today - timedelta(days=58)).date(), today.date(), 50, cfg.data, _client=client)
                        d = compute_indicators(completed_only(md_.df, INTERVAL_MINUTES[interval], today), cfg.indicators)
                        intraday = INTERVAL_MINUTES[interval] < 1440
                    st.session_state["sg_pat_result"] = {"key": key, "study": run_study(d, cfg.patterns, horizon, intraday=intraday)}
            except DataUnavailable as exc:
                st.error(str(exc))
                return
            except Exception as exc:
                st.error(f"Pattern study failed: {exc}")
                return

        res = st.session_state.get("sg_pat_result")
        used = set(active_patterns(cfg.patterns))
        if not res or res["key"] != key:
            st.info("Pick the history and click **Run study**. Daily candles cover 10 years; recent candles give many more examples of each pattern.")
            if cfg.patterns.extra:
                st.caption("Enabled for signals now: " + ", ".join(cfg.patterns.extra))
            return
        s = res["study"]
        t = s.table
        tested = int((~t["Verdict"].isin(["Too few examples", "No trade"])).sum())
        render_metric_row([("Patterns checked", f"{len(t)}", f"{tested} with enough examples", ""),
                           ("Validated", f"{len(s.validated)}", "edge in both train and unseen test periods", "up" if s.validated else "flat"),
                           ("Expected by luck alone", f"≈ {s.expected_false_positives}", "patterns that pass by chance", "flat"),
                           ("Test period starts", f"{s.split:%d %b %Y}", f"{s.n_bars:,} candles judged", "")])
        if s.validated:
            md('<div class="callout c-acc"><b>Validated:</b> ' + ", ".join(f"<b>{n}</b>" for n in s.validated) +
               f'. With {tested} patterns examined, about {s.expected_false_positives} would pass by pure luck, so treat this as a hint, '
               'not proof, and re-run on another instrument or candle size before trusting it.</div>')
        else:
            md('<div class="callout c-flat"><b>No pattern showed a reliable edge on unseen data.</b> This is the usual finding: candle shapes on their '
               'own rarely predict direction. That is why the app only ever counts a pattern as one vote among several signs, never as a signal by itself.</div>')

        show_few = st.checkbox("Also show patterns with too few examples to judge", False, key="sg_pat_few")
        st.dataframe(_style(t if show_few else t[t["Verdict"] != "Too few examples"], used), hide_index=True, width="stretch",
                     height=min(40 + 35 * (len(t) if show_few else max(tested, 1)), 520))
        st.caption("Hit % = how often price moved the way the pattern claims. Baseline % = how often it did after any candle. Edge = the difference "
                   "(a pattern needs a positive edge in BOTH periods). Train/test split is chronological - the test period is never used to choose.")

        a, b = st.columns(2)
        if s.validated and tuple(s.validated) != tuple(cfg.patterns.extra):
            if a.button("Use validated patterns in signals", key="sg_pat_apply", width="stretch",
                        help="Lets these patterns count as a pattern vote, on every page. The original 10 always count."):
                _set_extra(cfg, tuple(s.validated))
                st.rerun()
        if cfg.patterns.extra:
            md('<div class="callout c-acc">Enabled for signals now: ' + ", ".join(f"<b>{n}</b>" for n in cfg.patterns.extra) + "</div>")
            if b.button("Back to the original 10 patterns", key="sg_pat_reset", width="stretch"):
                _set_extra(cfg, ())
                st.rerun()
        else:
            st.caption("Signals currently use the original 10 patterns: " + ", ".join(CORE_PATTERNS) + ".")
    body()
