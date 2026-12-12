"""Benchmark Call / Put page: your price-action checklist (previous close, gap, previous high/low, VWAP, trend structure, breadth,
20 EMA / 50 SMA / 200 SMA, 52-week range) scored, combined into BUY CE / BUY PE / NO TRADE, and tested on 15 years of history.

The page shows what the history says, including when it says there is no edge. A benchmark is a rule of thumb, not a guarantee.
"""
from dataclasses import replace

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import bm_live
import bm_rules as bm
import bm_train
import mi_backtest as mb
import mi_data as md_
import mi_live as live
from analysis import analyze
from bm_rules import BENCH, TRAINABLE, BMConfig
from data_provider import client_token, market_open
from mi_config import DEFAULT_MI
from mi_view import _ago, _stamp, _when, practice_widget
from ui_components import render_metric_row, signal_card_html
from ui_kit import DOWN, UP, WARN, esc, md, pill, plot
from ui_track import render_track

MODE_LABEL = {"close": "Read at the close, call tomorrow", "open": "Read at the open, trade today"}


# ----------------------------------------------------------------------------- cached heavy work
@st.cache_data(ttl=6 * 3600, show_spinner=False)
def _trained():
    raw = {"Nifty 50": mb._fetch("^NSEI", 15), "Bank Nifty": mb._fetch("^NSEBANK", 15), "Sensex (BSE)": mb._fetch("^BSESN", 15)}
    return bm_train.run_all(raw), raw["Nifty 50"]


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def _backtested(mode: str, app_cfg):
    R, ohlc = _trained()
    return bm_train.backtest(R[mode], ohlc, app_cfg, DEFAULT_MI)


# ----------------------------------------------------------------------------- settings (session state, applied on the same run)
def _config(R: bm_train.TrainResult) -> BMConfig:
    ss = st.session_state
    learned = bool(ss.get("bm_use_learned", False))
    weights = {k: float(ss.get(f"bm_w_{k}", (R.weights_learned[k] if learned and k in R.weights_learned else 1.0))) for k in BENCH}
    c = R.cfg
    return replace(c, weights=weights, min_win_score=float(ss.get("bm_min_win", c.min_win_score)), min_net_score=float(ss.get("bm_min_net", c.min_net_score)),
                   min_agree=int(ss.get("bm_min_agree", c.min_agree)), use_learned=learned)


def _reset() -> None:
    for k in [k for k in st.session_state if k.startswith("bm_")]:
        del st.session_state[k]


# ----------------------------------------------------------------------------- pieces
def _evidence(R: bm_train.TrainResult, res: mb.MIBacktest) -> tuple[str, str]:
    """(short text, honest verdict tone) summarising what the held-out test says for this variant."""
    row = res.direction.iloc[0] if len(res.direction) else None
    if row is None:
        return "no calls were made in the test period", "flat"
    if R.mode == "close":
        right, base = row["Prev close to close: right %"], row["Base rate % "]
        return (f"Held-out test {R.split:%Y}-{R.span[1]:%Y}: called days saw tomorrow's close-to-close move go the called way {right:.0f}% of the time vs {base:.0f}% on any day "
                f"(n={int(row['Days'])}). Buying at the open captured none of it ({row['Open to close: right %']:.0f}% vs {row['Base rate %']:.0f}%)."), ("up" if right - base > 3 else "flat")
    right, base = row["Open to close: right %"], row["Base rate %"]
    return (f"Held-out test {R.split:%Y}-{R.span[1]:%Y}: called days went the called way {right:.0f}% of the time vs {base:.0f}% on any day (n={int(row['Days'])}). "
            "No edge for trading from the open."), ("down" if right - base < -1 else "flat")


def _signal_card(vt: bm.Verdict, va: bm.Verdict, R: bm_train.TrainResult, mode: str, evidence: str, market_is_open: bool) -> None:
    tone = {"CE": "up", "PE": "down"}.get(vt.action, "wait")
    title = {"CE": "BUY CE", "PE": "BUY PE"}.get(vt.action, "NO TRADE")
    lean_word = {"CALL": "a CALL (bullish)", "PUT": "a PUT (bearish)", "MIXED": "neither side"}[va.lean]
    if vt.action in ("CE", "PE"):
        sub = (f"**{vt.agree} of {vt.available}** history-tested benchmarks lean {'bullish' if vt.action == 'CE' else 'bearish'} strongly enough to clear the tested thresholds. "
               f"All {va.available} benchmarks together lean {lean_word}.")
    else:
        sub = (f"The checklist leans toward **{lean_word}** (net {va.net:+.0f}), but not strongly enough for a tested call: " + "; ".join(vt.blockers[:2]) + ".") if vt.blockers else "No clear call."
    win = vt.bullish if vt.net >= 0 else vt.bearish
    grid = [("Tested call", {"CE": "BUY CE", "PE": "BUY PE"}.get(vt.action, "NO TRADE"), f"{vt.available} history-tested benchmarks", {"CE": "up", "PE": "down"}.get(vt.action, "flat")),
            ("Lean (all benchmarks)", va.lean, f"net {va.net:+.0f} points", {"CALL": "up", "PUT": "down"}.get(va.lean, "flat")),
            ("Bullish score", f"{va.bullish:.0f}", "of 100, all benchmarks", "up"), ("Bearish score", f"{va.bearish:.0f}", "of 100, all benchmarks", "down"),
            ("Benchmarks agreeing", f"{va.agree} of {va.available}", "lean the same way", "")]
    chips = (pill("Market open - evaluated live" if market_is_open else "Market closed - read at the close for tomorrow", "up" if market_is_open else "flat")
             + pill(f"Tested as: {MODE_LABEL[mode].lower()}", "acc") + pill("Not a guarantee", "flat") + pill("Paper trading only", "acc"))
    md(signal_card_html(tone, "Benchmark checklist · call / put", title, "tested call" if vt.action in ("CE", "PE") else "", sub, win, "winning-side score",
                        ((R.cfg.min_win_score, "needed"),), grid, chips))


def _checklist(items: list[bm.Benchmark], va: bm.Verdict) -> None:
    rows = ""
    for b in items:
        tone = {"bullish": "up", "bearish": "down", "neutral": "flat", "no data": "flat"}[b.state]
        contrib = va.contributions.get(b.key)
        tested = pill("tested on history", "acc") if b.key in TRAINABLE else pill("live only - no free history", "flat")
        sc_txt = f'<span class="{ {"up": "up", "down": "down"}.get(tone, "flat") }" style="font-weight:700">{b.score:+.2f}</span>' if b.usable else '<span class="muted">n/a</span>'
        rows += (f'<div class="lv" style="display:block"><div style="display:flex;justify-content:space-between;gap:10px;align-items:center">'
                 f'<span class="b">{esc(b.label)}</span><span>{pill(b.state.upper(), tone)} &nbsp; {sc_txt}</span></div>'
                 f'<div style="font-size:.82rem;margin-top:3px">{esc(b.value)}</div>'
                 f'<div class="a" style="font-size:.72rem;margin-top:3px">Rule: {esc(b.rule)}</div>'
                 f'<div class="a" style="font-size:.72rem;margin-top:3px">{tested} &nbsp; weight {b.weight:.2f}'
                 + (f" · contributes {contrib:+.1f} pts" if contrib is not None else "") + (f" · source: {esc(b.source)}" if b.source else "") + "</div></div>")
    md(f'<div class="panel">{rows}</div>')


def _chart(daily: pd.DataFrame, snap: dict, k: int) -> None:
    d = daily.copy()
    d["ema20"], d["sma50"], d["sma200"] = d["Close"].ewm(span=20, adjust=False).mean(), d["Close"].rolling(50).mean(), d["Close"].rolling(200).mean()
    v = d.iloc[-160:]
    fig = go.Figure(go.Candlestick(x=v.index, open=v["Open"], high=v["High"], low=v["Low"], close=v["Close"], name="NIFTY 50", increasing_line_color=UP, decreasing_line_color=DOWN))
    for col, name, colr in (("ema20", "20 EMA", "#f5b942"), ("sma50", "50 SMA", "#38bdf8"), ("sma200", "200 SMA", "#a78bfa")):
        fig.add_trace(go.Scatter(x=v.index, y=v[col], name=name, line=dict(color=colr, width=1.4)))
    sh, sl = bm.swing_points(v["High"], v["Low"], k)
    for pts, name, up, ref in ((sh, "Swing highs", True, "H"), (sl, "Swing lows", False, "L")):
        labels, prev = [], None
        for _, p in pts:
            labels.append("" if prev is None else (("HH" if p > prev else "LH") if up else ("HL" if p > prev else "LL")))
            prev = p
        fig.add_trace(go.Scatter(x=[v.index[i] for i, _ in pts], y=[p for _, p in pts], mode="markers+text", text=labels, textposition="top center" if up else "bottom center",
                                 textfont=dict(size=9, color="#9aa4b6"), marker=dict(symbol="triangle-down" if up else "triangle-up", size=7, color="#9aa4b6"), name=name))
    for y, name, colr, dash in ((snap.get("prev_high"), "Previous high", UP, "dash"), (snap.get("prev_low"), "Previous low", DOWN, "dash"),
                                (snap.get("year_high"), "52-week high", UP, "dot"), (snap.get("year_low"), "52-week low", DOWN, "dot"), (snap.get("ltp"), "LTP", WARN, "solid")):
        if y:
            fig.add_hline(y=y, line_color=colr, line_dash=dash, line_width=1, annotation_text=f"{name} {y:,.0f}", annotation_position="right", annotation_font=dict(size=9, color=colr))
    fig.update_layout(height=560, margin=dict(l=10, r=110, t=10, b=10), xaxis_rangeslider_visible=False, legend=dict(orientation="h", y=1.04, font=dict(size=10)), hovermode="x unified")
    fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])
    plot(fig, key="bm_chart")


def _training_tab(R_all: dict, cfg, live_mode: str) -> None:
    st.markdown("##### How this was trained and tested")
    md('<div class="callout c-acc"><b>The protocol (fixed before any result was seen).</b> '
       'The history (Nifty 50, about 16 years) is split in time: the first 60% trains, the last 40% is the unseen test. '
       'Each benchmark is scored with your rule exactly as written, using only information available at that moment (leak-tested). '
       'Weights are learned only on the training part, with each rule\'s direction fixed - a benchmark that did not work as the rule claims gets weight 0, it is never reversed. '
       'Call thresholds come from the training score distribution (roughly the strongest quarter of days), not from outcomes. Learned weights replace equal weights only if '
       'they beat them out of sample by a margin AND hold on Bank Nifty and BSE Sensex. <b>Two variants were tried</b> (reading the benchmarks at the open, and at the close), so treat the better one with some caution.</div>')
    mode = st.radio("Variant", list(MODE_LABEL), format_func=lambda m: MODE_LABEL[m], index=list(MODE_LABEL).index(live_mode), horizontal=True, key="bm_mode_view")
    R = R_all[mode]
    res = _backtested(mode, cfg)
    ev, tone = _evidence(R, res)
    md(f'<div class="callout {"c-acc" if tone == "up" else "c-flat"}">{esc(ev)}</div>')
    render_metric_row([("Training period", f"{R.span[0]:%Y} - {R.split:%Y}", "first 60% of the history", ""), ("Unseen test", f"{R.split:%b %Y} - {R.span[1]:%b %Y}", "last 40%", ""),
                       ("Days called", f"{int((R.scores['action'] != 'NO TRADE').sum())} of {len(R.scores)}", f"thresholds: win ≥ {R.cfg.min_win_score:.0f}, net ≥ {R.cfg.min_net_score:.0f}", ""),
                       ("Learned weights adopted?", "Yes" if R.adopted else "No", "equal weights are used" if not R.adopted else "validated out of sample", "up" if R.adopted else "flat")])
    st.markdown("**Out-of-sample accuracy by index and weighting** (the sign of the combined score vs the actual move; base = share of days the market went up)")
    rows = [{"Index": m, "Weights": model, "AUC": v["oc"]["auc"], "Right %": v["oc"]["acc"], "Up-day base %": v["oc"]["base"], "Edge (pts)": v["oc"]["acc"] - v["oc"]["base"], "Days": v["oc"]["n"]}
            for (m, model), v in R.metrics.items()]
    st.dataframe(pd.DataFrame(rows).style.format({"AUC": "{:.3f}", "Right %": "{:.1f}", "Up-day base %": "{:.1f}", "Edge (pts)": "{:+.1f}"}), hide_index=True, width="stretch")
    st.caption("AUC 0.50 = a coin flip; 0.55 is a modest real signal for daily data. " + R.reason)
    st.markdown("**Each benchmark on its own, on the unseen test period**")
    st.dataframe(R.per_benchmark.style.format({"Learned weight": "{:.2f}", "Out-of-sample AUC": "{:.3f}", "Right % (sign of the rule)": "{:.1f}"}), hide_index=True, width="stretch")
    if R.dropped:
        st.caption("Weight 0 means the benchmark did not predict in the direction its rule claims on the training period; it is left at zero rather than reversed. "
                   "Benchmarks needing live data (change vs LTP, VWAP, intraday trend, breadth) cannot be tested on free history.")
    st.markdown("**Trading the calls on the unseen test period**")
    d = res.direction
    st.dataframe(d.style.format({c: "{:.1f}" for c in d.columns if c.startswith(("Open", "Base", "Edge", "Prev"))} | {"Avg move % (called direction)": "{:+.3f}"}), hide_index=True, width="stretch")
    if mode == "close":
        st.caption("'Prev close to close' is tomorrow's whole move including the opening gap (unknown when the call is made, so it is a fair test). An entry at the open "
                   "misses the gap, which is where the information is absorbed.")
    render_track(res.trades, cfg, f"bm_{mode}", f"Benchmark checklist ({MODE_LABEL[mode].lower()})", res.baseline)
    with st.expander("Net P&L after brokerage, slippage and charges (1 lot, option-premium approximation)"):
        st.dataframe(pd.DataFrame([res.stats]).T.rename(columns={0: "Value"}), width="stretch")


def _settings_tab(R: bm_train.TrainResult, snap: dict, extras: dict, parts: dict) -> None:
    st.markdown("##### Weights and thresholds")
    st.caption("Equal weights are the default (that is what was tested). Everything is editable; changes apply immediately.")
    st.button("Reset to defaults", on_click=_reset, key="bm_reset")
    st.checkbox("Use the learned weights instead of equal weights", False, key="bm_use_learned",
                help="Learned weights did not pass the out-of-sample adoption test, so this is off by default." if not R.adopted else "They passed the out-of-sample adoption test.")
    cols = st.columns(4)
    for i, k in enumerate(BENCH):
        cols[i % 4].number_input(bm.LABEL[k], 0.0, 5.0, 1.0, 0.25, key=f"bm_w_{k}")
    c = st.columns(3)
    c[0].number_input("Winning-side score ≥", 0.0, 100.0, R.cfg.min_win_score, 1.0, key="bm_min_win")
    c[1].number_input("Bullish-bearish gap ≥", 0.0, 100.0, R.cfg.min_net_score, 1.0, key="bm_min_net")
    c[2].number_input("Benchmarks agreeing ≥", 1, 11, R.cfg.min_agree, 1, key="bm_min_agree")
    st.markdown("##### Data used right now")
    india, daily = parts["india"], parts["daily"]
    rows = [{"Data": "Live index data, 52-week range, breadth", "Source": india.source, "Data as of": _when(india.asof), "Age": _ago(india.asof), "Status": india.status(96)},
            {"Data": "Daily candles (trend, averages, previous day)", "Source": daily.source, "Data as of": _when(daily.asof), "Age": _ago(daily.asof), "Status": daily.status(96)}]
    if parts.get("sensex"):
        q = parts["sensex"]
        rows.append({"Data": "BSE Sensex (confirmation only)", "Source": q.source, "Data as of": _when(q.asof), "Age": _ago(q.asof), "Status": "ok" if q.ok else "missing"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption(f"Breadth uses {extras.get('breadth_scope', 'NSE stocks')}. NSE and BSE data come from their public feeds and Yahoo Finance; when you are logged in to Groww, the Live Signal page "
               "uses Groww's own quotes. TradingView and Fidelity are the methodology references for the trend-structure and moving-average rules; no data is taken from them.")


# ----------------------------------------------------------------------------- page
def render(cfg, pref: str, interval: str, store) -> None:
    md('<div class="callout c-flat"><b>Educational use only.</b> These are rule-of-thumb benchmarks, not predictions. The page reports honestly what 15 years of history say about them, '
       'including where they show no edge. Paper trading is the default; no real order is ever placed.</div>')
    refresh = st.button("Refresh data", key="bm_refresh")
    with st.spinner("Loading NSE data, daily candles and 15 years of history…"):
        india, daily = live.get("india", refresh), live.get("nifty_daily", refresh)
        sensex = md_.yahoo_quote("^BSESN", "BSE Sensex")
        R_all, _ohlc = _trained()
    if not (india.ok and daily.ok):
        st.error("Live data unavailable: " + "; ".join(x for x in (india.error, daily.error) if x))
        return
    is_open = market_open(cfg.data)
    mode = "open" if is_open else "close"
    R = R_all[mode]
    client = st.session_state.get("groww") if cfg.data.groww_enabled else None
    try:
        a = analyze(pref, client_token(client), interval, cfg, _client=client)
    except Exception:
        a = None
    snap, extras = bm_live.build_snapshot(india, daily, a, is_open)
    bcfg = _config(R)
    items = bm.evaluate(snap, bcfg)
    vt = bm.decide([b for b in items if b.key in TRAINABLE], bcfg)       # exactly the benchmarks and thresholds that were tested
    va = bm.decide(items, bcfg)                                           # all benchmarks, for the lean and the scores
    res = _backtested(mode, cfg)
    evidence, _tone = _evidence(R, res)

    _signal_card(vt, va, R, mode, evidence, is_open)
    md(f'<div class="callout c-flat"><b>What the history says:</b> {esc(evidence)} {esc(R.reason)}</div>')
    _stamp(india, 96)
    if sensex.ok:
        agrees = (sensex.change_pct or 0) * (india.data.nifty.change_pct or 0) > 0
        md(f'<div class="muted" style="font-size:.78rem">BSE Sensex {sensex.change_pct:+.2f}% ({_when(sensex.asof)}) - '
           f'{"agrees with" if agrees else "differs from"} NIFTY ({india.data.nifty.change_pct:+.2f}%). Shown as confirmation; it is not scored separately because it moves with NIFTY.</div>')
    if vt.action in ("CE", "PE") and daily.ok:
        practice_widget(vt.action, snap["ltp"], daily.data, cfg, DEFAULT_MI, store, interval, "bm")

    tabs = st.tabs(["Checklist", "Chart & levels", "Training & test results", "Settings & sources"])
    with tabs[0]:
        st.markdown("##### Every benchmark, its rule and what it says now")
        _checklist(items, va)
        if va.blockers and vt.action == "NO TRADE":
            md('<div class="callout c-flat"><b>Why no tested call:</b> ' + esc("; ".join(vt.blockers)) + ".</div>")
    with tabs[1]:
        if snap.get("daily_before") is not None:
            _chart(daily.data, snap, bcfg.swing_window)
            st.caption("Triangles mark confirmed swing highs and lows; HH / LH / HL / LL label each one against the previous swing. Dashed lines are the previous day's high and low, "
                       "dotted lines the 52-week range, and the yellow line is the last traded price.")
    with tabs[2]:
        _training_tab(R_all, cfg, mode)
    with tabs[3]:
        _settings_tab(R, snap, extras, {"india": india, "daily": daily, "sensex": sensex})
