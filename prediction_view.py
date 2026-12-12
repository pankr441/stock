"""Prediction tab: next-day direction with cross-market cues, walk-forward evaluation and a 'no call' guard."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import ml_predictor as ml
from charts import backtest_chart, price_chart, volume_rsi_chart
from data import PRESET_TICKERS_BY_MARKET, TIMEFRAMES, fetch_cues, fetch_history, normalize_ticker
from features import build_dataset
from markets import MARKETS
from model import backtest_summary
from outlook import build_outlook
from track_record import wilson
from ui_components import bold, render_metric_row, signal_card_html
from ui_kit import esc, md, pill, plot

CUE_NAMES = {"IN": "S&P 500, Dow, Nasdaq, FTSE, DAX, US and India VIX, USD/INR, dollar index, US 10-year yield, gold, crude (WTI and Brent), Nifty and Bank Nifty",
             "US": "VIX and 3-month VIX, 10-year yield, dollar, gold, crude, high-yield and Treasury bond funds, Russell 2000, S&P 500, "
                   "and the overnight Nikkei, Hang Seng, Kospi and ASX 200"}
TIMING = {"IN": "Most accurate **after the US market closes and before India opens** (the US close is one of its strongest clues).",
          "US": "Most accurate **before the US market opens**, once the Asian markets have closed (their moves are among its strongest clues)."}


@st.cache_data(ttl=900, show_spinner=False)
def _load(ticker: str, period: str) -> pd.DataFrame:
    return fetch_history(ticker, period)


@st.cache_data(ttl=900, show_spinner=False)
def _load_cues(market: str, extra: bool) -> pd.DataFrame:
    return fetch_cues(ml.cue_symbols(market, extra))


def _train(ticker: str, period: str, market: str, test_days: int, cost_bps: float, force: bool, opts: "ml.MLOptions" = ml.DEPLOY_OPTS):
    """Download -> (re)train or load the saved model. Shows live progress. A saved model is reused until a new trading day arrives."""
    spec = MARKETS[market]
    with st.status("Preparing the model…", expanded=True) as status:
        status.write("Downloading price history and the other markets' data…")
        raw = _load(ticker, period)
        cues = _load_cues(market, opts.extra)
        raw, cues = ml.drop_partial_today(raw, cues, market, spec.tz, spec.close)
        path = ml.model_path(market, ticker, period, f"{test_days}_{int(cost_bps)}", ml.data_signature(raw, cues, opts))
        if path.exists() and not force:
            res = ml.load_result(path)
            status.write(f"Loaded the saved model (trained {res.trained_at}). No new trading day since, so no retraining was needed.")
        else:
            status.write("Training and testing the model, one quarter at a time…")
            bar = st.progress(0.0, text="Starting…")
            res = ml.run_walk_forward(raw, cues, market, test_days=test_days, cost_bps=cost_bps, opts=opts,
                                      progress=lambda n, tot, msg: bar.progress(min(n / tot, 1.0), text=f"{n}/{tot} · {msg}"))
            bar.empty()
            ml.save_result(res, path)
            status.write(f"✅ Trained {res.n_refits} model sets in {res.train_seconds:.0f}s and saved it for next time.")
        status.update(label=f"Model ready · trained {res.trained_at}", state="complete", expanded=False)
    return raw, build_dataset(raw), res


def _model_card(res, market: str) -> None:
    o = res.options
    with st.expander("Model card - what was trained"):
        c = st.columns(4)
        c[0].metric("Trained", res.trained_at)
        c[1].metric("History used", f"{res.n_train + res.n_test:,} days", help=f"{res.data_range[0]:%b %Y} → {res.data_range[1]:%b %Y}")
        c[2].metric("Inputs", f"{res.n_features}", help=f"{res.n_features - res.cue_count} price/volume/indicator + {res.cue_count} cross-market")
        c[3].metric("Training time", f"{res.train_seconds:.0f} s", help=f"{res.n_refits} model refits")
        if o is not None:
            st.caption(f"Models: {', '.join(o.models)} ({'weights learned on a held-back slice' if o.blend else 'averaged'}) · "
                       f"retrained every {o.retrain_every} trading days · "
                       f"{'rolling ' + str(o.window) + '-day' if o.window else 'all earlier'} training window · "
                       f"{'extended cross-market inputs' if o.extra else 'core cross-market inputs'}"
                       f"{' · quiet days down-weighted in training' if o.deadzone else ''}"
                       f"{f' · recent days weighted more (half-life {o.recency} days)' if o.recency else ''}.")
        st.button("Retrain from scratch", key="pr_retrain_btn", on_click=lambda: st.session_state.__setitem__("pr_retrain", True),
                  help="Normally unnecessary: the model retrains by itself when a new trading day's data arrives.")


def _controls(market: str):
    presets = PRESET_TICKERS_BY_MARKET[market]
    with st.container(border=True):
        a, b = st.columns([3, 1], vertical_alignment="bottom")
        choice = a.selectbox("What do you want a prediction for?", list(presets), key="pr_choice")
        if presets[choice] is None:
            custom = a.text_input("Symbol", MARKETS[market].default_custom, key="pr_custom",
                                  help="e.g. SBIN, ITC ('.NS' is added)" if market == "IN" else "e.g. AMD, NFLX, COST")
            ticker = normalize_ticker(custom, market)
        else:
            ticker = presets[choice]
        run = b.button("Run prediction", type="primary", key="pr_run", width="stretch")
        with st.expander("Advanced settings"):
            c, d, e, f = st.columns(4)
            timeframe = c.selectbox("History used", list(TIMEFRAMES), index=1, key="pr_range",
                                    help="More history = better training. Needs at least ~4 years.")
            test_days = d.slider("Days to test on", 250, 1500, 1000, step=125, key="pr_test_days",
                                 help="Each of these days is predicted by a model trained only on earlier days.")
            threshold = e.slider("Only call when confidence ≥ (%)", 50, 65, 57, key="pr_thresh",
                                 help="Below this the app says NO CALL. Higher = fewer calls, but they are right more often.")
            cost_bps = f.number_input("Cost / trade (bps)", 0.0, 50.0, 10.0, step=1.0, key="pr_cost")
            algo = st.selectbox("Algorithm", list(ml.ALGORITHMS), key="pr_algo",
                                help="Compare prediction engines. The default is the one that passed the pre-set holdout test.")
            st.caption(ml.ALGORITHMS[algo][1] + " Gains between these are small and within normal noise; compare the Prediction history, not one day's call.")
        st.caption(f"Symbol: `{ticker}` · takes ~30 s the first time (it trains and tests a model on years of history)")
    return ticker, TIMEFRAMES[timeframe], test_days, threshold / 100, cost_bps, run, ml.ALGORITHMS[algo][0]


def _prediction_history(res, threshold: float) -> None:
    """Every out-of-sample call the model made, next to what actually happened."""
    tf = res.test_frame
    pred_up = tf["Pred"] == 1
    actual_up = tf["Target"] == 1
    right = pred_up == actual_up
    conf = np.maximum(tf["Proba_Up"], 1 - tf["Proba_Up"])
    called = conf >= threshold
    n, k = len(tf), int(right.sum())
    lo, hi = wilson(k, n)
    nc, kc = int(called.sum()), int((right & called).sum())
    loc, hic = wilson(kc, nc)

    st.markdown("##### Prediction history - how often was it right?")
    c = st.columns(4)
    c[0].metric("All days", f"{k} of {n}", delta=f"{k / n * 100:.1f}% · 95% range {lo * 100:.0f}-{hi * 100:.0f}%", delta_color="off",
                help="Every out-of-sample day, including low-confidence ones.")
    c[1].metric(f"Confident calls (≥{threshold * 100:.0f}%)", f"{kc} of {nc}",
                delta=f"{kc / nc * 100:.1f}% · 95% range {loc * 100:.0f}-{hic * 100:.0f}%" if nc else "none", delta_color="off",
                help="Days where the model was confident enough to make a call.")
    c[2].metric("UP calls right", f"{int((right & pred_up).sum())} of {int(pred_up.sum())}")
    c[3].metric("DOWN calls right", f"{int((right & ~pred_up).sum())} of {int((~pred_up).sum())}")
    base = max(actual_up.mean(), 1 - actual_up.mean())
    st.caption(f"Blindly guessing the more common direction is right {base * 100:.1f}% of the time. "
               f"The model makes a call on {nc / n * 100:.0f}% of days at your confidence setting; on the other days it says NO CALL.")

    roll = right.astype(float).rolling(40).mean() * 100
    fig = go.Figure(go.Scatter(x=tf.index, y=roll, mode="lines", line=dict(color="#42a5f5", width=2), name="40-day accuracy"))
    fig.add_hline(y=50, line_dash="dot", line_color="gray", annotation_text="coin flip")
    fig.update_layout(height=260, margin=dict(l=10, r=10, t=30, b=10), yaxis_title="% correct (rolling 40 days)", yaxis_range=[30, 80],
                      title="Accuracy over time (all days)")
    plot(fig)

    hist = pd.DataFrame({
        "Date": tf.index.strftime("%Y-%m-%d"),
        "Predicted": np.where(pred_up, "UP", "DOWN"),
        "Confidence %": (conf * 100).round(1),
        "Call made?": np.where(called, "Yes", "No call"),
        "Actual next day": np.where(actual_up, "UP", "DOWN"),
        "Result": np.where(right, "✅ Correct", "❌ Wrong"),
        "Next-day move %": (tf["Next_Return"] * 100).round(2),
    }).iloc[::-1]
    st.dataframe(hist, hide_index=True, width="stretch")
    st.download_button("Download prediction history (CSV)", hist.to_csv(index=False).encode(), "prediction_history.csv", "text/csv")


def _lv_rows(rows: list[tuple[str, str, str]]) -> str:
    return "".join(f'<div class="lv"><span class="a">{esc(a)}</span><span class="b">{esc(b)} <span class="muted" style="font-weight:500">{esc(c)}</span></span></div>'
                   for a, b, c in rows) or '<div class="lv"><span class="a">none nearby</span></div>'


def _outlook_tab(data: pd.DataFrame, res, conf: float, lean_up: bool, called: bool, verdict: str, cur: str) -> None:
    """Expected bias, scenarios, levels, breakout zones, indicators and a recap of the last session."""
    ol = build_outlook(data, lean_up, conf, called, verdict != "none", cur)
    chips = pill(f"Trend indicators: {ol.trend_votes:+d} / 4", "up" if ol.trend_votes > 0 else "down" if ol.trend_votes < 0 else "flat")
    chips += pill(f"Model: {'UP' if lean_up else 'DOWN'} {conf * 100:.0f}%", "up" if lean_up else "down") if verdict != "none" else pill("Model: no skill shown", "flat")
    md(signal_card_html(ol.tone, "Expected market bias · next session", ol.bias.upper(), "", " ".join(ol.summary), chips=chips))
    md(f'<div class="callout c-flat"><b>Read this as odds, not a forecast.</b> Over {res.n_test} past days the model was right '
       f'<b>{res.accuracy * 100:.0f}%</b> of the time (a coin flip is 50%). The levels and scenarios below describe what the numbers imply; '
       'any of them can fail, and news can push the market through every level. Nothing here is guaranteed.</div>')

    b, s = st.columns(2, gap="medium")
    b.markdown(_scenario("bu", "Bullish scenario", "up", ol.bull), unsafe_allow_html=True)
    s.markdown(_scenario("be", "Bearish scenario", "down", ol.bear), unsafe_allow_html=True)

    st.markdown("##### Key levels")
    c1, c2, c3 = st.columns(3, gap="medium")
    c1.markdown('<div class="panel"><div class="ph2"><span>Support levels</span><span class="up">below price</span></div>'
                + _lv_rows([(x.label, f"{cur}{x.price:,.2f}", f"{x.dist_pct:+.1f}%") for x in ol.supports[:4]]) + "</div>", unsafe_allow_html=True)
    c2.markdown('<div class="panel"><div class="ph2"><span>Resistance levels</span><span class="down">above price</span></div>'
                + _lv_rows([(x.label, f"{cur}{x.price:,.2f}", f"{x.dist_pct:+.1f}%") for x in ol.resistances[:4]]) + "</div>", unsafe_allow_html=True)
    zones = "".join(f'<div class="lv" style="display:block"><div style="display:flex;justify-content:space-between"><span class="b {t}">{esc(title)}</span>'
                    f'<span class="b">{(cur + format(p, ",.2f")) if p else ""}</span></div><div class="a" style="font-size:.78rem;margin-top:2px">{esc(text)}</div></div>'
                    for title, p, text, t in ol.breakouts)
    c3.markdown(f'<div class="panel"><div class="ph2"><span>Possible breakout zones</span></div>{zones}</div>', unsafe_allow_html=True)

    st.markdown("##### Important indicators")
    rows = "".join(f'<div class="lv"><span class="a" style="flex:1.1">{esc(n)}</span><span class="b {t}" style="flex:.8;text-align:right">{esc(v)}</span>'
                   f'<span class="a" style="flex:2.2;text-align:right">{esc(r)}</span></div>' for n, v, r, t in ol.indicators)
    md(f'<div class="panel">{rows}</div>')

    sd = ol.session
    st.markdown(f"##### Previous session · {sd['date']:%A, %d %b %Y}")
    render_metric_row([("Open", f"{cur}{sd['open']:,.2f}", f"gap {sd['gap_pct']:+.2f}%", ""), ("High", f"{cur}{sd['high']:,.2f}", "", ""),
                       ("Low", f"{cur}{sd['low']:,.2f}", "", ""), ("Close", f"{cur}{sd['close']:,.2f}", "", ""),
                       ("Change", f"{sd['change_pct']:+.2f}%", "vs previous close", "up" if sd["change_pct"] >= 0 else "down")])
    items = "".join(f"<li>{esc(x)}</li>" for x in ol.session_lines)
    md(f'<div class="panel"><ul style="margin:0;padding-left:1.1rem;font-size:.86rem;line-height:1.6;color:var(--txt2)">{items}</ul></div>')


def _scenario(cls: str, title: str, tone: str, bullets: list[str]) -> str:
    items = "".join(f"<li>{esc(x)}</li>" for x in bullets)
    return f'<div class="scn {cls}"><div class="h {tone}">{esc(title)}</div><ul>{items}</ul></div>'


def render(market: str = "IN") -> None:
    cur = MARKETS[market].currency
    ticker, period, test_days, threshold, cost_bps, run, opts = _controls(market)

    force = bool(st.session_state.pop("pr_retrain", False))
    if run or force:
        try:
            raw, data, result = _train(ticker, period, market, test_days, cost_bps, force, opts)
            st.session_state["out"] = dict(ticker=ticker, raw=raw, data=data, result=result)
        except Exception as exc:  # network errors, bad ticker, too little data
            st.session_state.pop("out", None)
            st.error(f"Could not complete the run: {exc}")

    out = st.session_state.get("out")
    if out is None:
        st.info("Choose what to predict, then click **Predict**. The first run trains the model (about a minute); later runs reuse it.")
        return

    ticker, data, res = out["ticker"], out["data"], out["result"]
    last, prev = data["Close"].iloc[-1], data["Close"].iloc[-2]
    change = (last / prev - 1) * 100
    verdict, why = ml.skill_verdict(res)
    conf = res.next_confidence
    lean = "UP" if res.next_signal == 1 else "DOWN"
    conf_t = np.maximum(res.test_frame["Proba_Up"], 1 - res.test_frame["Proba_Up"])
    sel = conf_t >= threshold
    right = (res.test_frame["Pred"] == res.test_frame["Target"].astype(int))
    hist_acc = f"{right[sel].mean() * 100:.0f}% ({int(right[sel].sum())} of {int(sel.sum())} past calls)" if sel.any() else "n/a"

    if verdict == "none":
        tone, head, sub = "wait", "NO CALL", f"**{ticker}:** the model has not shown it can predict this symbol, so it will not guess."
    elif conf < threshold:
        tone, head, sub = "wait", "NO CALL", f"Leaning **{lean}**, but only {conf * 100:.0f}% sure - below your {threshold * 100:.0f}% bar."
    elif res.next_signal == 1:
        tone, head, sub = "up", "UP EXPECTED", f"The model is **{conf * 100:.0f}% confident** {ticker} closes higher next trading day."
    else:
        tone, head, sub = "down", "DOWN EXPECTED", f"The model is **{conf * 100:.0f}% confident** {ticker} closes lower next trading day."
    skill = {"good": "real but modest", "weak": "slight", "none": "none shown"}[verdict]
    called = verdict != "none" and conf >= threshold
    grid = [("Price now", f"{cur}{last:,.2f}", f"{change:+.2f}% last day", "up" if change >= 0 else "down"),
            ("Model confidence", f"{conf * 100:.0f}% {lean}", f"your bar: {threshold * 100:.0f}%", ""),
            ("Past calls at this level", hist_acc.split(" (")[0], hist_acc.split(" (")[1].rstrip(")") if " (" in hist_acc else "", ""),
            ("Latest completed day", f"{data.index[-1]:%d %b %Y}", "model uses data up to here", "")]
    chips = pill(f"Overall skill: {skill}", {"good": "up", "weak": "warn", "none": "flat"}[verdict]) + pill(f"{res.n_test} days tested", "flat")
    md(signal_card_html(tone, f"Next-day model · {ticker}", head, "", sub, conf * 100, "confidence", ((threshold * 100, "bar"),), grid, chips))
    md(f'<div class="callout c-flat">{bold(TIMING[market])}</div>')
    for n in res.notes:
        st.warning(n)

    t_out, t_acc, t_hist, t_chart, t_why = st.tabs(["Outlook", "How accurate is it?", "History", "Charts", "What drives it"])

    with t_out:
        _outlook_tab(data, res, conf, res.next_signal == 1, called, verdict, cur)

    with t_acc:
        {"good": st.success, "weak": st.warning, "none": st.error}[verdict](
            f"**{ {'good': 'Real, modest skill', 'weak': 'Slight edge only', 'none': 'No reliable skill'}[verdict] }.** {why} "
            f"Tested on {res.n_test} days ({res.test_frame.index[0]:%d %b %Y} → {res.test_frame.index[-1]:%d %b %Y}) the model had never seen: "
            "each day was predicted by a model trained only on earlier days.")
        m = st.columns(5)
        m[0].metric("Accuracy (all days)", f"{res.accuracy * 100:.1f}%", delta=f"{(res.accuracy - res.baseline_accuracy) * 100:+.1f} pts vs blind guess")
        m[1].metric(f"Accuracy on calls (≥{threshold * 100:.0f}%)", f"{right[sel].mean() * 100:.1f}%" if sel.any() else "n/a",
                    delta=f"{sel.mean() * 100:.0f}% of days", delta_color="off")
        m[2].metric("AUC", f"{res.auc:.3f}", help="0.500 = pure chance. 0.55+ is a real edge in markets; 0.60 is very good for daily data.")
        m[3].metric("Brier score", f"{res.brier:.4f}", delta=f"{res.brier - res.brier_base:+.4f} vs no-information", delta_color="inverse",
                    help="Lower is better. Negative delta = better calibrated than a model with no information.")
        bt = backtest_summary(res.test_frame)
        m[4].metric("Strategy vs Buy & Hold", f"{bt['strategy_return'] * 100:.0f}% vs {bt['buyhold_return'] * 100:.0f}%",
                    help="Long when UP, cash when DOWN, after costs. Past results do not predict future ones.")
        l, r = st.columns(2, gap="large")
        with l:
            st.markdown("**Each model on its own**")
            st.dataframe(res.per_model, hide_index=True, width="stretch")
        with r:
            st.markdown("**The more confident, the more right?**")
            st.dataframe(res.thresholds, hide_index=True, width="stretch")
        st.caption(f"Inputs: {len(res.features_used) - res.cue_count} price/volume/indicator features + {res.cue_count} cross-market cues "
                   f"({CUE_NAMES[market]}). Several models are averaged and retrained every quarter.")
        _model_card(res, market)

    with t_hist:
        _prediction_history(res, threshold)

    with t_chart:
        plot(price_chart(data, ticker, cur))
        plot(volume_rsi_chart(data))
        plot(backtest_chart(res.test_frame))

    with t_why:
        st.markdown("The longer the bar, the more the model relied on that input.")
        st.bar_chart(res.feature_importance.tail(15))
        st.markdown("##### Last 10 trading days")
        _last_days(data, res, cur)
        st.caption(
            "Method: walk-forward evaluation - the model that predicts each day was trained only on earlier days (1-day gap, no shuffling, "
            "no look-ahead; cross-market data is used only once it has been published). Daily market direction is inherently hard to "
            "predict: a modest, measured edge is realistic; anything claiming 90% is not. Educational only - not investment advice.")


def _last_days(data: pd.DataFrame, res, cur: str) -> None:
    tail = data.iloc[-10:]
    table = pd.DataFrame(index=tail.index)
    table[f"Close ({cur})"] = tail["Close"].round(2)
    table["Return %"] = (tail["Return"] * 100).round(2)
    table["Vol Chg %"] = (tail["Volume_Change"] * 100).round(1)
    table["SMA 20"] = tail["SMA_20"].round(2)
    table["SMA 50"] = tail["SMA_50"].round(2)
    table["RSI"] = tail["RSI"].round(1)
    table["MACD"] = tail["MACD"].round(2)
    table["BB Upper"] = tail["BB_Upper"].round(2)
    table["BB Lower"] = tail["BB_Lower"].round(2)

    # Each row's signal is a call about the NEXT day's close.
    pred = res.test_frame["Pred"].reindex(tail.index)
    pred.iloc[-1] = res.next_signal   # newest row: live signal
    label = {1: "UP", 0: "DOWN"}
    table["Predicted (next day)"] = pred.map(label).fillna("n/a (train set)")
    table["Actual (next day)"] = tail["Target"].map(label).fillna("Pending")
    table["Correct?"] = np.where(
        tail["Target"].isna() | pred.isna(), "—",
        np.where(tail["Target"] == pred, "✅", "❌"),
    )
    table.index = table.index.strftime("%Y-%m-%d")
    st.dataframe(table.iloc[::-1], width="stretch")
