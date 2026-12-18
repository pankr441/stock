"""Options Signal Analyzer UI for the selected market (paper trading only; no orders are ever placed)."""
import html
import re
import time
from contextlib import nullcontext
from dataclasses import dataclass, replace
from datetime import date, timedelta

import pandas as pd
import streamlit as st

import options_chain as oc
from analysis import Analysis, analyze
from backtesting import backtest_frame, new_paper_trade, resample_ohlc, split_report, trade_stats, update_paper_trades
from candlestick_patterns import PATTERNS, active_patterns, pattern_events
from config import (INTERVAL_MINUTES, AppConfig, CostConfig, IndicatorConfig, OptionsConfig,
                    PatternConfig, SignalConfig, SRConfig)
from data_provider import (DataUnavailable, cached_history, cached_recent, client_token, completed_only, fetch_history, market_open,
                           now_local)
from live_stream import feed_status, get_hub, tick_candles, to_local
from mi_check import compare as compare_overview
from mi_check import get_overview
from mi_view import _cfg_from_state as _mi_settings
from risk_management import daily_limit_check, estimate_premium, position_size
from signal_charts import equity_chart, live_chart, oi_chart, signal_chart
from tv_chart import chart_show, render_tv_chart, tv_payload
from signal_engine import FACTOR_LABEL, FACTORS, generate_signals, prepare, strategy_signals
from signal_explainer import GLOSSARY, explain
from technical_indicators import indicator_summary
from track_record import baseline_random, evaluate_records, evaluate_signals
from ui_components import (pcr_tone, render_confirmations, render_market_status, render_metric_row, render_missing,
                           render_options_chain, render_signal_card)
from ui_kit import kpi as _kpi, md as _html, plot, steps_html
from ui_patterns import render_pattern_study
from ui_track import render_track


# ----------------------------------------------------------------------------- helpers
def _money(x: float, cfg: AppConfig) -> str:
    cur = cfg.data.currency
    return f"{cur}{x:,.0f}" if abs(x) >= 1000 else f"{cur}{x:,.2f}"


def _num(col, label, key, default, lo, hi, step, help=None, fmt=None):
    return col.number_input(label, lo, hi, default, step, key=f"sg_{key}", help=help, format=fmt)


# ----------------------------------------------------------------------------- settings
def _settings(base: AppConfig, as_page: bool = False) -> AppConfig:
    cur, word = base.data.currency, base.data.lot_word
    bi, bs, br = base.indicators, base.signal, base.risk
    with (nullcontext() if as_page else st.expander("Settings - indicators, signal rules, risk, costs")):
        t_ind, t_sig, t_risk, t_cost, t_opt = st.tabs(["Indicators & patterns", "Signal rules", "Risk", "Costs", "Options & data"])
        with t_ind:
            c = st.columns(4)
            e1 = _num(c[0], "EMA fast", "e1", bi.ema_periods[0], 2, 50, 1)
            e2 = _num(c[1], "EMA mid", "e2", bi.ema_periods[1], 3, 100, 1)
            e3 = _num(c[2], "EMA slow", "e3", bi.ema_periods[2], 5, 300, 1)
            rsi_p = _num(c[3], "RSI period", "rsi", bi.rsi_period, 2, 50, 1)
            c = st.columns(5)
            mf = _num(c[0], "MACD fast", "mf", bi.macd_fast, 2, 50, 1)
            ms = _num(c[1], "MACD slow", "ms", bi.macd_slow, 3, 100, 1)
            msg = _num(c[2], "MACD signal", "msg", bi.macd_signal, 2, 50, 1)
            bbp = _num(c[3], "BB period", "bbp", bi.bb_period, 5, 100, 1)
            bbs = _num(c[4], "BB std-dev", "bbs", bi.bb_std, 0.5, 4.0, 0.1)
            c = st.columns(4)
            atrp = _num(c[0], "ATR period", "atrp", bi.atr_period, 2, 50, 1)
            vmp = _num(c[1], "Volume MA", "vmp", bi.volume_ma_period, 5, 100, 1)
            pw = _num(c[2], "S/R pivot window", "pw", base.sr.pivot_window, 2, 15, 1, "Bars each side of a swing point")
            tol = _num(c[3], "S/R merge tolerance %", "tol", base.sr.cluster_tol_pct * 100, 0.02, 1.0, 0.01)
            c = st.columns(4)
            touches = _num(c[0], "Min touches", "touch", base.sr.min_touches, 1, 6, 1)
            bbuf = _num(c[1], "Breakout buffer (ATR)", "bbuf", base.sr.breakout_buffer_atr, 0.0, 1.0, 0.05)
            hold = _num(c[2], "Breakout hold bars", "hold", base.sr.breakout_hold_bars, 1, 8, 1)
            mrange = _num(c[3], "Min pattern size (ATR)", "mrange", base.patterns.min_range_atr, 0.0, 2.0, 0.05)
        with t_sig:
            st.caption("Weights are relative. Scores measure setup strength under these rules, not win probability.")
            c = st.columns(7)
            weights = {f: int(_num(c[i], FACTOR_LABEL[f], f"w_{f}", bs.weights[f], 0, 40, 1)) for i, f in enumerate(FACTORS)}
            c = st.columns(5)
            strong = _num(c[0], "Strong ≥", "strong", bs.strong_threshold, 50.0, 100.0, 1.0)
            moder = _num(c[1], "Moderate ≥ (min to trade)", "moder", bs.moderate_threshold, 30.0, 100.0, 1.0)
            minc = _num(c[2], "Min confirmations", "minc", bs.min_confirmations, 2, 7, 1)
            margin = _num(c[3], "Bull/bear gap", "margin", bs.score_margin, 0.0, 50.0, 1.0)
            cool = _num(c[4], "Cooldown bars", "cool", bs.cooldown_bars, 0, 30, 1)
            c = st.columns(5)
            valid = _num(c[0], "Signal valid bars", "valid", bs.signal_valid_bars, 1, 10, 1)
            vmult = _num(c[1], "Volume multiple", "vmult", bs.volume_mult, 1.0, 4.0, 0.1)
            skip_o = _num(c[2], "Skip first (min)", "skipo", bs.avoid_open_minutes, 0, 60, 5)
            skip_c = _num(c[3], "Skip last (min)", "skipc", bs.avoid_close_minutes, 0, 90, 5)
            trig = c[4].checkbox("Require pattern/breakout trigger", bs.require_trigger, key="sg_trig")
            c = st.columns(3)
            ob = _num(c[0], "RSI overbought", "ob", bs.rsi_overbought, 60.0, 95.0, 1.0)
            os_ = _num(c[1], "RSI oversold", "os", bs.rsi_oversold, 5.0, 40.0, 1.0)
            strat_w = _num(c[2], "Strategy consensus weight", "stratw", bs.strategy_weight, 0.0, 40.0, 1.0,
                           "Weight of the 18-strategy consensus in the score (0 = off). Not tuned per instrument.")
        with t_risk:
            c = st.columns(4)
            cap = _num(c[0], f"Capital ({cur})", "cap", br.capital, 1_000.0, 100_000_000.0, 1_000.0)
            mr = _num(c[1], "Max risk / trade %", "mr", br.max_risk_pct, 0.1, 10.0, 0.1)
            dl = _num(c[2], "Daily loss limit %", "dl", br.daily_loss_limit_pct, 0.5, 20.0, 0.5)
            mt = _num(c[3], "Max trades / day", "mt", br.max_trades_per_day, 1, 20, 1)
            c = st.columns(5)
            slm = _num(c[0], "SL (ATR x)", "slm", br.sl_atr_mult, 0.3, 4.0, 0.1)
            t1r = _num(c[1], "Target 1 (R)", "t1r", br.t1_r, 0.5, 5.0, 0.1)
            t2r = _num(c[2], "Target 2 (R)", "t2r", br.t2_r, 1.0, 8.0, 0.1)
            lot = _num(c[3], f"Units per {word}", "lot", br.lot_size, 1, 1000, 1,
                       "Lot sizes are revised by the exchange - verify the current value" if base.data.market == "IN" else "US equity options: 100 shares per contract")
            dlt = _num(c[4], "Option delta (est.)", "dlt", br.delta_assumption, 0.1, 1.0, 0.05)
            c = st.columns(3)
            prem = _num(c[0], "ATM premium % (backtest)", "prem", br.atm_premium_pct, 0.1, 3.0, 0.05)
            theta = _num(c[1], "Theta % / hour (backtest)", "theta", br.theta_decay_pct_per_hour, 0.0, 10.0, 0.5)
            room = _num(c[2], "Min room to S/R (R)", "room", br.min_room_r, 0.0, 3.0, 0.1)
        with t_cost:
            st.caption("Indicative charges - verify against your broker contract note.")
            bc = base.costs
            c = st.columns(7)
            brk = _num(c[0], f"Brokerage / order {cur}", "brk", bc.brokerage_per_order, 0.0, 100.0, 1.0, fmt="%g")
            stt = _num(c[1], "STT sell %", "stt", bc.stt_sell_pct, 0.0, 1.0, 0.005, fmt="%g")
            exch = _num(c[2], "Exchange %", "exch", bc.exchange_txn_pct, 0.0, 0.2, 0.0005, fmt="%g")
            stamp = _num(c[3], "Stamp buy %", "stamp", bc.stamp_buy_pct, 0.0, 0.1, 0.001, fmt="%g")
            gst = _num(c[4], "GST %", "gst", bc.gst_pct, 0.0, 30.0, 1.0, fmt="%g")
            slip = _num(c[5], "Slippage (premium pts)", "slip", bc.slippage_points, 0.0, 20.0, 0.01, fmt="%g")
            fee = _num(c[6], f"Fee / unit {cur}", "fee", bc.per_unit_fee, 0.0, 5.0, 0.001, "e.g. US options ≈ $0.65 per contract = $0.0065 per share", fmt="%g")
        with t_opt:
            bo = base.options
            c = st.columns(5)
            tdelta = _num(c[0], "Target delta", "tdelta", bo.target_delta, 0.2, 0.9, 0.05)
            moi = _num(c[1], "Min OI", "moi", bo.min_oi, 0, 5_000_000, 100)
            mvol = _num(c[2], "Min volume", "mvol", bo.min_volume, 0, 5_000_000, 50)
            mprem = _num(c[3], f"Min premium {cur}", "mprem", bo.min_premium, 0.05, 500.0, 0.05, fmt="%g")
            fut = c[4].checkbox("Use index futures volume (Groww)", base.data.use_futures_volume, key="sg_fut",
                                disabled=base.data.market != "IN",
                                help="The index itself has no volume; futures volume powers VWAP weighting and volume confirmation.")

    if not (e1 < e2 < e3):
        st.error("EMA periods must satisfy fast < mid < slow. Using defaults.")
        e1, e2, e3 = bi.ema_periods
    if mf >= ms:
        st.error("MACD fast must be below slow. Using defaults.")
        mf, ms = bi.macd_fast, bi.macd_slow
    return replace(
        base,
        data=replace(base.data, use_futures_volume=fut and base.data.market == "IN"),
        indicators=IndicatorConfig((e1, e2, e3), rsi_p, mf, ms, msg, bbp, float(bbs), atrp, vmp),
        patterns=PatternConfig(base.patterns.trend_lookback, float(mrange), base.patterns.extra),
        sr=SRConfig(pw, tol / 100, touches, base.sr.lookback_bars, float(bbuf), hold, base.sr.use_prev_day_levels),
        signal=SignalConfig(weights=weights, strong_threshold=strong, moderate_threshold=moder, min_confirmations=minc,
                            require_trigger=trig, score_margin=margin, cooldown_bars=cool, signal_valid_bars=valid,
                            rsi_overbought=ob, rsi_oversold=os_, volume_mult=vmult, avoid_open_minutes=skip_o, avoid_close_minutes=skip_c,
                            strategy_weight=float(strat_w)),
        risk=replace(br, capital=cap, max_risk_pct=mr, daily_loss_limit_pct=dl, max_trades_per_day=mt, sl_atr_mult=slm,
                     t1_r=t1r, t2_r=t2r, lot_size=lot, delta_assumption=dlt, atm_premium_pct=prem,
                     theta_decay_pct_per_hour=theta, min_room_r=room),
        costs=CostConfig(brk, stt, exch, base.costs.sebi_pct, stamp, gst, slip, fee),
        options=OptionsConfig(base.options.strikes_each_side, tdelta, int(moi), int(mvol), mprem, base.options.max_spread_pct,
                              base.options.max_chain_age_s, base.options.max_spot_diff_pct),
    )


# ----------------------------------------------------------------------------- cached broker calls
@st.cache_data(ttl=300, show_spinner=False)
def _cached_expiries(token: str, cfg: AppConfig, day: str, _client=None) -> list:
    return oc.list_expiries(_client, cfg, date.fromisoformat(day))


@st.cache_data(ttl=20, show_spinner=False)
def _cached_chain(token: str, expiry: str, cfg: AppConfig, _client=None):
    return oc.fetch_chain(_client, cfg, date.fromisoformat(expiry))


def _chain(cfg: AppConfig, client):
    """(snapshot | None, message). Uses the expiry chosen in the Options tab, else the nearest."""
    if cfg.data.options_source == "none":
        return None, "This instrument has no listed options."
    if cfg.data.options_source == "groww" and client is None:
        return None, "Log in to Groww (left panel) to load the options chain."
    token = client_token(client)
    try:
        exps = _cached_expiries(token, cfg, now_local(cfg.data).date().isoformat(), _client=client)
        if not exps:
            return None, "No upcoming option expiries returned"
        chosen = st.session_state.get("sg_expiry")
        expiry = chosen if chosen in exps else exps[0]
        return _cached_chain(token, expiry.isoformat(), cfg, _client=client), ""
    except Exception as exc:
        return None, f"Options chain unavailable: {exc}"


# ----------------------------------------------------------------------------- paper-trading state
def _refresh_paper(store, a: Analysis, cfg: AppConfig) -> None:
    open_trades = store.trades("OPEN")
    if open_trades:
        for tr in update_paper_trades(a.d, open_trades, cfg, a.interval_min, now_local(cfg.data).date()):
            store.upsert_trade(tr)


def _today_stats(store, cfg: AppConfig) -> tuple[float, int]:
    today = now_local(cfg.data).date().isoformat()
    rows = store.trades()
    pnl = sum(r.get("net_pnl", 0) for r in rows if r.get("status") == "CLOSED" and str(r.get("exit_time", ""))[:10] == today)
    n = sum(1 for r in rows if str(r["created_at"])[:10] == today)
    return float(pnl), n


# ----------------------------------------------------------------------------- dashboard tab
# ----------------------------------------------------------------------------- plain-English signal
@dataclass
class TradeContext:
    rec: object = None
    rec_msg: str = ""
    size: object = None
    snap: object = None


def _trade_context(a: Analysis, cfg: AppConfig, client) -> TradeContext:
    """Option strike recommendation and position size for the active signal (if any)."""
    p = a.decision.plan
    if not p:
        return TradeContext()
    live_like = a.md.status in ("LIVE", "DELAYED")
    snap, chain_msg = _chain(cfg, client) if live_like else (None, "Market closed")
    rec, rec_msg = oc.recommend_strike(snap, p.direction, p, a.price, cfg, a.decision.score) if live_like else (None, "Market closed")
    if live_like and snap is None:
        rec_msg = chain_msg
    premium = rec.ltp if rec else estimate_premium(p.entry, cfg.risk)
    size = position_size(cfg.risk, p.risk_pts, premium, rec.delta if rec else None)
    return TradeContext(rec, rec_msg, size, snap)


def _trade_tiles(a: Analysis, cfg: AppConfig, tctx: TradeContext) -> None:
    """Sizing and instrument details for an active signal (entry, stop and targets are on the signal card)."""
    p = a.decision.plan
    if not p or a.md.status == "HISTORICAL":
        return
    cur, call, put, word = cfg.data.currency, cfg.data.call_label, cfg.data.put_label, cfg.data.lot_word
    c = st.columns(3, gap="small")
    if tctx.size is not None:
        s = tctx.size
        _kpi(c[0], "Position size", f"{s.lots} {word}(s)" if s.lots else f"0 {word}s", f"max loss ≈ {_money(s.est_risk, cfg)} if the stop-loss is hit")
    if tctx.rec is not None:
        r = tctx.rec
        _kpi(c[1], "Option to buy", f"{oc.fmt_strike(r.strike)} {call if r.kind == 'CE' else put}", f"{r.moneyness} · ~{cur}{r.ltp:,.2f} each")
    else:
        _kpi(c[1], "Option to buy", "ATM", (tctx.rec_msg or "exact strike unavailable")[:60], "flat")
    _kpi(c[2], "Signal valid for", f"{cfg.signal.signal_valid_bars} candles", "skip it if price already reached Target 1")


def _signal_details(ex) -> None:
    """Plain-English plan (when buying) or what is still missing (when waiting)."""
    why = [c.removeprefix("Why not yet: ") for c in ex.cautions if c.startswith("Why not yet")]
    if ex.kind == "buy":
        _html(steps_html(ex.steps))
    elif ex.kind == "wait":
        _html(f'<div class="callout c-flat"><b>What to do:</b> {html.escape(re.sub(r"[*]", "", ex.steps[0]))} {html.escape(ex.steps[1])}</div>')
        render_missing(why + [re.sub(r"[*]", "", ex.steps[2])])
    else:
        _html(f'<div class="callout c-flat">{html.escape(" ".join(ex.steps))}</div>')


def _paper_controls(a: Analysis, cfg: AppConfig, tctx: TradeContext, store, interval: str, key: str) -> None:
    """'Practice this trade' button (simulated - never sends an order) plus signal logging."""
    dec, p, md = a.decision, a.decision.plan, a.md
    if not p or md.status == "HISTORICAL":
        return
    pnl_today, n_today = _today_stats(store, cfg)
    allowed, why = daily_limit_check(cfg.risk, pnl_today, n_today)
    override = True
    if md.status == "DELAYED":
        override = st.checkbox("Allow a practice trade on delayed data (learning only)", key=f"sg_allow_delayed_{key}")
    size, rec = tctx.size, tctx.rec
    can = allowed and override and size is not None and size.lots >= 1
    if st.button("Practice this trade (paper - no real order is placed)", disabled=not can, type="primary", key=f"sg_take_{key}"):
        prem = rec.ltp if rec else estimate_premium(p.entry, cfg.risk)
        store.upsert_trade(new_paper_trade(p.direction, p, size.lots, prem, interval, dec.signal_time, now_local(cfg.data)))
        st.success("Practice trade saved. Follow it under **Practice Trading**.")
    if not can:
        st.caption("Practice trade unavailable: " + (why or ("position size is 0" if size is not None and size.lots < 1 else "tick the delayed-data option above")))
    store.add_signal({"signal_time": dec.signal_time, "interval": interval, "direction": p.direction, "score": round(dec.score, 1),
                      "entry": p.entry, "stop": p.stop, "t1": p.t1, "t2": p.t2, "data_status": md.status, "source": md.source,
                      "logged_at": now_local(cfg.data), "market": cfg.data.market, "symbol": cfg.data.name})


# ----------------------------------------------------------------------------- live signal page
def _chart_notes(a: Analysis, cfg: AppConfig, price: float | None, prev_close: float | None, minutes: pd.DataFrame | None,
                 extra: pd.DataFrame, is_open: bool, pref: str = "auto") -> None:
    """Where the chart's numbers come from, why they can differ from a broker's chart, and every minute's values."""
    md = a.md
    cur = cfg.data.currency
    st.caption(f"Candles: **{md.source}** ({md.status}) - fetched {md.fetched_at:%H:%M:%S} {cfg.data.tz_label}. "
               f"Previous close used for the % change: {prev_close:,.2f}." if prev_close else
               f"Candles: **{md.source}** ({md.status}) - fetched {md.fetched_at:%H:%M:%S} {cfg.data.tz_label}.")
    if md.source != "Groww" and cfg.data.groww_enabled:
        for n in md.notes:
            st.warning(n)
        if _client(cfg) is None:
            st.info("Connect Groww in the sidebar to load Indian market data.")
        else:
            st.info("Groww is connected but its data could not be used. The reason is above if one was reported; "
                    "otherwise press **Test Groww data access** in the sidebar to see which call fails.")
    src = minutes if minutes is not None and len(minutes) else a.md.df
    if not is_open and price and len(src):
        gap = float(src["Close"].iloc[-1]) - price
        if abs(gap) >= 0.05:
            st.caption(f"Last candle closes at {src['Close'].iloc[-1]:,.2f} but the official close is {price:,.2f} ({gap:+,.2f}). "
                       "The official close is set by the exchange (index calculation or closing auction), not by the last trade; "
                       "brokers such as Groww show the official figure.")
    with st.expander("Values for every bar (latest first)"):
        t = src.tail(60).copy()
        if extra is not None and len(extra) and src is a.md.df:
            t = pd.concat([t, extra[~extra.index.isin(t.index)]])
        t["Change"] = t["Close"] - t["Open"]
        t = t.iloc[::-1]
        t.index = t.index.strftime("%d %b %H:%M")
        t.index.name = f"Bar start ({cfg.data.tz_label})"
        cols = [c for c in ("Open", "High", "Low", "Close", "Change", "Volume") if c in t and (c != "Volume" or t["Volume"].sum() > 0)]
        st.dataframe(t[cols].round(2), width="stretch", height=320)
        st.caption(f"Bar size: {'1 min' if src is minutes else a.md.interval}. Prices in {cur}.")


def _overview_check(a: Analysis, cfg: AppConfig, client, ex) -> None:
    """Second opinion from Market Overview (world markets, FII/DII, options, news). Compares only - the signal above is unchanged."""
    if cfg.data.market != "IN" or cfg.data.yahoo_symbol != "^NSEI":
        return
    ov, loading, err = get_overview(a, cfg, client, _mi_settings())
    direction = a.decision.plan.direction if ex.kind == "buy" and a.decision.plan else None
    if ov is None:
        msg = ("Market Overview could not be loaded (" + err + "). The signal above does not depend on it." if err and not loading
               else "Checking Market Overview (world markets, FII/DII, options, news)… this takes a few seconds the first time.")
        _html(f'<div class="callout c-flat"><b>Market Overview check:</b> {html.escape(msg)}</div>')
        return
    tone, text = compare_overview(direction, ov)
    age = max(0, int(time.time() - ov.computed_at))
    gaps = f" Missing data: {html.escape('; '.join(ov.gaps))}." if ov.gaps else ""
    _html(f'<div class="callout c-{tone}"><b>Market Overview check:</b> {html.escape(text)}{gaps} '
          f'<span class="muted">Updated {age}s ago · for information only - it does not change the signal. Open <b>Market Overview</b> for the full reasons.</span></div>')


CHART_TF = {"same": "", "1m": "1 min", "3m": "3 min", "5m": "5 min", "15m": "15 min"}


def _live_graph(cfg, pref, interval, view, store) -> None:
    """Home page: price bar, signal card, live chart. Ticks stream on a background thread."""
    with st.expander("Chart options"):
        style = st.segmented_control("Chart style", ["TradingView style", "Classic (Plotly)"], default="TradingView style", key="sg_live_style",
                                     help="TradingView style: free crosshair with the exact price on the axis, OHLC readout, last-price tag. "
                                          "Classic keeps the tick trail and 1-minute line.") or "TradingView style"
        c = st.columns(3)
        speed = c[0].selectbox("Redraw every", [5, 10, 15, 30, 60, 0], index=2, format_func=lambda s: f"{s} s" if s else "Off (manual)", key="sg_live_every",
                               help="How often the page and chart redraw. Longer is calmer and uses less data; Off redraws only when you click something.")
        show_trail = c[1].checkbox("Show tick trail (Classic)", True, key="sg_live_trail")
        trail_min = c[2].selectbox("Trail length", [2, 5, 10, 30], index=1, format_func=lambda m: f"{m} min", key="sg_live_trail_min",
                                   disabled=not show_trail)
        show_minutes = st.checkbox("Show every minute (values table; 1-min line in Classic)", True, key="sg_live_minutes",
                                   help="Candles follow the 'Candle size' setting. Pick 1m as the candle size to see each minute as a candle.")
        show_five = st.checkbox("Show 5-min close line (Classic)", True, key="sg_live_five",
                                help="One point per 5-minute bar, next to the 1-minute line. Hover a point for that bar's open, high, low and close.")
        st.caption("The chart updates in place (no page reload); zoom and pan are kept. Signals use completed candles only - "
                   "the live candle is for display.")
        show = chart_show("sg_live", cfg.indicators.ema_periods, expander=False) if style == "TradingView style" else None

    @st.fragment(run_every=f"{speed}s" if speed else None)
    def body():
        client = _client(cfg)
        try:
            a = analyze(pref, client_token(client), interval, cfg, _client=client)
        except DataUnavailable as exc:
            st.error(f"Market data unavailable: {exc}")
            return
        except Exception as exc:
            st.error(f"Unexpected error while loading data: {exc}")
            return
        hub = get_hub()
        is_open = market_open(cfg.data)
        use_groww = cfg.data.groww_enabled and client is not None and pref in ("auto", "groww")
        key = f"groww:{cfg.data.groww_trading_symbol}" if use_groww else cfg.data.yahoo_symbol
        if is_open:
            if use_groww:
                hub.watch_groww(key, client, cfg.data.groww_exchange, cfg.data.groww_trading_symbol)
            else:
                hub.watch_yahoo(key)

        now_ts = time.time()
        ticks = hub.ticks(key, since=now_ts - 8 * 3600) if is_open else []
        last = hub.last(key) if is_open else None
        status, detail = feed_status(last.ts if last else None, is_open, now_ts, bool(hub.error(key)))
        seed = a.forming.iloc[-1] if len(a.forming) else None
        extra = tick_candles(ticks, a.interval_min, cfg.data, after=a.d.index[-1], forming_seed=seed)
        if extra.empty and len(a.forming):
            extra = a.forming[["Open", "High", "Low", "Close"]]
        price = last.price if last else a.price
        prev_close = a.prev_close
        prev_seen = st.session_state.get("sg_live_prev_price")
        st.session_state["sg_live_prev_price"] = price
        arrow = "" if prev_seen is None or price == prev_seen else ("▲" if price > prev_seen else "▼")
        dec = a.decision

        # 1) where are we: price, change, market status, trend, feed, last update
        render_market_status(cfg, a, price, prev_close, status, detail, is_open, arrow)

        # 2) what to do: signal card + the confirmations behind it
        tctx = _trade_context(a, cfg, client)
        ex = explain(a, cfg, tctx.rec, tctx.size, tctx.snap.expiry if tctx.snap else None)
        left, right = st.columns([3, 2], gap="medium")
        with left:
            render_signal_card(ex, a, cfg)
        with right:
            render_confirmations(ex)
        _trade_tiles(a, cfg, tctx)
        _overview_check(a, cfg, client, ex)

        # 3) the chart
        st.markdown("##### Live chart")
        trail = None
        if show_trail and ticks:
            cut = now_ts - trail_min * 60
            pts = [(to_local(t.ts, cfg.data), t.price) for t in ticks if t.ts >= cut]
            if pts:
                trail = pd.DataFrame(pts, columns=["time", "price"]).set_index("time")
        plan = dec.plan if status in ("LIVE", "QUIET") else None
        tv = style == "TradingView style"
        chart_a, chart_extra = a, extra
        hover = 1
        if tv:
            hover = st.segmented_control("Hover shows", [1, 5], default=1, key="sg_hover_min", format_func=lambda m: f"{m}-min values",
                                         help="Slide the mouse across a candle bigger than this and the readout shows the exact 1-minute or 5-minute bar under it.") or 1
            tf = st.segmented_control("Chart candles", list(CHART_TF), default="same", key="sg_chart_tf",
                                      format_func=lambda k: f"Signal ({interval})" if k == "same" else CHART_TF[k],
                                      help="Switch the chart's candle size. The signal, score and plan above keep using the candle size chosen in the sidebar.") or "same"
            if tf != "same" and tf != interval:
                try:
                    chart_a = analyze(pref, client_token(client), tf, cfg, _client=client)
                    chart_seed = chart_a.forming.iloc[-1] if len(chart_a.forming) else None
                    chart_extra = tick_candles(ticks, chart_a.interval_min, cfg.data, after=chart_a.d.index[-1], forming_seed=chart_seed)
                    if chart_extra.empty and len(chart_a.forming):
                        chart_extra = chart_a.forming[["Open", "High", "Low", "Close"]]
                except Exception as exc:
                    st.caption(f"Could not build {CHART_TF[tf]} candles ({exc}); showing {interval} candles instead.")
                    chart_a, chart_extra = a, extra
            if chart_a is not a:
                st.caption(f"Chart: {CHART_TF[tf]} candles. The signal, score and trade plan still use {interval} candles; "
                           "buy markers are placed on the chart candle that contains the signal.")
        minutes = None
        if show_minutes or tv:
            try:
                minutes = cached_recent(pref, client_token(client), "1m", 1200 if tv else 400, cfg.data, _client=client).df
            except Exception:
                minutes = None            # the candles still draw; only the per-minute readout is missing
        if tv:
            readout = minutes
            if hover == 5:
                try:
                    readout = cached_recent(pref, client_token(client), "5m", 450, cfg.data, _client=client).df
                except Exception:
                    readout = None
            render_tv_chart(tv_payload(chart_a.d, chart_extra, cfg, chart_a.interval_min, a.levels, plan, dec.signal_time, price, prev_close,
                                       view["bars"], height=700, minutes=readout, marker_df=a.d if chart_a is not a else None, readout_min=hover, show=show))
        else:
            five = None
            if show_five:
                try:
                    five = cached_recent(pref, client_token(client), "5m", 450, cfg.data, _client=client).df
                except Exception:
                    five = None           # the rest of the chart still draws
            fig = live_chart(a.d, extra, trail, cfg, a.interval_min, a.levels, plan, dec.signal_time, price if is_open else None,
                             min(view["bars"], 400), height=700, minute_line=minutes if a.interval_min > 1 else None, five_line=five)
            plot(fig, key="sg_live_graph")
        _chart_notes(a, cfg, price, prev_close, minutes, extra, is_open, pref)
        if not is_open:
            st.info(f"{cfg.data.name} is closed - the chart shows the last session. Live updates start automatically at the open.")
        elif status == "CONNECTING":
            st.caption("Connecting to the live feed… the first tick can take a few seconds.")
        elif hub.error(key):
            st.caption(f"⚠️ {hub.error(key)} - reconnecting automatically.")

        # 4) plan, practice and glossary
        t_plan, t_paper, t_help = st.tabs(["What to do", "Practice trade (paper)", "Glossary"])
        with t_plan:
            _signal_details(ex)
        with t_paper:
            _paper_controls(a, cfg, tctx, store, interval, "home")
        with t_help:
            st.markdown(GLOSSARY)
    body()


# ----------------------------------------------------------------------------- track record tab
@st.cache_data(ttl=30, show_spinner=False)
def _candles_for_records(pref: str, token: str, interval: str, start: date, end: date, cfg: AppConfig, _client=None) -> pd.DataFrame:
    md = fetch_history(pref, _client, interval, start, end, 10, cfg.data)
    return completed_only(md.df, INTERVAL_MINUTES[interval], now_local(cfg.data))


def _track_record(cfg, pref, interval, store) -> None:
    @st.fragment
    def body():
        client = _client(cfg)
        token = client_token(client)
        m = INTERVAL_MINUTES[interval]
        today = now_local(cfg.data).date()
        records = store.signals(500)

        c = st.columns([2.2, 3, 1.4], vertical_alignment="bottom")
        src = c[0].segmented_control("Show", ["Live signals", "Historical replay"], default="Live signals" if records else "Historical replay",
                                     key="sg_tr_src") or "Historical replay"
        c[1].caption("A signal is a **win** if price reached **Target 1 before the stop-loss**. Every signal in the period is counted - none are hidden.")

        if src == "Live signals":
            if not records:
                st.info("No live signals have been recorded yet. The app saves each real signal automatically while the market is open, "
                        "then scores it here once price has moved. Switch to **Historical replay** to see results right now.")
                return
            frames = []
            try:
                for iv in sorted({r["interval"] for r in records}):
                    recs = [r for r in records if r["interval"] == iv]
                    first = min(pd.Timestamp(r["signal_time"]).date() for r in recs)
                    candles = _candles_for_records(pref, token, iv, first, today, cfg, _client=client)
                    frames.append(evaluate_records(candles, recs, cfg, INTERVAL_MINUTES[iv], today))
                live_df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
            except DataUnavailable as exc:
                st.warning(f"Could not score the live signals: {exc}")
                return
            render_track(live_df, cfg, "live_signals", "Live signals")
            return

        st.caption(f"Runs the exact same rules over past candles of **{cfg.data.name}** ({interval} candles). "
                   "Yahoo keeps ~29 days of 1-minute and ~59 days of 3/5/15/30-minute data.")
        d1, d2 = st.columns([3, 1], vertical_alignment="bottom")
        days = d1.slider("Look back (days)", 3, 58, 20, key="sg_tr_days")
        run = d2.button("Run replay", type="primary", key="sg_tr_run", width="stretch")
        key = (cfg.data.market, cfg.data.yahoo_symbol, interval, days, pref)
        if run:
            start, end = today - timedelta(days=days), today
            try:
                with st.spinner("Replaying past signals..."):
                    md = cached_history(pref, token, interval, start, end, 300, cfg.data, _client=client)
                    done = completed_only(md.df, m, now_local(cfg.data))
                    d = generate_signals(prepare(done, cfg), cfg, m)
                    df = evaluate_signals(d, cfg, m, start, end)
                    base = baseline_random(d, cfg, m, start, end, like=df)
                st.session_state["sg_tr_result"] = {"key": key, "df": df, "base": base, "source": md.source, "bars": len(d),
                                                    "volume": md.volume_source, "range": (start, end)}
            except DataUnavailable as exc:
                st.error(str(exc))
                return
            except Exception as exc:
                st.error(f"Replay failed: {exc}")
                return
        res = st.session_state.get("sg_tr_result")
        if not res or res["key"] != key:
            st.info("Pick how far back to look and click **Run replay**.")
            return
        st.caption(f"Data: {res['source']} · {res['bars']} candles · volume: {res['volume']} · "
                   f"{res['range'][0]:%d %b} → {res['range'][1]:%d %b %Y} · these are HISTORICAL results, not live trades.")
        if res["df"].empty:
            st.warning("The rules produced no signals in this period (they are deliberately selective). Try a longer look-back or another candle size.")
            return
        render_track(res["df"], cfg, "signal_history", "In this period", res["base"])
        st.caption("Past performance does not predict future results. Results depend on the period and candle size you pick.")
    body()


# ----------------------------------------------------------------------------- dashboard tab
def _client(cfg: AppConfig):
    """Groww session when the market supports it (India), else None."""
    return st.session_state.get("groww") if cfg.data.groww_enabled else None


def _dashboard(cfg, pref, interval, refresh, view, store) -> None:
    @st.fragment(run_every=f"{refresh}s")
    def body():
        client = _client(cfg)
        try:
            a = analyze(pref, client_token(client), interval, cfg, _client=client)
        except DataUnavailable as exc:
            st.error(f"Market data unavailable: {exc}")
            return
        except Exception as exc:
            st.error(f"Unexpected error while loading data: {exc}")
            return
        dec, state, md = a.decision, a.state, a.md
        cur, word, call, put = cfg.data.currency, cfg.data.lot_word, cfg.data.call_label, cfg.data.put_label
        st.session_state["sg_last_price"] = a.price
        _refresh_paper(store, a, cfg)

        cls = {"LIVE": "b-live", "DELAYED": "b-delayed", "HISTORICAL": "b-hist"}[md.status]
        st.markdown(
            f'<span class="badge {cls}">{md.status}</span> &nbsp; <b>{md.source}</b> · {md.status_detail} · '
            f'volume: {html.escape(md.volume_source)} · last completed candle {a.d.index[-1]:%d %b %H:%M} · '
            f'updated {a.computed_at:%H:%M:%S} {cfg.data.tz_label}', unsafe_allow_html=True)
        for n in md.notes:
            st.caption(f"ℹ️ {n}")
        if md.status == "HISTORICAL":
            st.warning("Market is closed: everything below reflects the **last session** and is not a tradable signal.")
        elif md.status == "DELAYED":
            st.warning("Data is **delayed** (not a guaranteed real-time feed). Signals may already be stale - do not treat them as live.")

        ctx = _trade_context(a, cfg, client)
        st.caption("These are the detailed numbers behind the signal. For the plain-English answer, open **Live Signal**.")

        # --- row 1
        c = st.columns(4)
        up = a.day_change_pct >= 0
        _kpi(c[0], cfg.data.name, f"{a.price:,.2f}", f"{a.day_change_pct:+.2f}% today", "up" if up else "down")
        _kpi(c[1], "Today's change", f"{a.change_pts:+,.2f} pts",
             f"{state['from_open_pct']:+.2f}% from open · H {state['day_high']:,.2f} L {state['day_low']:,.2f}", "up" if a.change_pts >= 0 else "down")
        ms = state["label"]
        _kpi(c[2], "Market status", ms, f"{state['score']:+d} of ±{state['votes']} trend votes" + (" · squeeze" if state["squeeze"] else ""),
             {"Bullish": "up", "Bearish": "down"}.get(ms, "flat"))
        if md.status == "HISTORICAL":
            _kpi(c[3], "Suggested action", "MARKET CLOSED", "Last-session evaluation shown dimmed", "flat")
        else:
            act = {"CE": f"BUY {call}", "PE": f"BUY {put}"}.get(dec.action, "NO TRADE")
            _kpi(c[3], "Suggested action", act, (f"Fresh signal · {dec.bars_ago} bar(s) ago" if dec.plan else (dec.blockers[0] if dec.blockers else "")),
                 {"CE": "up", "PE": "down"}.get(dec.action, "flat"))

        # --- row 2
        c = st.columns(6)
        p = dec.plan
        dim = "muted" if md.status == "HISTORICAL" else ""
        side = call if p and p.direction == "CE" else put
        _kpi(c[0], "Signal strength", f"{dec.score:.0f}/100", dec.label + (f" · {side}" if p else ""), dim, bar=dec.score)
        _kpi(c[1], "Entry", f"{p.entry:,.2f}" if p else "—", "Signal-candle close (ref.)" if p else "", dim)
        _kpi(c[2], "Stop-loss", f"{p.stop:,.2f}" if p else "—", f"{p.risk_pts:,.2f} pts risk" if p else "Required for every trade", "down " + dim)
        _kpi(c[3], "Target 1", f"{p.t1:,.2f}" if p else "—", f"+{abs(p.t1 - p.entry):,.2f} pts" if p else "", "up " + dim)
        _kpi(c[4], "Target 2", f"{p.t2:,.2f}" if p else "—", f"+{abs(p.t2 - p.entry):,.2f} pts" if p else "", "up " + dim)
        _kpi(c[5], "Risk : Reward", f"1 : {p.rr1:.1f} / {p.rr2:.1f}" if p else "—", "to T1 / T2" if p else "", dim)

        # --- row 3
        c = st.columns(4)
        _kpi(c[0], "Signal generated", f"{dec.signal_close_time:%H:%M}" if dec.signal_close_time is not None else "—",
             f"candle {dec.signal_time:%d %b %H:%M} closed (confirmed on close)" if dec.signal_time is not None else "No signal on recent candles", dim)
        rec, rec_msg, size = ctx.rec, ctx.rec_msg, ctx.size
        if p:
            _kpi(c[1], "Position size", f"{size.lots} {word}(s)" if size.lots else f"0 {word}s",
                 f"max loss ≈ {_money(size.est_risk, cfg)} of {_money(size.max_risk, cfg)}" + ("" if rec else " (premium est.)") + (f" · {size.note}" if size.note else ""), dim)
            if rec:
                kname = call if rec.kind == "CE" else put
                _kpi(c[2], "Suggested strike", f"{oc.fmt_strike(rec.strike)} {kname} ({rec.moneyness})",
                     f"Premium {cur}{rec.ltp:,.2f} · Δ {rec.delta:.2f} · SL {cur}{rec.sl_premium:,.2f} / T1 {cur}{rec.t1_premium:,.2f} (est.)", dim)
            else:
                _kpi(c[2], "Suggested strike", "Not available", rec_msg, "flat")
        else:
            _kpi(c[1], "Position size", "—", "Calculated when a signal exists")
            _kpi(c[2], "Suggested strike", "—", "Only recommended with a signal and reliable chain data")

        pnl_today, n_today = _today_stats(store, cfg)
        allowed, why = daily_limit_check(cfg.risk, pnl_today, n_today)
        _kpi(c[3], "Daily risk guard", "OK" if allowed else "BLOCKED", why or f"{n_today}/{cfg.risk.max_trades_per_day} trades · P&L {_money(pnl_today, cfg)} today", "up" if allowed else "down")

        # --- practice trade
        _paper_controls(a, cfg, ctx, store, interval, "dash")

        with st.expander("Why this decision? (factor scores)", expanded=not p):
            if dec.blockers and not p:
                for b in dec.blockers:
                    st.markdown(f"- {b}")
            if dec.notes:
                for n in dec.notes:
                    st.markdown(f"- {n}")
            st.dataframe(dec.factors, hide_index=True, width="stretch")
            st.caption(f"Bullish score {dec.bull_score:.0f} · Bearish score {dec.bear_score:.0f}. Requires ≥ {cfg.signal.min_confirmations} agreeing factors"
                       f"{' incl. a pattern/breakout trigger' if cfg.signal.require_trigger else ''}.")

        with st.expander("Strategy signals (18 strategies: BUY → call, SELL → put)"):
            strat_df, cons = strategy_signals(a.d, cfg)
            calls, puts = cfg.data.call_label, cfg.data.put_label
            st.markdown(f"**{cons['buy']}** strategies say **{calls}** · **{cons['sell']}** say **{puts}** · consensus score **{cons['score']:+.0f}** "
                        f"({'leaning ' + (calls if cons['bias'] == 'BUY' else puts) if cons['bias'] != 'NONE' else 'no lean'}).")
            if len(strat_df):
                st.dataframe(strat_df, hide_index=True, width="stretch")
            else:
                st.caption("No strategy fired on the last completed candles.")
            st.caption("Each strategy is a separate rule set; entry is the signal candle's close, the stop is ATR/structure based and the target is at least 2x the risk. "
                       "The consensus also feeds the main score as one factor.")

        plot(
            signal_chart(a.d, cfg, a.interval_min, a.forming, a.levels, p if md.status != "HISTORICAL" else None,
                         dec.signal_time, view["bars"], view["bb"], view["patterns"], view["sr"], view["signals"]),
            key="sg_chart")
        st.caption("Candlesticks drawn with a hollow grey outline are still forming and are excluded from every calculation. "
                   "Pattern markers show the name on the chart; hover for the explanation.")
    body()


# ----------------------------------------------------------------------------- indicators tab
def _indicators(cfg, pref, interval, refresh) -> None:
    @st.fragment(run_every=f"{refresh}s")
    def body():
        client = _client(cfg)
        try:
            a = analyze(pref, client_token(client), interval, cfg, _client=client)
        except Exception as exc:
            st.error(f"Market data unavailable: {exc}")
            return
        d = a.d
        tbl = indicator_summary(d, cfg.indicators, cfg.signal.rsi_overbought, cfg.signal.rsi_oversold)
        colour = lambda v: {"Bullish": "color:#26a69a;font-weight:700", "Bearish": "color:#ef5350;font-weight:700"}.get(v, "")
        st.dataframe(tbl.style.map(colour, subset=["Signal"]), hide_index=True, width="stretch")

        st.markdown("##### Volume analysis")
        c = st.columns(4)
        if d.attrs.get("has_volume"):
            r = d.iloc[-1]
            c[0].metric("Last candle volume", f"{r['Volume']:,.0f}")
            c[1].metric("Average volume", f"{r['vol_ma']:,.0f}")
            c[2].metric("Relative volume", f"{r['rel_vol']:.2f}x")
            c[3].metric("Source", a.md.volume_source.split(" (")[0])
        else:
            hint = (f"Log in to Groww to use {cfg.data.groww_trading_symbol} futures volume" if cfg.data.market == "IN"
                    else "Choose an ETF such as SPY/QQQ (they have real volume) instead of an index")
            st.info(f"{cfg.data.name} has no traded volume. {hint}; until then VWAP uses a price-only proxy "
                    "and the volume factor is excluded from scoring (scores are rescaled over the remaining factors).")

        l, r = st.columns(2)
        with l:
            st.markdown("##### Support & resistance")
            lv = pd.DataFrame([{"Level": round(x.price, 1), "Type": x.kind.title(), "Touches": x.touches, "Source": x.source,
                                "Distance (pts)": round(x.price - a.price, 1)} for x in sorted(a.levels, key=lambda z: -z.price)])
            st.dataframe(lv, hide_index=True, width="stretch")
        with r:
            st.markdown("##### Recent candlestick patterns")
            ev = pattern_events(d, d[[f"p_{n}" for n in PATTERNS]].rename(columns=lambda c: c[2:]))
            if ev.empty:
                st.caption("No patterns detected in the loaded window.")
            else:
                used = set(active_patterns(cfg.patterns))
                ev = ev.tail(12).iloc[::-1]
                ev = ev.assign(time=ev["time"].dt.strftime("%d %b %H:%M"), used=["Yes" if p in used else "No" for p in ev["pattern"]])
                st.dataframe(ev[["time", "pattern", "direction", "used", "explanation"]].rename(columns={"used": "In signals"}),
                             hide_index=True, width="stretch")
    body()
    render_pattern_study(cfg, pref, interval, _client(cfg))


# ----------------------------------------------------------------------------- options tab
def _options(cfg, pref, interval) -> None:
    client = _client(cfg)
    src = cfg.data.options_source
    if src == "none":
        st.info(f"No listed options for {cfg.data.name}. Pick an ETF such as SPY or QQQ to see an options chain.")
        return
    if src == "groww" and client is None:
        st.info("🔐 The options chain comes from your Groww account. Log in using the panel on the left. "
                "Without it no strike is recommended - nothing is guessed or simulated.")
        return
    token = client_token(client)
    try:
        exps = _cached_expiries(token, cfg, now_local(cfg.data).date().isoformat(), _client=client)
    except Exception as exc:
        st.error(f"Could not load expiries: {exc}")
        return
    if not exps:
        st.warning("No upcoming option expiries returned.")
        return
    st.selectbox("Expiry", exps, key="sg_expiry", format_func=lambda e: f"{e:%d %b %Y} ({e:%A})")

    @st.fragment(run_every=f"{cfg.data.chain_refresh_seconds}s")
    def body():
        snap, msg = _chain(cfg, client)
        if snap is None:
            st.error(msg)
            return
        cur, call, put = cfg.data.currency, cfg.data.call_label, cfg.data.put_label
        badge = ("b-delayed", f"DELAYED · {snap.source}") if snap.delayed else ("b-live", f"LIVE · {snap.source}")
        _html(f'<span class="badge {badge[0]}">{badge[1]}</span> &nbsp; <span class="muted">chain fetched {snap.fetched_at:%H:%M:%S} {cfg.data.tz_label} · '
              f'expiry {snap.expiry:%d %b %Y} · strike step {snap.step:g}</span>')
        for pr in snap.problems:
            st.warning(f"Data check failed: {pr}")
        for n in snap.notes:
            st.caption(f"ℹ️ {n}")
        render_metric_row([
            ("Spot (chain)", f"{snap.spot:,.2f}", cfg.data.name, ""),
            ("ATM strike", oc.fmt_strike(snap.atm), "nearest to spot", ""),
            ("PCR (OI)", f"{snap.pcr_oi:.2f}" if snap.pcr_oi else "n/a", f"{oc.pcr_reading(snap.pcr_oi)}" + (f" · volume PCR {snap.pcr_volume:.2f}" if snap.pcr_volume else ""),
             pcr_tone(snap.pcr_oi)),
            ("Max pain", oc.fmt_strike(snap.max_pain) if snap.max_pain else "n/a", "strike where option buyers lose most", ""),
            (f"{call.title()} wall", oc.fmt_strike(snap.call_wall) if snap.call_wall else "n/a", "most call OI · resistance", "down"),
            (f"{put.title()} wall", oc.fmt_strike(snap.put_wall) if snap.put_wall else "n/a", "most put OI · support", "up"),
        ])
        t_chain, t_oi, t_tbl = st.tabs(["Option chain", "Open interest", "Table view"])
        with t_chain:
            width = st.slider("Strikes shown each side of ATM", 4, 20, 10, key="sg_oc_width")
            render_options_chain(snap, cfg, width)
            st.caption("OI = open interest. Change in OI is for the day where the data source provides it. ITM/ATM/OTM tags are per side.")
        with t_oi:
            plot(oi_chart(snap), key="sg_oi")
        with t_tbl:
            tbl = oc.display_table(snap, cfg, 12)
            atm_row = lambda row: ["background-color: rgba(59,130,246,.2)" if abs(row["Strike"] - snap.atm) < 1e-9 else "" for _ in row]
            st.dataframe(tbl.style.apply(atm_row, axis=1).format(precision=2, na_rep="-"), hide_index=True, width="stretch")
            st.download_button("Export CSV", tbl.to_csv(index=False).encode(), f"option_chain_{snap.expiry:%Y%m%d}.csv", "text/csv", key="sg_oc_csv")
        try:
            a = analyze(pref, client_token(client), interval, cfg, _client=client)
            p = a.decision.plan
            if p and a.md.status != "HISTORICAL":
                rec, why = oc.recommend_strike(snap, p.direction, p, a.price, cfg, a.decision.score)
                if rec:
                    kname = call if rec.kind == "CE" else put
                    iv = f"{rec.iv:.1f}%" if rec.iv is not None else "n/a"
                    st.success(f"**Recommended: {cfg.data.name} {snap.expiry:%d %b} {oc.fmt_strike(rec.strike)} {kname} ({rec.moneyness})** · "
                               f"premium {cur}{rec.ltp:,.2f} · Δ {rec.delta:.2f} · IV {iv} · 1 {cfg.data.lot_word} ≈ {_money(rec.lot_cost, cfg)}")
                    st.caption(" · ".join(rec.reasons))
                else:
                    st.warning(why)
            else:
                st.caption("No active signal - no strike is recommended.")
        except Exception:
            pass
    body()


# ----------------------------------------------------------------------------- risk & paper tab
def _risk_paper(cfg, pref, interval, refresh, store) -> None:
    cur, word = cfg.data.currency, cfg.data.lot_word
    st.markdown("##### Position size calculator")
    c = st.columns(5)
    ref = float(st.session_state.get("sg_last_price") or 100.0)
    entry = c[0].number_input(f"{cfg.data.name} entry", 0.01, 10_000_000.0, round(ref, 2), 0.05, key="sg_c_entry",
                              help="Defaults to the latest analysed price")
    stop = c[1].number_input("Stop-loss", 0.01, 10_000_000.0, round(ref * 0.998, 2), 0.05, key="sg_c_stop")
    prem = c[2].number_input(f"Option premium {cur} (0 = estimate)", 0.0, 100_000.0, 0.0, 0.05, key="sg_c_prem")
    pts = abs(entry - stop)
    if pts <= 0:
        c[3].error("Stop-loss must differ from entry")
    else:
        size = position_size(cfg.risk, pts, prem or estimate_premium(entry, cfg.risk))
        c[3].metric(f"{word.title()}s / qty", f"{size.lots} / {size.quantity}")
        c[4].metric("Est. max loss", _money(size.est_risk, cfg), help=f"Limit {_money(size.max_risk, cfg)} = {cfg.risk.max_risk_pct}% of capital")
        if size.note:
            st.warning(size.note)

    @st.fragment(run_every=f"{refresh}s")
    def journal():
        client = _client(cfg)
        try:
            a = analyze(pref, client_token(client), interval, cfg, _client=client)
            _refresh_paper(store, a, cfg)
        except Exception as exc:
            st.caption(f"Open trades not updated this cycle: {exc}")
        pnl, n = _today_stats(store, cfg)
        ok, why = daily_limit_check(cfg.risk, pnl, n)
        limit = cfg.risk.capital * cfg.risk.daily_loss_limit_pct / 100
        c = st.columns(4)
        c[0].metric("Realised P&L today", _money(pnl, cfg))
        c[1].metric("Daily loss limit", _money(-limit, cfg))
        c[2].metric("Trades today", f"{n} / {cfg.risk.max_trades_per_day}")
        c[3].metric("Guard", "OK" if ok else "BLOCKED")
        if not ok:
            st.error(why)

        trades = store.trades()
        st.markdown("##### Paper trades")
        if not trades:
            st.caption("No practice trades yet. When a signal is active, press **Practice this trade** on the Live signal page.")
        else:
            df = pd.DataFrame(trades)
            show = [c for c in ("created_at", "direction", "interval", "entry", "stop", "t1", "t2", "lots", "status", "exit_reason", "net_pnl", "charges") if c in df]
            st.dataframe(df[show], hide_index=True, width="stretch")
            closed = df[df["status"] == "CLOSED"] if "status" in df else df.iloc[0:0]
            if len(closed):
                s = trade_stats(closed.sort_values("created_at"), cfg.risk.capital)
                st.caption(f"Closed: {s['Total trades']} · win rate {s['Win rate %']}% · net {_money(s['Total net P&L'], cfg)} · max drawdown {_money(s['Max drawdown'], cfg)}")
        with st.expander("Signal log"):
            sig = store.signals(100)
            st.dataframe(pd.DataFrame(sig), hide_index=True, width="stretch") if sig else st.caption("No signals logged yet (only live/delayed signals are stored).")
    journal()


# ----------------------------------------------------------------------------- backtest tab
def _backtest(cfg, pref, interval) -> None:
    @st.fragment
    def body():
        client = _client(cfg)
        st.caption("This runs the same rules as the algo. BUY buys a call. SELL buys a put. The opposite tag closes that side and buys the other. "
                   "The same tag buys again, up to the open-trade cap, at the lots saved in Algo settings (2 lots and 10 trades until you change them). "
                   "A new trade fills at the next candle's open. Open trades are closed at 15:15. Stops stay off unless you turn them on in Algo settings. "
                   "Option P&L is estimated from index points, because old option prices are not stored.")
        c = st.columns([1, 1, 2])
        today = now_local(cfg.data).date()
        start = c[0].date_input("From", today - timedelta(days=14), max_value=today, key="sg_bt_start")
        end = c[1].date_input("To", today, max_value=today, key="sg_bt_end")
        use_chain = c[2].checkbox("Include the option-chain factor (OI, change in OI, PCR)", True, key="sg_bt_chain",
                                  disabled=cfg.data.name != "NIFTY 50",
                                  help="Uses the option-chain snapshots recorded by this app, exactly as the live signal does. Days without recorded snapshots stay price-only.")
        c[2].markdown(f"**{cfg.data.name}** · interval **{interval}** · provider **{pref}** · capital {_money(cfg.risk.capital, cfg)}")
        if not st.button("▶ Run backtest", type="primary", key="sg_bt_run"):
            st.info("Choose a date range and run. Yahoo serves ~29 days of 1-min and ~59 days of 5/15/30-min data" + ("; Groww goes further back." if cfg.data.groww_enabled else "."))
            return
        if start > end:
            st.error("Start date must be before end date.")
            return
        try:
            with st.spinner("Fetching historical candles and simulating..."):
                md = cached_history(pref, client_token(client), interval, start, end, 300, cfg.data, _client=client)
                bias = {}
                if use_chain and cfg.data.name == "NIFTY 50":
                    import oci_view
                    from oci_backtest import option_bias_history
                    bias = option_bias_history(oci_view.get_service().store, oci_view.D, INTERVAL_MINUTES[interval], start, end)
                res, d = backtest_frame(md.df, cfg, INTERVAL_MINUTES[interval], start, end, option_bias=bias)
        except DataUnavailable as exc:
            st.error(str(exc))
            return
        except Exception as exc:
            st.error(f"Backtest failed: {exc}")
            return
        st.markdown(f'<span class="badge b-hist">HISTORICAL</span> &nbsp; {md.source} · {md.interval} candles · {len(d)} bars loaded '
                    f'· volume: {html.escape(md.volume_source)}', unsafe_allow_html=True)
        in_range = (d.index.normalize() >= pd.Timestamp(start)) & (d.index.normalize() <= pd.Timestamp(end))
        n_chain = int(d.loc[in_range, "opt_bull"].notna().sum()) if "opt_bull" in d.columns else 0
        if n_chain:
            st.success(f"Option-chain factor included on {n_chain} of {int(in_range.sum())} candles in this range (days with recorded chain snapshots). "
                       "The other candles are price-only.")
        elif use_chain and cfg.data.name == "NIFTY 50":
            st.warning("No option-chain snapshots were recorded in this date range, so this backtest is price-only. "
                       "Keep the Option Chain Intelligence recorder running during market hours to build history.")
        for n in md.notes:
            st.caption(f"ℹ️ {n}")
        s = res.stats
        if s.get("Total trades", 0) == 0:
            st.warning(f"No trades in this range. {res.signals} signal(s) generated. Skipped: {res.skipped or 'none'}.")
        else:
            _backtest_totals(cfg, res, s)
        _backtest_splits(cfg, res, md.df, interval, start, end)
        st.caption("A single backtest on a short window is anecdotal. Treat results as a sanity check of the rules, not evidence of future profit.")
    body()


def _backtest_totals(cfg, res, s) -> None:
    c = st.columns(5)
    c[0].metric("Total trades", s["Total trades"])
    c[1].metric("Winning / Losing", f"{s['Winning trades']} / {s['Losing trades']}")
    c[2].metric("Win rate", f"{s['Win rate %']}%")
    c[3].metric("Net P&L", _money(s["Total net P&L"], cfg), delta=f"{s['Total net P&L'] / cfg.risk.capital * 100:+.2f}% of capital")
    c[4].metric("Max drawdown", _money(s["Max drawdown"], cfg), delta=f"-{s['Max drawdown %']}%", delta_color="inverse")
    c = st.columns(5)
    c[0].metric("Average profit", _money(s["Average profit"], cfg))
    c[1].metric("Average loss", _money(s["Average loss"], cfg))
    c[2].metric("Profit factor", f"{s['Profit factor']}")
    c[3].metric("Charges paid", _money(s["Total charges"], cfg))
    c[4].metric("Expectancy / trade", _money(s["Expectancy / trade"], cfg))
    plot(equity_chart(res.equity, cfg.risk.capital, cfg.data.currency), key="sg_eq")
    if res.skipped:
        st.caption("Skipped signals: " + ", ".join(f"{k} ({v})" for k, v in res.skipped.items()))
    t = res.trades.copy()
    t["day"] = pd.to_datetime(t["entry_time"]).dt.date
    daily = t.groupby("day")["net_pnl"].agg(["count", "sum"]).rename(columns={"count": "Trades", "sum": "Net P&L"})
    l, r = st.columns([2, 1])
    l.dataframe(t.drop(columns=["day", "t1_hit"]), hide_index=True, width="stretch")
    r.dataframe(daily, width="stretch")
    st.download_button("Download trades (CSV)", t.to_csv(index=False).encode(), "backtest_trades.csv", "text/csv")


_COARSER = {"1m": ("5m", "15m"), "3m": ("15m",), "5m": ("15m", "30m"), "15m": ("1h",), "30m": ("1h",)}


def _backtest_splits(cfg, res, raw, interval, start, end) -> None:
    """The run's own trades, plus the same candles packed into coarser bar sizes for the timeframe split."""
    frames = [res.trades] if not res.trades.empty else []
    for label in _COARSER.get(interval, ()):
        try:
            extra, _ = backtest_frame(resample_ohlc(raw, INTERVAL_MINUTES[label]), cfg, INTERVAL_MINUTES[label], start, end)
        except Exception:
            continue
        if not extra.trades.empty:
            frames.append(extra.trades)
    trades = pd.concat(frames, ignore_index=True) if frames else res.trades
    own = split_report(res.trades)
    by_time = split_report(trades)["timeframe"]
    st.markdown("**By pattern**")
    st.dataframe(own["pattern"], hide_index=True, width="stretch")
    a, b = st.columns(2)
    a.markdown("**By timeframe**")
    a.dataframe(by_time, hide_index=True, width="stretch")
    b.markdown("**By market type**")
    b.dataframe(own["market_type"], hide_index=True, width="stretch")
    a.caption("Timeframe rows after the one you picked are the same candles packed into larger bars.")


def _method(cfg) -> None:
    w = cfg.signal.weights
    call, put = cfg.data.call_label, cfg.data.put_label
    st.markdown(f"""
**How a signal is produced**

1. Only **completed** candles are analysed; the forming candle is ignored.
2. Seven factors are scored for both directions: {', '.join(f'{FACTOR_LABEL[f]} ({w[f]})' for f in FACTORS)}.
3. Score = earned weight / available weight × 100 (the volume factor is dropped, and the rest rescaled, when the feed has no volume).
4. **BUY {call} / BUY {put}** needs: score ≥ {cfg.signal.moderate_threshold:.0f} (≥ {cfg.signal.strong_threshold:.0f} = strong), at least {cfg.signal.min_confirmations} agreeing factors,
   {'a pattern or confirmed breakout trigger, ' if cfg.signal.require_trigger else ''}a {cfg.signal.score_margin:.0f}-point lead over the opposite side, and the trading-window filter.
5. **Duplicate control:** a signal fires when a setup first becomes valid, then the same direction is muted for {cfg.signal.cooldown_bars} bars.
6. **False-breakout control:** a breakout must close beyond the level by a buffer with a strong candle, then keep holding beyond it; the first bar only earns partial credit.
7. **Risk first:** no stop-loss, no trade. Setups with too little room before the next S/R, or poor reward/risk, are rejected.

Scores are **setup-strength under configurable rules, not probabilities of winning**.

**Educational use only.** This is not investment advice{' and not SEBI-registered advice' if cfg.data.market == 'IN' else ''}. Options are high-risk and can lose their entire premium.
The Live Signal and Practice pages never place orders (paper trading is simulated). Real orders are sent only from the F&O Trading page, and only after Live mode is armed.
""")


# ----------------------------------------------------------------------------- page bodies (wired up in ui_pages.py)
live_signal_page = _live_graph
trader_details_page = _dashboard
track_record_page = _track_record
indicators_page = _indicators
options_page = _options
risk_paper_page = _risk_paper
backtest_page = _backtest
method_page = _method
settings_form = _settings
