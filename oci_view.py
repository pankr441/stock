"""Option Chain Intelligence page: market overview, option-chain table, charts, the CALL / PUT signal card, paper trading and ML.

The page only renders. Fetching, analysis, signals, risk and paper trading live in the oci_* modules; `OciService` (one per server process)
refreshes the data on its own interval, so reruns and several browser tabs cost one API round-trip. The live part runs in a fragment, so the
auto-refresh never reruns the rest of the app.
"""
from dataclasses import replace
from datetime import datetime

import pandas as pd
import streamlit as st

import fo_contracts
import oci_charts as ch
from config import AppConfig
from data_provider import now_local
from markets import MARKETS, build_config
from oci_analysis import FLOW_WEIGHT, pcr_reading
from oci_backtest import compare
from oci_config import COMPONENT_LABEL, COMPONENTS, OciConfig
from oci_ml import MODEL_DIR, latest_features, load_models, train_all
from oci_service import OciService, Result
from oci_signals import BUY_CALL, BUY_PUT
from ui_components import signal_card_html
from ui_kit import esc, kpi, md, pill, plot

D = OciConfig()
_CSS = """<style>
.oci-why{border:1px solid var(--line);border-radius:12px;padding:10px 16px;background:var(--panel);font-size:.88rem;line-height:1.6;color:var(--txt2)}
.oci-why ul{margin:.3rem 0 .2rem;padding-left:1.1rem}.oci-why b{color:var(--txt)}
.oci-chk{display:grid;grid-template-columns:22px 1fr;gap:2px 8px;font-size:.86rem;line-height:1.5}
.oci-chk .ok{color:var(--up);font-weight:800}.oci-chk .no{color:var(--dn);font-weight:800}.oci-chk .na{color:var(--dim);font-weight:800}
.oci-chk small{color:var(--mut)}
</style>"""


@st.cache_resource
def get_service() -> OciService:
    return OciService()


def _inr(x, sign: bool = False) -> str:
    if x is None or x != x:
        return "n/a"
    return f"{'+' if sign and x > 0 else ''}{'-' if x < 0 else ''}₹{abs(x):,.0f}"


def _num(x, fmt: str = ",.2f", unit: str = "") -> str:
    return "n/a" if x is None or x != x else f"{x:{fmt}}{unit}"


def _nifty_cfg(ctx) -> AppConfig:
    """NIFTY 50 defaults with the user's indicator / pattern / cost settings on top."""
    u = next(x for x in MARKETS["IN"].underlyings if x.label == "NIFTY 50")
    base = build_config(MARKETS["IN"], u)
    c = ctx.cfg
    return replace(base, signal=c.signal, indicators=c.indicators, patterns=c.patterns, sr=c.sr, costs=c.costs)


# ============================================================================= settings
def _settings(ctx, app_cfg: AppConfig) -> OciConfig:
    """Every threshold, weight and limit is a widget with a default from oci_config. Returns the resulting config."""
    ss = st.session_state
    lot = fo_contracts.lot_size(app_cfg.data.groww_trading_symbol, now_local(app_cfg.data).date(), app_cfg.data.groww_exchange) or app_cfg.risk.lot_size
    with st.expander("⚙️ Settings: refresh, indicator weights, thresholds, strike filters, risk"):
        t_data, t_w, t_sig, t_strike, t_risk, t_exec = st.tabs(["Data", "Weights", "Signal rules", "Strike selection", "Risk", "Execution & ML"])
        with t_data:
            c = st.columns(4)
            refresh = c[0].number_input("Refresh every (seconds)", 5, 600, D.data.refresh_seconds, 5, key="oci_refresh",
                                        help="How often the option chain is fetched. Several tabs share one fetch.")
            max_age = c[1].number_input("Treat data older than (s) as stale", 15, 900, D.data.max_data_age_s, 15, key="oci_max_age")
            expiry_index = c[2].selectbox("Expiry", [0, 1, 2], format_func=lambda i: ["Nearest expiry", "Next expiry", "Third expiry"][i], key="oci_expiry")
            delayed = c[3].checkbox("Allow delayed data to trade", D.data.allow_delayed_data, key="oci_delayed",
                                    help="Off by default: delayed feeds (NSE public site, Yahoo) are analysed but never produce a trade signal.")
            c = st.columns(4)
            band = c[0].number_input("Strikes each side of ATM for the analysis", 3, 20, D.analysis.band_strikes, 1, key="oci_band")
            near = c[1].number_input("'Near' a level means within (% of spot)", 0.1, 3.0, D.analysis.near_level_pct, 0.1, key="oci_near")
            buildup = c[2].number_input("Significant OI change (% of strike OI)", 1.0, 50.0, D.analysis.buildup_pct, 1.0, key="oci_buildup")
            look = c[3].number_input("Compare with snapshot from (min ago)", 1, 30, D.data.history_lookback_min, 1, key="oci_look")
        with t_w:
            st.caption("Relative weights - they are normalised to 100%, so only the proportions matter.")
            c = st.columns(5)
            weights = {k: c[i].number_input(COMPONENT_LABEL[k], 0.0, 100.0, D.signal.weights[k], 5.0, key=f"oci_w_{k}") for i, k in enumerate(COMPONENTS)}
        with t_sig:
            c = st.columns(4)
            dom = c[0].number_input("Minimum leading score", 40.0, 95.0, D.signal.min_dominant_score, 1.0, key="oci_dom")
            margin = c[1].number_input("Minimum lead over the other side", 0.0, 60.0, D.signal.min_margin, 1.0, key="oci_margin")
            conf_min = c[2].number_input("Minimum confidence", 0.0, 100.0, D.signal.min_confidence, 1.0, key="oci_conf")
            cooldown = c[3].number_input("Cooldown (min) before the same direction repeats", 0, 120, D.signal.cooldown_minutes, 1, key="oci_cooldown")
            c = st.columns(4)
            confirm = c[0].number_input("Indicator groups that must confirm (of 5)", 2, 5, D.signal.min_confirming_components, 1, key="oci_confirm",
                                        help="Never below 2: a signal cannot rest on one indicator.")
            conflicts = c[1].number_input("Conflicting groups allowed", 0, 4, D.signal.max_conflicts, 1, key="oci_conflicts")
            conds = c[2].number_input("Conditions that must be met (of 6)", 1, 6, D.signal.min_conditions, 1, key="oci_conds")
            cross = c[3].checkbox("Need option-chain AND price/indicator evidence", D.signal.require_cross_confirmation, key="oci_cross")
            c = st.columns(4)
            rsi_bull = c[0].number_input("CALL needs RSI at least", 40.0, 70.0, D.signal.rsi_bull_min, 1.0, key="oci_rsi_bull")
            rsi_bear = c[1].number_input("PUT needs RSI at most", 30.0, 60.0, D.signal.rsi_bear_max, 1.0, key="oci_rsi_bear")
            mom = c[2].number_input("Momentum: spot move over the window (%)", 0.0, 0.5, D.signal.momentum_min_pct, 0.01, key="oci_mom")
            vbuf = c[3].number_input("Clear VWAP by (ATR)", 0.0, 1.0, D.signal.vwap_buffer_atr, 0.05, key="oci_vbuf")
        with t_strike:
            c = st.columns(4)
            itm = c[0].number_input("ITM strikes considered", 0, 4, D.strike.itm_strikes, 1, key="oci_itm")
            otm = c[1].number_input("OTM strikes considered", 0, 6, D.strike.otm_strikes, 1, key="oci_otm")
            min_oi = c[2].number_input("Minimum open interest", 0, 5_000_000, D.strike.min_oi, 5_000, key="oci_min_oi")
            min_vol = c[3].number_input("Minimum volume", 0, 5_000_000, D.strike.min_volume, 500, key="oci_min_vol")
            c = st.columns(4)
            spread = c[0].number_input("Maximum bid-ask spread (%)", 0.1, 20.0, D.strike.max_spread_pct, 0.5, key="oci_spread")
            min_prem = c[1].number_input("Minimum premium (₹)", 0.0, 500.0, D.strike.min_premium, 5.0, key="oci_min_prem")
            tdelta = c[2].number_input("Target delta", 0.2, 0.9, D.strike.target_delta, 0.05, key="oci_tdelta")
            unk = c[3].checkbox("Allow strikes with no live bid/ask", D.strike.allow_unknown_spread, key="oci_unk")
        with t_risk:
            c = st.columns(4)
            capital = c[0].number_input("Capital (₹)", 10_000.0, 100_000_000.0, float(ctx.cfg.risk.capital), 10_000.0, key="oci_capital")
            dloss = c[1].number_input("Maximum daily loss (% of capital)", 0.1, 20.0, D.risk.max_daily_loss_pct, 0.5, key="oci_dloss")
            ntrades = c[2].number_input("Maximum trades per day", 1, 20, D.risk.max_trades_per_day, 1, key="oci_ntrades")
            rpt = c[3].number_input("Risk per trade (% of capital)", 0.1, 10.0, D.risk.risk_per_trade_pct, 0.1, key="oci_rpt")
            c = st.columns(4)
            expo = c[0].number_input("Maximum exposure (% of capital)", 1.0, 100.0, D.risk.max_exposure_pct, 5.0, key="oci_expo")
            maxlots = c[1].number_input("Maximum lots", 1, 20, D.risk.max_lots, 1, key="oci_maxlots")
            slatr = c[2].number_input("Stop distance (ATR, via delta)", 0.2, 3.0, D.risk.sl_atr_mult, 0.1, key="oci_slatr")
            minrr = c[3].number_input("Minimum reward / risk", 0.5, 5.0, D.risk.min_rr, 0.1, key="oci_minrr")
            c = st.columns(4)
            t1 = c[0].number_input("Target 1 (x risk)", 0.5, 5.0, D.risk.t1_r, 0.1, key="oci_t1")
            t2 = c[1].number_input("Target 2 (x risk)", 1.0, 8.0, D.risk.t2_r, 0.1, key="oci_t2")
            minsl = c[2].number_input("Stop never tighter than (% of premium)", 5.0, 50.0, D.risk.min_sl_pct, 1.0, key="oci_minsl")
            maxsl = c[3].number_input("Stop never wider than (% of premium)", 10.0, 80.0, D.risk.max_sl_pct, 1.0, key="oci_maxsl")
        with t_exec:
            c = st.columns(4)
            slip = c[0].number_input("Slippage (premium points per fill)", 0.0, 10.0, D.execution.slippage_points, 0.25, key="oci_slip")
            delay = c[1].number_input("Backtest order delay (snapshots)", 1, 10, D.execution.entry_delay_snapshots, 1, key="oci_delay")
            eprob = c[2].number_input("ML enters when calibrated P(up) is beyond", 0.51, 0.9, D.ml.entry_prob, 0.01, key="oci_eprob")
            minsnap = c[3].number_input("Minimum snapshots to train", 100, 100_000, D.ml.min_snapshots, 100, key="oci_minsnap")
            st.caption("Real order execution is disabled in this version: only the simulated paper broker is available.")
    return replace(
        D, expiry_index=int(expiry_index), auto_paper=bool(ss.get("oci_auto_paper", False)),
        data=replace(D.data, refresh_seconds=int(refresh), max_data_age_s=int(max_age), allow_delayed_data=bool(delayed), history_lookback_min=int(look),
                     quote_strikes_each_side=max(D.data.quote_strikes_each_side, int(band))),
        analysis=replace(D.analysis, band_strikes=int(band), near_level_pct=float(near), buildup_pct=float(buildup)),
        signal=replace(D.signal, weights=weights, min_dominant_score=float(dom), min_margin=float(margin), min_confidence=float(conf_min),
                       cooldown_minutes=int(cooldown), min_confirming_components=int(confirm), max_conflicts=int(conflicts), min_conditions=int(conds),
                       require_cross_confirmation=bool(cross), rsi_bull_min=float(rsi_bull), rsi_bear_max=float(rsi_bear), momentum_min_pct=float(mom),
                       vwap_buffer_atr=float(vbuf)),
        strike=replace(D.strike, itm_strikes=int(itm), otm_strikes=int(otm), min_oi=int(min_oi), min_volume=int(min_vol), max_spread_pct=float(spread),
                       min_premium=float(min_prem), target_delta=float(tdelta), allow_unknown_spread=bool(unk)),
        risk=replace(D.risk, capital=float(capital), max_daily_loss_pct=float(dloss), max_trades_per_day=int(ntrades), risk_per_trade_pct=float(rpt),
                     max_exposure_pct=float(expo), max_lots=int(maxlots), sl_atr_mult=float(slatr), min_rr=float(minrr), t1_r=float(t1), t2_r=float(t2),
                     min_sl_pct=float(minsl), max_sl_pct=float(maxsl), lot_size=int(lot)),
        execution=replace(D.execution, slippage_points=float(slip), entry_delay_snapshots=int(delay)),
        ml=replace(D.ml, entry_prob=float(eprob), min_snapshots=int(minsnap)))


# ============================================================================= A. market overview
def _status(svc: OciService, res: Result) -> None:
    cap = res.capture
    age = (res.evaluated_at - cap.ts).total_seconds()
    chips = (pill(cap.source, "acc") + pill("DELAYED" if cap.delayed else "LIVE", "warn" if cap.delayed else "up") + pill(f"Expiry {cap.expiry:%d %b %Y}", "flat")
             + pill(f"Chain {cap.ts:%H:%M:%S} ({age:.0f}s ago)", "warn" if res.block.startswith("Option-chain data is stale") else "flat")
             + pill("Recording snapshots" if svc.recording else "Recording only while this page is open", "flat"))
    md(f'<div class="chips" style="display:flex;gap:8px;flex-wrap:wrap">{chips}</div>')
    if res.block:
        st.warning(f"Signals are paused: {res.block}")
    if svc.error:
        st.warning(f"The latest refresh failed ({svc.error}). Showing the previous data.")
    for note in cap.notes[:2] + res.analysis.notes[:2]:
        st.caption(f"ℹ️ {note}")


def _overview(res: Result, cfg: OciConfig) -> None:
    an, sig = res.analysis, res.signal
    tone = "up" if "ullish" in sig.sentiment else "down" if "earish" in sig.sentiment else "flat"
    c = st.columns(7)
    kpi(c[0], "NIFTY spot", f"{an.spot:,.2f}", f"ATM {an.atm:g} · step {an.step:g}")
    kpi(c[1], "Market sentiment", sig.sentiment, f"Bull {sig.bull_score:.0f} vs bear {sig.bear_score:.0f}", cls=tone)
    kpi(c[2], "PCR (OI)", _num(an.pcr_oi), (f"Δ {an.d_pcr:+.3f} · " if an.d_pcr is not None else "") + pcr_reading(an.pcr_oi, cfg.analysis).split(":")[0])
    kpi(c[3], "Bullish score", f"{sig.bull_score:.0f}", "0-100", cls="up", bar=sig.bull_score)
    kpi(c[4], "Bearish score", f"{sig.bear_score:.0f}", "0-100", cls="down", bar=sig.bear_score)
    s, r = an.support, an.resistance
    kpi(c[5], "Nearest support", f"{s.strike:,.0f}" if s else "n/a", f"{s.distance:,.0f} pts below · OI {s.oi:,.0f}" if s else "no level found", cls="up")
    kpi(c[6], "Nearest resistance", f"{r.strike:,.0f}" if r else "n/a", f"{r.distance:,.0f} pts above · OI {r.oi:,.0f}" if r else "no level found", cls="down")
    c = st.columns(5)
    kpi(c[0], "Max pain", f"{an.max_pain:,.0f}" if an.max_pain else "n/a", "strike where option writers lose least")
    kpi(c[1], "Call wall / put wall", f"{_num(an.call_wall, ',.0f')} / {_num(an.put_wall, ',.0f')}", "largest OI over the whole chain")
    kpi(c[2], "ATM IV", _num(an.iv["atm_iv"], ".1f", "%"), an.iv["reading"][:70])
    kpi(c[3], "Call flow", an.side_flow["ce"]["label"], _num(an.side_flow["ce"]["oi_chg"], "+,.0f") + " contracts (band)")
    kpi(c[4], "Put flow", an.side_flow["pe"]["label"], _num(an.side_flow["pe"]["oi_chg"], "+,.0f") + " contracts (band)")


# ============================================================================= D. signal card
def _signal_card(svc: OciService, res: Result, cfg: OciConfig) -> None:
    sig, plan, ch_ = res.signal, res.signal.plan, res.signal.strike
    up, dn = sig.action == BUY_CALL, sig.action == BUY_PUT
    tone = "up" if up else "down" if dn else "wait"
    when = f"{sig.generated_at:%d %b %H:%M:%S}"
    if plan and ch_:
        sub = (f"NIFTY {ch_.strike:g} {ch_.kind} ({ch_.moneyness}) · expiry {sig.expiry:%d %b} · premium ₹{ch_.ltp:,.2f}"
               f"{'' if ch_.spread_pct is None else f' · spread {ch_.spread_pct:.1f}%'}")
        grid = [("Strike", f"{ch_.strike:g} {ch_.kind}", ch_.moneyness, ""), ("Premium (LTP)", f"₹{ch_.ltp:,.2f}", f"bid {_num(ch_.bid)} / ask {_num(ch_.ask)}", ""),
                ("Suggested entry", f"₹{plan.entry:,.2f}", "market order at the ask", ""), ("Stop loss", f"₹{plan.sl:,.2f}", f"-₹{plan.risk_per_unit:,.2f} per unit", "down"),
                ("Target 1", f"₹{plan.t1:,.2f}", f"+₹{plan.t1 - plan.entry:,.2f}", "up"), ("Target 2", f"₹{plan.t2:,.2f}", f"+₹{plan.t2 - plan.entry:,.2f}", "up"),
                ("Risk / reward", f"1 : {plan.rr_t1:.1f} / 1 : {plan.rr_t2:.1f}", f"to level 1 : {plan.rr_effective:.2f}", ""),
                ("Quantity", f"{plan.lots} lot{'s' if plan.lots > 1 else ''}", f"{plan.qty} units · max loss {_inr(plan.max_loss)}", "")]
    else:
        sub = sig.blockers[0] if sig.blockers else "Conditions are not met"
        grid = None
    chips = pill(sig.sentiment, "up" if "ullish" in sig.sentiment else "down" if "earish" in sig.sentiment else "flat") + (pill(f"{sig.strength} setup", "acc") if sig.direction else "") \
        + pill(f"{sig.confirmations}/{len(COMPONENTS)} indicator groups confirm", "flat") + (pill("NEW SIGNAL", "up") if res.is_new else "") \
        + (pill("conflicts: " + ", ".join(sig.conflicts), "warn") if sig.conflicts else "")
    if not sig.direction:                                   # a confidence number on a NO TRADE card would read as an endorsement
        chips += pill(f"Leaning {'CALL' if sig.bull_score >= sig.bear_score else 'PUT'} ({max(sig.bull_score, sig.bear_score):.0f} vs {min(sig.bull_score, sig.bear_score):.0f})", "flat")
    md(signal_card_html(tone, f"Option Chain Intelligence · generated {when}", sig.action, "", sub, sig.confidence if sig.direction else None,
                        "Confidence (rule-based)", ((cfg.signal.min_confidence, "min"),), grid, chips))
    if res.note:
        st.caption(f"ℹ️ {res.note}")
    items = sig.reasons if sig.direction else sig.blockers
    if items:
        head = "Why this signal was generated" if sig.direction else "Why there is no trade"
        md(f'<div class="oci-why"><b>{head}</b><ul>{"".join(f"<li>{esc(x)}</li>" for x in items)}</ul></div>')
    if plan:
        if st.button("📝 Paper-trade this signal", key="oci_paper_btn", disabled=bool(res.block),
                     help="Simulated order at the current ask plus slippage. No real order is ever sent."):
            st.session_state["oci_msg"] = svc.paper_enter(res)
    if msg := st.session_state.get("oci_msg"):
        (st.success if msg.startswith("Bought") else st.warning)(msg)
    st.caption("Scores and confidence are rule-based setup strengths, not probabilities. Educational tool, not investment advice; options can lose their whole premium.")


# ============================================================================= B. option chain table
def _chain_table(res: Result, cfg: OciConfig) -> None:
    an = res.analysis
    t = an.table
    c = st.columns([1, 1, 2])
    quotes = c[0].checkbox("Show bid / ask / quantities", False, key="oci_quotes")
    only_band = c[1].checkbox("Only strikes in the analysis band", False, key="oci_only_band")
    c[2].caption("Rows: green = support level, red = resistance level, amber = ATM. ΔOI cells: green = bullish reading, red = bearish "
                 "(call writing, put buying, call short-covering...). 'n/a' = the data source does not provide it.")
    t = t[t["in_band"]] if only_band else t
    cols_ce, cols_pe = {}, {}
    for side, name, target in (("ce", "CE", cols_ce), ("pe", "PE", cols_pe)):
        target.update({f"{name} Class": t[f"{side}_class"], f"{name} OI": t[f"{side}_oi"], f"{name} ΔOI": t[f"{side}_oi_chg"],
                       f"{name} ΔOI %": t[f"{side}_oi_chg_pct"], f"{name} Vol": t[f"{side}_vol"], f"{name} IV": t[f"{side}_iv"]})
        if quotes:
            target.update({f"{name} Bid qty": t[f"{side}_bid_qty"], f"{name} Bid": t[f"{side}_bid"], f"{name} Ask": t[f"{side}_ask"],
                           f"{name} Ask qty": t[f"{side}_ask_qty"]})
        target[f"{name} LTP"] = t[f"{side}_ltp"]
    zone = ["ATM" if k == an.atm else "S" if lv == "support" else "R" if lv == "resistance" else "" for k, lv in zip(t.index, t["level"])]
    view = pd.DataFrame({"Zone": zone, **{k: v.to_numpy() for k, v in cols_ce.items()}, "Strike": t.index.to_numpy(),
                         **{k: v.to_numpy() for k, v in reversed(list(cols_pe.items()))}})

    def paint(frame: pd.DataFrame) -> pd.DataFrame:
        css = pd.DataFrame("", index=frame.index, columns=frame.columns)
        for i, (k, lv) in enumerate(zip(t.index, t["level"])):
            tint = "rgba(245,185,66,.25)" if k == an.atm else "rgba(34,197,94,.20)" if lv == "support" else "rgba(239,68,68,.20)" if lv == "resistance" else ""
            if tint:
                for col in ("Zone", "Strike"):
                    css.at[i, col] = f"background-color:{tint};font-weight:700"
            if lv:
                css.at[i, "PE OI" if lv == "support" else "CE OI"] = f"background-color:{'rgba(34,197,94,.20)' if lv == 'support' else 'rgba(239,68,68,.20)'}"
            for side, name in (("ce", "CE"), ("pe", "PE")):
                w = FLOW_WEIGHT[side].get(t.at[k, f"{side}_class"], 0.0)
                if w:
                    shade = f"rgba({'34,197,94' if w > 0 else '239,68,68'},{0.15 + 0.35 * abs(w):.2f})"
                    css.at[i, f"{name} ΔOI"] = f"background-color:{shade}"
                    css.at[i, f"{name} Class"] = f"background-color:{shade}"
                if t.at[k, f"{side}_vol_spike"]:
                    css.at[i, f"{name} Vol"] = "font-weight:800;text-decoration:underline"
        return css

    fmt = {c: "{:,.0f}" for c in view.columns if c.endswith(("OI", "Vol", "ΔOI", "qty"))} | {c: "{:+,.1f}%" for c in view.columns if c.endswith("ΔOI %")} | \
          {c: "{:.1f}" for c in view.columns if c.endswith("IV")} | {c: "{:,.2f}" for c in view.columns if c.endswith(("LTP", "Bid", "Ask"))} | {"Strike": "{:g}"}
    fmt["CE ΔOI"] = fmt["PE ΔOI"] = "{:+,.0f}"
    st.dataframe(view.style.apply(paint, axis=None).format(fmt, na_rep="n/a"), hide_index=True, width="stretch", height=560)
    st.caption(f"{len(view)} strikes · underlined volume = spike (≥ {cfg.analysis.volume_spike_mult:g}× the band average) · "
               f"ΔOI is the change since the previous close, as reported by the source.")


# ============================================================================= C. charts
def _charts(svc: OciService, res: Result, cfg: OciConfig) -> None:
    an = res.analysis
    each = st.slider("Strikes shown each side of ATM", 4, 30, 12, 1, key="oci_each")
    a, b = st.columns(2)
    with a:
        st.markdown("##### Call OI vs Put OI")
        plot(ch.oi_chart(an, each))
    with b:
        st.markdown("##### Change in OI")
        plot(ch.oi_change_chart(an, each))
    a, b = st.columns(2)
    with a:
        st.markdown("##### PCR trend (today)")
        plot(ch.pcr_chart(svc.today_history(), cfg.analysis))
    with b:
        st.markdown("##### Support and resistance levels")
        plot(ch.levels_chart(an))
    st.markdown("##### NIFTY with OI support / resistance")
    plot(ch.spot_chart(res.tech.candles if res.tech else None, an))


# ============================================================================= D. signal details
def _details(res: Result, cfg: OciConfig) -> None:
    sig, an = res.signal, res.analysis
    st.markdown("##### How the scores were built")
    rows = [{"Indicator group": c.label, "Weight %": c.weight * 100, "Bullish": c.bull, "Bearish": c.bear, "Reading": c.detail} for c in sig.components]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                 column_config={"Weight %": st.column_config.NumberColumn(format="%.0f"), "Bullish": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.0f"),
                                "Bearish": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.0f")})
    st.caption("Each group scores both sides 0-100 (50/50 = neutral); the weighted sums are the bullish and bearish scores. "
               "A group with no data is left out and the rest re-weighted.")
    a, b = st.columns(2)
    for col, kind, title in ((a, "CE", "CALL conditions"), (b, "PE", "PUT conditions")):
        with col:
            st.markdown(f"##### {title}")
            lines = "".join(f'<div class="{"ok" if c.passed else "no" if c.passed is False else "na"}">{"✓" if c.passed else "✗" if c.passed is False else "–"}</div>'
                            f'<div>{esc(c.name)}<br><small>{esc(c.detail)}</small></div>' for c in sig.conditions[kind])
            md(f'<div class="oci-chk">{lines}</div>')
    st.markdown("##### Strike selection")
    if sig.strike:
        s = sig.strike
        st.write(f"**NIFTY {s.strike:g} {s.kind}** ({s.moneyness}) · score {s.score:.0f}/100 · delta {s.delta:.2f} · IV {_num(s.iv, '.1f', '%')} · "
                 f"OI {s.oi:,} · volume {s.volume:,} · spread {_num(s.spread_pct, '.2f', '%')} · one lot costs {_inr(s.lot_cost)}")
    else:
        st.write("No strike was selected (a signal is needed first, or no strike passed the filters).")
    if sig.rejected_strikes:
        st.dataframe(pd.DataFrame([{"Strike": k, "Rejected because": m} for k, m in sig.rejected_strikes]), hide_index=True, width="stretch")
    a, b = st.columns(2)
    with a:
        st.markdown("##### IV analysis")
        st.write(an.iv["reading"])
        st.caption(f"ATM IV {_num(an.iv['atm_iv'], '.1f', '%')} · put-call IV skew {_num(an.iv['skew'], '+.1f')} · change {_num(an.iv['change'], '+.2f')}")
    with b:
        st.markdown("##### Volume analysis")
        v = an.volume
        st.write(f"{v['reading']} (put/call volume {_num(v['ratio'])}).")
        st.caption("Busiest strikes: " + (", ".join(f"{k:g} ({n:,})" for k, n in v["top"]) or "n/a") + (" · spikes: " + ", ".join(f"{k:g} {s}" for k, s in v["spikes"]) if v["spikes"] else ""))
    st.markdown("##### Support and resistance levels")
    st.dataframe(pd.DataFrame([{"Kind": lv.kind.title(), "Strike": lv.strike, "OI": lv.oi, "Day ΔOI": lv.oi_chg, "Strength %": lv.strength * 100, "Points from spot": lv.distance}
                               for lv in sorted(an.levels, key=lambda x: -x.strike)]), hide_index=True, width="stretch",
                 column_config={"Strength %": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.0f")})


# ============================================================================= paper trading
def _paper(svc: OciService, cfg: OciConfig) -> None:
    tr = svc.trader
    snap = tr.broker.funds()
    c = st.columns(5)
    kpi(c[0], "Paper cash", _inr(snap.available), "simulated account")
    kpi(c[1], "Realised today", _inr(tr.day.realized, True), f"{tr.day.trades} / {cfg.risk.max_trades_per_day} trades", cls="up" if tr.day.realized > 0 else "down" if tr.day.realized < 0 else "")
    kpi(c[2], "Open P&L", _inr(tr.unrealized(), True), "marked at the bid", cls="up" if tr.unrealized() > 0 else "down" if tr.unrealized() < 0 else "")
    kpi(c[3], "Open exposure", _inr(tr.open_exposure()), f"limit {_inr(cfg.risk.capital * cfg.risk.max_exposure_pct / 100)}")
    kpi(c[4], "Daily loss limit", _inr(cfg.risk.capital * cfg.risk.max_daily_loss_pct / 100), "trading stops when reached")
    auto = st.toggle("Open paper trades automatically on new signals", key="oci_auto_paper", help="Simulated only. Takes effect from the next refresh.")
    if auto and not cfg.auto_paper:
        st.caption("Auto paper-trading starts with the next refresh.")
    pos = pd.DataFrame([{"Opened": p.opened_at, "Contract": p.symbol, "Status": p.status, "Qty": p.qty, "Entry": p.entry, "SL": p.sl, "T1": p.t1, "T2": p.t2,
                         "Last": p.last_price, "Exit": p.exit_price, "Reason": p.exit_reason, "Net P&L ₹": p.pnl if p.status == "CLOSED" else (p.last_price - p.entry) * p.qty + p.pnl}
                        for p in reversed(tr.positions)])
    if len(pos):
        st.dataframe(pos, hide_index=True, width="stretch")
    else:
        st.info("No paper trades yet. Use 'Paper-trade this signal' on a live signal, or switch on automatic paper trading.")
    a, b, _ = st.columns([1, 1, 3])
    if a.button("Square off all", key="oci_sq", disabled=not tr.open_positions()):
        st.session_state["oci_msg"] = f"Closed {tr.square_off_all()} position(s)"
    if b.button("Reset paper account", key="oci_reset"):
        tr.reset_paper_account(cfg.risk.capital)
        st.session_state["oci_msg"] = "Paper account reset"
    with st.expander("Activity log"):
        for e in list(tr.events)[-40:][::-1]:
            st.text(f"{e['t']}  {e['level'].upper():5} {e['msg']}")
    st.markdown("##### Signal history")
    sigs = svc.store.signals(30)
    if sigs:
        st.dataframe(pd.DataFrame([{"Time": s["ts"], "Signal": s["action"], "Strike": s.get("strike"), "Entry": s.get("entry"), "SL": s.get("sl"), "T1": s.get("t1"),
                                    "T2": s.get("t2"), "Confidence": s.get("confidence"), "Spot": s.get("spot")} for s in sigs]), hide_index=True, width="stretch")
    else:
        st.caption("No signal has been issued yet.")


# ============================================================================= history, ML, backtest
@st.cache_data(ttl=120, show_spinner=False)
def _saved_models(horizons: tuple, trained_stamp: str) -> dict:
    return load_models(horizons)


@st.cache_data(ttl=60, show_spinner=False)
def _latest_features(_store, last_snapshot: str, band: int):
    """Feature row of the newest snapshot; recomputed only when a new snapshot has been stored."""
    return latest_features(_store, datetime.fromisoformat(last_snapshot), band)


def _ml(svc: OciService, cfg: OciConfig, app_cfg: AppConfig) -> None:
    ss, ml = st.session_state, cfg.ml
    stats = svc.store.stats()
    c = st.columns(4)
    kpi(c[0], "Snapshots stored", f"{stats['snapshots']:,}", f"need {ml.min_snapshots:,} to train")
    kpi(c[1], "Trading days", str(stats["days"]), "of recorded history")
    kpi(c[2], "First snapshot", (stats["first"] or "none")[:16].replace("T", " "), "")
    kpi(c[3], "Latest snapshot", (stats["last"] or "none")[:16].replace("T", " "), "")
    st.caption("Snapshots are stored every refresh while the market is open and the data is live. Turn on 'Record in the background' above to keep recording when this page is closed. "
               "The model predicts whether NIFTY will be higher after 5 / 15 / 30 minutes, trained on the earliest part of the history and tested on the latest.")
    if st.button("🧠 Train / refresh models", key="oci_train", disabled=stats["snapshots"] < 50):
        with st.spinner("Building the dataset and training..."):
            try:
                results, data = train_all(svc.store, ml, cfg.analysis.band_strikes)
                ss["oci_ml"] = (results, data, datetime.now())
                _saved_models.clear()
            except Exception as exc:
                st.error(f"Training failed: {exc}")
    trained = ss.get("oci_ml")
    saved = _saved_models(tuple(ml.horizons_min), str(trained[2]) if trained else "")
    if not trained and saved:
        st.caption(f"Using models saved in {MODEL_DIR.name}/ (trained {max(v['trained_at'] for v in saved.values())[:16]}). Train again to refresh them or to enable backtesting.")
    rows, live = [], {}
    for h in ml.horizons_min:
        r = trained[0].get(h) if trained else None
        if r is not None:
            live[h] = (r.model, r.metrics)
        else:
            live[h] = (saved.get(h, {}).get("model"), saved.get(h, {}).get("metrics", {}))
        m = live[h][1]
        if r is not None and r.model is None:
            rows.append({"Horizon": f"{h} min", "Result": r.message or "not trained"})
        elif m.get("test"):
            rows.append({"Horizon": f"{h} min", "Model": m["model"], "Train / calib / test rows": f"{m['train']} / {m['calibration']} / {m['test']}",
                         "Accuracy": m["accuracy"], "Majority-class accuracy": m["majority_accuracy"], "AUC": m["auc"], "Brier": m["brier"],
                         "Brier (base rate)": m["brier_baseline"], "Calib. error (ECE)": m["ece"], "Probability shown?": "Yes" if m["probability_ok"] else "No"})
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.markdown("##### Latest model reading")
    fresh = bool(stats["last"]) and (svc.now() - datetime.fromisoformat(stats["last"])).total_seconds() < 900
    feats = _latest_features(svc.store, stats["last"], cfg.analysis.band_strikes) if fresh else None
    cols = st.columns(len(ml.horizons_min))
    for col, h in zip(cols, ml.horizons_min):
        model, m = live[h]
        if model is None or feats is None:
            kpi(col, f"{h} min", "n/a", "no trained model or no recent snapshot")
        elif m.get("probability_ok"):
            p = float(model.predict_up(feats)[0])
            kpi(col, f"{h} min · P(NIFTY higher)", f"{p * 100:.0f}%", f"calibrated · test error {m['ece']:.3f} · AUC {m['auc']:.2f}", cls="up" if p > 0.5 else "down")
        else:
            kpi(col, f"{h} min · P(NIFTY higher)", "Not shown", "; ".join(m.get("not_ok_reasons", ["model not reliable"]))[:90], cls="muted")
    st.caption("A probability appears only when the calibrated model was reliable on data it never saw (enough rows, low calibration error, better than the base rate, "
               "some ranking skill). Otherwise no number is shown - an uncalibrated score is not a probability.")
    usable = [h for h in ml.horizons_min if trained and trained[0][h].model is not None]
    if usable:
        h = st.selectbox("Reliability detail", usable, format_func=lambda x: f"{x} min", key="oci_rel_h")
        plot(ch.reliability_chart(trained[0][h].reliability), key="oci_rel_chart")
    _backtest(svc, cfg, app_cfg, trained)


def _backtest(svc: OciService, cfg: OciConfig, app_cfg: AppConfig, trained) -> None:
    st.markdown("##### Backtest: rules vs ML on the held-out test period")
    if not trained:
        st.info("Train the models above first. The backtest replays the stored snapshots of the test period only.")
        return
    results, data, _ = trained
    ok = [h for h in cfg.ml.horizons_min if results[h].model is not None]
    if not ok:
        st.info("No model could be trained yet (see the table above).")
        return
    h = st.selectbox("Horizon (also the maximum holding time)", ok, format_func=lambda x: f"{x} min", key="oci_bt_h")
    start = pd.Timestamp(results[h].metrics["test_from"]).to_pydatetime()
    st.caption(f"Test period: {results[h].metrics['test_from'][:16]} to {results[h].metrics['test_to'][:16]}. Orders fill {cfg.execution.entry_delay_snapshots} snapshot(s) after the "
               f"decision at the ask / bid plus {cfg.execution.slippage_points:g} point slippage, with full brokerage, STT, exchange fees, stamp duty and GST. "
               "Exits are checked on stored snapshots only.")
    if st.button("▶ Run backtest", key="oci_bt_run"):
        with st.spinner("Replaying the snapshots..."):
            try:
                st.session_state["oci_bt"] = (h, compare(svc.store, cfg, app_cfg.costs, start, h, results[h], data))
            except Exception as exc:
                st.error(f"Backtest failed: {exc}")
    bt = st.session_state.get("oci_bt")
    if not bt or bt[0] != h:
        return
    out = bt[1]
    if not out:
        st.warning("There are no snapshots in the test period.")
        return
    rows = []
    for name, r in out.items():
        m = r.metrics
        d = m.get("direction", {})
        rows.append({"Strategy": name, "Decisions": m.get("decisions"), "Trades": m.get("trades"), "Unfilled": m.get("unfilled"),
                     "Win rate": m.get("win_rate"), "Net P&L ₹": m.get("net_pnl"), "Costs ₹": m.get("costs"), "Profit factor": m.get("profit_factor"),
                     "Max drawdown ₹": m.get("max_drawdown"), "Direction hit rate": d.get("hit_rate")})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                 column_config={"Win rate": st.column_config.NumberColumn(format="percent"), "Direction hit rate": st.column_config.NumberColumn(format="percent")})
    for name, r in out.items():
        if r.note:
            st.warning(f"{name}: {r.note}")
    plot(ch.equity_chart({n: r.trades for n, r in out.items()}), key="oci_equity")
    with st.expander("Trades"):
        for name, r in out.items():
            if len(r.trades):
                st.markdown(f"**{name}**")
                st.dataframe(r.trades.drop(columns="strategy"), hide_index=True, width="stretch")
    st.caption("Few trades give noisy statistics: treat these numbers as a sanity check, not proof of an edge.")


# ============================================================================= page
_FLOW_WORDS = {"Long buildup": "buyers are adding positions", "Short buildup": "sellers (writers) are adding positions",
               "Short covering": "sellers are closing their positions (buying back)", "Long unwinding": "buyers are leaving",
               "OI buildup": "more contracts are being opened", "OI unwinding": "contracts are being closed", "Neutral": "nothing unusual",
               "n/a": "no data"}


def _simple_view(res: Result, cfg: OciConfig) -> None:
    """The whole page in plain words: what the option market is doing, and what it means for a Call or a Put."""
    an, sig = res.analysis, res.signal
    if sig.action == BUY_CALL:
        head, sub, tone = "BUY CALL (market likely to go UP)", "The option chain and the price both point up.", "up"
    elif sig.action == BUY_PUT:
        head, sub, tone = "BUY PUT (market likely to go DOWN)", "The option chain and the price both point down.", "down"
    else:
        lean = "up" if sig.bull_score >= sig.bear_score else "down"
        head, sub, tone = "WAIT - no trade now", f"The signs are not clear enough. Slight lean: {lean}. Waiting is a valid choice.", "flat"
    why = (sig.reasons if sig.direction else sig.blockers)[:3]
    color = {"up": "var(--up)", "down": "var(--dn)"}.get(tone, "var(--mut)")
    md(f'<div class="oci-why" style="border-left:6px solid {color}"><b style="font-size:1.15rem;color:{color}">{esc(head)}</b><br>{esc(sub)}'
       + (f'<ul>{"".join(f"<li>{esc(x)}</li>" for x in why)}</ul>' if why else "") + "</div>")

    s, r = an.support, an.resistance
    ce, pe = an.side_flow["ce"]["label"], an.side_flow["pe"]["label"]
    lines = [
        ("🧭 Mood", f"Option traders are **{sig.sentiment.lower()}** (bullish score {sig.bull_score:.0f}, bearish score {sig.bear_score:.0f} out of 100)."),
        ("🟢 Floor (support)", (f"Around **{s.strike:,.0f}** ({s.distance:,.0f} points below). Many traders have sold Puts there, so the market finds it hard to fall below."
                              if s else "No clear floor found right now.")),
        ("🔴 Ceiling (resistance)", (f"Around **{r.strike:,.0f}** ({r.distance:,.0f} points above). Many traders have sold Calls there, so the market finds it hard to rise above."
                                    if r else "No clear ceiling found right now.")),
        ("⚖️ Put/Call ratio (PCR)", f"**{_num(an.pcr_oi)}**. " + pcr_reading(an.pcr_oi, cfg.analysis).split(": ")[-1].capitalize()
         + ". (Above ~1.2 usually supports a rise, below ~0.8 usually supports a fall.)"),
        ("📞 Call side today", _flow_text(ce)),
        ("📉 Put side today", _flow_text(pe)),
        ("💰 Option price level (IV)", an.iv["reading"]),
    ]
    for title, text in lines:
        st.markdown(f"**{title}** - {text}")
    st.caption("Open Interest (OI) = how many option contracts are open. Rising OI with falling price = sellers adding. A signal needs both the option chain "
               "and the price chart to agree; if they disagree you will see WAIT.")


def _flow_text(label: str) -> str:
    words = _FLOW_WORDS.get(label, label).capitalize()
    return words + "." if label in ("Neutral", "n/a") else f"{words} ({label})."


def _body(svc: OciService, cfg: OciConfig, app_cfg: AppConfig, res: Result | None) -> None:
    if res is None:
        st.info("Loading the option chain..." if not svc.error else f"The option chain could not be loaded: {svc.error}")
        if svc.error and svc.client is None:
            st.caption("Connect your Groww account from the sidebar for live data.")
        return
    _status(svc, res)
    st.markdown("#### In simple words")
    _simple_view(res, cfg)
    with st.expander("📊 Detailed numbers (for advanced users)", expanded=False):
        st.markdown("#### Market overview")
        _overview(res, cfg)
        st.markdown("#### Trading signal")
        _signal_card(svc, res, cfg)
    t_chain, t_chart, t_det, t_paper, t_ml = st.tabs(["📋 Option chain", "📈 Charts", "🔎 Signal details", "🧾 Paper trading", "🤖 History & ML"])
    with t_chain:
        _chain_table(res, cfg)
    with t_chart:
        _charts(svc, res, cfg)
    with t_det:
        _details(res, cfg)
    with t_paper:
        _paper(svc, cfg)
    with t_ml:
        _ml(svc, cfg, app_cfg)


def render(ctx, auto_refresh: bool = True) -> None:
    md(_CSS)
    if ctx.market_key != "IN":
        st.info("Option Chain Intelligence is built for NIFTY 50 options. Switch the market in the sidebar to India.")
        return
    client = st.session_state.get("groww")
    app_cfg = _nifty_cfg(ctx)
    cfg = _settings(ctx, app_cfg)
    svc = get_service()
    svc.configure(client, app_cfg, ctx.pref)
    c = st.columns([1, 3])
    rec = c[0].toggle("Record in the background", value=svc.recording, key="oci_rec",
                      help="Keeps fetching and storing snapshots while the market is open even when this page is closed (as long as the app is running).")
    if rec and not svc.recording:
        svc.step(cfg, force=True)
        svc.start_recording()
    elif not rec and svc.recording:
        svc.stop_recording()
    if client is None:
        c[1].info("Not connected to Groww: the chain comes from NSE's public site (delayed). Analysis works, but signals and recording need live data - "
                  "connect Groww in the sidebar.")

    def live() -> None:
        # the auto-paper switch lives inside this fragment, so read it fresh: a fragment rerun does not rebuild `cfg`
        live_cfg = replace(cfg, auto_paper=bool(st.session_state.get("oci_auto_paper", False)))
        _body(svc, live_cfg, app_cfg, svc.step(live_cfg))
    if auto_refresh:
        st.fragment(run_every=cfg.data.refresh_seconds)(live)()
    else:
        live()
