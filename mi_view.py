"""Market Intelligence page: every factor that can move NIFTY, in one place, with the scoring and the reasons behind it.

Layout: final assessment on top (candidate + bullish / bearish scores + why), then one tab per area. Every panel shows its source,
its data timestamp and whether the data is fresh, stale or unavailable. Scores are a weighted summary of evidence, not probabilities.
"""
from datetime import date, datetime

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import mi_backtest as bt
import mi_events as events
import mi_live as live
import mi_news as news
import mi_scoring as sc
import options_chain as oc
from analysis import analyze
from backtesting import new_paper_trade
from data_provider import DataUnavailable, client_token, market_open, now_local
from mi_config import DEFAULT_MI, DEFAULT_SUB, DEFAULT_WEIGHTS, GROUP_LABEL, GROUPS, SUB_LABEL, MIConfig
from mi_data import IST, Fetched, now_ist
from risk_management import estimate_premium, position_size
from signal_charts import oi_chart
from technical_indicators import indicator_summary
from ui_components import render_metric_row, render_options_chain, signal_card_html
from ui_kit import DOWN, UP, WARN, esc, md, pill, plot
from ui_track import render_track

_STATUS_PILL = {"ok": ("FRESH", "up"), "stale": ("STALE", "warn"), "partial": ("PARTIAL", "warn"), "missing": ("UNAVAILABLE", "flat")}


# ----------------------------------------------------------------------------- small helpers
def _when(dt: datetime | None) -> str:
    return "n/a" if dt is None else f"{dt.astimezone(IST):%d %b %H:%M} IST"


def _ago(dt: datetime | None) -> str:
    if dt is None:
        return ""
    s = (now_ist() - dt).total_seconds()
    return "just now" if s < 90 else f"{s / 60:.0f} min ago" if s < 5400 else f"{s / 3600:.0f} h ago" if s < 172800 else f"{s / 86400:.0f} days ago"


def _stamp(f: Fetched, max_h: float) -> None:
    """Source + data timestamp + freshness, shown under every panel."""
    label, tone = _STATUS_PILL[f.status(max_h)]
    err = f" · {esc(f.error)}" if f.error else ""
    note = f" · {esc(f.note)}" if f.note else ""
    md(f'<div class="muted" style="font-size:.74rem;margin:.2rem 0 .6rem">{pill(label, tone)} &nbsp; Source: <b>{esc(f.source)}</b> · data as of '
       f'<b>{_when(f.asof)}</b> {esc(_ago(f.asof))}{note}{err}</div>')


def _tone(x: float | None) -> str:
    return "" if x is None else "up" if x > 0 else "down" if x < 0 else "flat"


def _style_change(df: pd.DataFrame, cols: list[str]):
    colour = lambda v: "" if pd.isna(v) else f"color:{UP};font-weight:600" if v > 0 else f"color:{DOWN};font-weight:600" if v < 0 else ""
    return df.style.map(colour, subset=cols)


def _client(cfg):
    return st.session_state.get("groww") if cfg.data.groww_enabled else None


# ----------------------------------------------------------------------------- configuration (editable in the Settings tab)
def _cfg_from_state() -> MIConfig:
    """Read the Settings-tab widgets straight from session state so edits apply on the same run."""
    ss = st.session_state
    weights = {g: float(ss.get(f"mi_w_{g}", DEFAULT_WEIGHTS[g])) for g in GROUPS}
    sub = {g: {k: float(ss.get(f"mi_s_{g}_{k}", v)) for k, v in DEFAULT_SUB[g].items()} for g in GROUPS}
    d = DEFAULT_MI
    ages = {k: float(ss.get(f"mi_age_{k}", v)) for k, v in d.max_age_hours.items()}
    return MIConfig(weights=weights, sub=sub, min_bull_score=float(ss.get("mi_min_bull", d.min_bull_score)),
                    min_net_score=float(ss.get("mi_min_net", d.min_net_score)), min_confidence=float(ss.get("mi_min_conf", d.min_confidence)),
                    min_groups_agree=int(ss.get("mi_min_agree", d.min_groups_agree)), group_lean=d.group_lean,
                    event_confidence_penalty=float(ss.get("mi_event_pen", d.event_confidence_penalty)), strong_net=d.strong_net, mild_net=d.mild_net,
                    max_age_hours=ages, bt_years=int(ss.get("mi_bt_years", d.bt_years)), bt_stop_atr=float(ss.get("mi_bt_stop", d.bt_stop_atr)),
                    bt_t1_r=float(ss.get("mi_bt_t1", d.bt_t1_r)), bt_t2_r=float(ss.get("mi_bt_t2", d.bt_t2_r)), bt_normalize=d.bt_normalize)


def _reset_settings() -> None:
    for k in [k for k in st.session_state if k.startswith("mi_") and k not in ("mi_bt",)]:
        del st.session_state[k]


# ----------------------------------------------------------------------------- cached heavy calls
@st.cache_data(ttl=45, show_spinner=False)
def _chain(cfg, token: str, day: str, _client=None):
    exps = oc.list_expiries(_client, cfg, date.fromisoformat(day))
    if not exps:
        raise DataUnavailable("no upcoming expiries")
    return oc.fetch_chain(_client, cfg, exps[0]), exps[0]


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def _history(years: int):
    return bt.load_history(years)


@st.cache_data(ttl=3600, show_spinner=False)
def _backtest(mi_cfg: MIConfig, app_cfg, years: int):
    return bt.run_backtest(_history(years), app_cfg, mi_cfg, years)


# ----------------------------------------------------------------------------- final assessment
def _final_assessment(A: sc.Assessment, cfg, mi: MIConfig, is_open: bool) -> None:
    tone = {"CE": "up", "PE": "down"}.get(A.action, "wait")
    title = {"CE": "BUY CE", "PE": "BUY PE"}.get(A.action, "NO TRADE")
    live_groups = [g for g in A.groups if g.status in ("ok", "partial")]
    lead = 1 if A.net >= 0 else -1
    agree = sum(1 for g in live_groups if g.score * lead >= mi.group_lean)
    if A.candidate:
        top = ", ".join(g.label for g in sorted((g for g in live_groups if g.points * lead > 0), key=lambda g: -abs(g.points))[:3])
        sub = (f"The evidence leans **{'bullish' if lead > 0 else 'bearish'}**: **{agree} of {len(live_groups)}** factor groups agree. Strongest support: {top}. "
               "This is a candidate to review, not an instruction.")
    else:
        sub = "**No clear, well-supported edge.** " + "; ".join(A.blockers[:3]).capitalize() + "." if A.blockers else "No clear, well-supported edge."
    win = max(A.bullish, A.bearish)
    trend_cls = "up" if "bullish" in A.trend.lower() else "down" if "bearish" in A.trend.lower() else "flat"
    vol_cls = {"Low": "flat", "Normal": "flat", "Elevated": "warn", "High": "down"}.get(A.volatility, "flat")
    grid = [("Bullish score", f"{A.bullish:.0f}", "out of 100", "up"), ("Bearish score", f"{A.bearish:.0f}", "out of 100", "down"),
            ("Market trend", A.trend, f"net {A.net:+.0f} points", trend_cls), ("Volatility", A.volatility, "see India VIX below", vol_cls),
            ("Setup confidence", f"{A.confidence:.0f}", "data coverage x agreement", "")]
    chips = (pill(f"Data coverage {A.coverage * 100:.0f}%", "up" if A.coverage >= 0.85 else "warn") + pill("Market open" if is_open else "Market closed: bias for the next session", "up" if is_open else "flat")
             + pill("Paper trading only", "acc") + pill("Scores are not win probabilities", "flat"))
    md(signal_card_html(tone, "Market Overview · final assessment", title, "candidate" if A.candidate else "", sub, win, "winning-side score",
                        ((mi.min_bull_score, "needed"),), grid, chips))
    if A.event_note:
        st.warning(A.event_note)

    l, r = st.columns(2, gap="medium")
    row = lambda txt, cls: f'<div class="cf {cls}"><i>{"+" if cls == "y" else "-" if cls == "n" else "!"}</i><span>{esc(txt)}</span></div>'
    pro = "".join(row(t, "y") for t in A.reasons_for) or '<div class="cf s"><i>–</i><span>Nothing supports the leading side yet.</span></div>'
    con = "".join(row(t, "n") for t in A.reasons_against) or '<div class="cf s"><i>–</i><span>Nothing argues strongly against it.</span></div>'
    side = "bullish" if lead > 0 else "bearish"
    with l:
        md(f'<div class="panel"><div class="ph2"><span>Evidence for the {side} lean</span></div>{pro}</div>')
    with r:
        md(f'<div class="panel"><div class="ph2"><span>Evidence against, and what is holding it back</span></div>{con}'
           + "".join(row(b, "n") for b in A.blockers) + "</div>")
    if A.gaps:
        with st.expander(f"Data gaps ({len(A.gaps)}) - scored neutral and lowering confidence"):
            for g in A.gaps:
                st.markdown(f"- {g}")


def _practice(A: sc.Assessment, parts, cfg, mi: MIConfig, store, interval: str) -> None:
    """Paper trade only for a Market Intelligence candidate (see `practice_widget`)."""
    ind, nd = parts["india"], parts["nifty_daily"]
    if A.candidate and ind.ok and nd.ok:
        practice_widget(A.action, ind.data.nifty.last, nd.data, cfg, mi, store, interval, "mi")


def practice_widget(action: str, price: float, daily: pd.DataFrame, cfg, mi: MIConfig, store, interval: str, key: str) -> None:
    """Paper trade only: builds a plan WITH a stop-loss from the daily ATR and journals it. No order is ever sent."""
    with st.expander("Practice this call (paper trade - no real order is placed)"):
        h = daily
        atr = float(pd.concat([h["High"] - h["Low"], (h["High"] - h["Close"].shift()).abs(), (h["Low"] - h["Close"].shift()).abs()], axis=1).max(axis=1).rolling(14).mean().iloc[-1])
        plan = bt.make_plan(action, price, atr, mi)
        if plan is None:
            st.info("A trade plan could not be built (ATR unavailable).")
            return
        prem = estimate_premium(plan.entry, cfg.risk)
        size = position_size(cfg.risk, plan.risk_pts, prem)
        cur = cfg.data.currency
        render_metric_row([("Entry", f"{plan.entry:,.2f}", "last official close", ""), ("Stop-loss", f"{plan.stop:,.2f}", f"{plan.risk_pts:,.0f} pts (1 daily ATR)", "down"),
                           ("Target 1", f"{plan.t1:,.2f}", f"+{abs(plan.t1 - plan.entry):,.0f} pts", "up"), ("Target 2", f"{plan.t2:,.2f}", f"+{abs(plan.t2 - plan.entry):,.0f} pts", "up"),
                           ("Size", f"{size.lots} lot(s)", f"max loss ≈ {cur}{size.est_risk:,.0f}", "")])
        st.caption("Stops and targets here are sized for a one-day hold (daily ATR), so they are much wider than the Live Signal page's intraday plan. "
                   "The option premium is estimated, not quoted.")
        if st.button("Save as a paper trade", key=f"{key}_paper", disabled=size.lots < 1, type="primary"):
            store.upsert_trade(new_paper_trade(plan.direction, plan, size.lots, prem, interval, now_local(cfg.data), now_local(cfg.data)))
            st.success("Saved. Follow it under Practice Trading. Nothing was sent to a broker.")


# ----------------------------------------------------------------------------- tabs
def _tab_breakdown(A: sc.Assessment, mi: MIConfig) -> None:
    st.markdown("##### How each factor group contributes")
    st.caption("Points = the group's weight times its score, as a share of 100. Green pushes the bullish side, red the bearish side. "
               "Correlated indicators are folded into ONE group score so the same information is not counted twice.")
    gs = sorted(A.groups, key=lambda g: g.points)
    fig = go.Figure(go.Bar(y=[g.label for g in gs], x=[g.points for g in gs], orientation="h", marker_color=[UP if g.points >= 0 else DOWN for g in gs],
                           text=[f"{g.points:+.1f}" for g in gs], textposition="outside", cliponaxis=False,
                           hovertemplate="%{y}: %{x:+.1f} pts<extra></extra>"))
    fig.add_vline(x=0, line_color="#3a455c")
    fig.update_layout(height=60 + 38 * len(gs), margin=dict(l=10, r=40, t=10, b=10), xaxis_title="Contribution to (bullish - bearish), points")
    plot(fig, key="mi_breakdown")
    rows = [{"Group": g.label, "Weight": g.weight, "Score (-1 to +1)": g.score, "Points": g.points, "Data coverage %": g.coverage * 100, "Status": _STATUS_PILL[g.status][0]}
            for g in A.groups]
    st.dataframe(_style_change(pd.DataFrame(rows), ["Score (-1 to +1)", "Points"]).format({"Weight": "{:.0f}", "Score (-1 to +1)": "{:+.2f}", "Points": "{:+.1f}", "Data coverage %": "{:.0f}"}),
                 hide_index=True, width="stretch")
    for g in A.groups:
        with st.expander(f"{g.label} - score {g.score:+.2f} ({g.points:+.1f} pts)"):
            data = [{"Reading": r.label, "Score": r.score, "Weight in group": mi.sub.get(g.group, {}).get(r.sub, 0.0), "Status": _STATUS_PILL.get(r.prov.status, ("", ""))[0],
                     "What it says": r.detail, "Source": r.prov.source, "Data as of": _when(r.prov.asof)} for r in g.readings]
            st.dataframe(pd.DataFrame(data), hide_index=True, width="stretch")


def _quote_rows(qs: list) -> pd.DataFrame:
    return pd.DataFrame([{"Index": q.label, "Last": q.price, "Change %": q.change_pct, "Data as of": _when(q.asof), "Age": _ago(q.asof),
                          "Status": "FRESH" if q.fresh(96) else ("STALE" if q.ok else "UNAVAILABLE")} for q in qs])


def _tab_global(parts, mi: MIConfig) -> None:
    g, gift = parts["global"], parts["gift"]
    st.markdown("##### Global market dashboard")
    cards = []
    if gift.ok:
        d = gift.data
        cards.append(("GIFT Nifty", f"{d.price:,.0f}", f"{d.change_pct:+.2f}% today · {d.gap_pct:+.2f}% vs Nifty close" if d.gap_pct is not None else f"{d.change_pct:+.2f}%", _tone(d.gap_pct)))
    else:
        cards.append(("GIFT Nifty", "n/a", gift.error[:60], "flat"))
    if g.ok:
        for grp, name in (("us", "US cash markets"), ("us_futures", "US futures"), ("europe", "Europe"), ("asia", "Asia")):
            v = live._avg([q for q in g.data if q.group == grp and q.fresh(mi.max_age_hours["quotes"])])
            cards.append((name, "n/a" if v is None else f"{v:+.2f}%", "average of the indices below", _tone(v)))
    render_metric_row(cards[:5])
    _stamp(gift, mi.max_age_hours["gift"])
    if not g.ok:
        st.error(f"Global index data unavailable: {g.error}")
        return
    names = {"us": "United States", "us_futures": "US index futures", "europe": "Europe", "asia": "Asia-Pacific"}
    cols = st.columns(2, gap="medium")
    for i, grp in enumerate(names):
        with cols[i % 2]:
            st.markdown(f"**{names[grp]}**")
            df = _quote_rows([q for q in g.data if q.group == grp])
            st.dataframe(_style_change(df, ["Change %"]).format({"Last": "{:,.2f}", "Change %": "{:+.2f}"}, na_rep="n/a"), hide_index=True, width="stretch")
    _stamp(g, mi.max_age_hours["quotes"])
    st.caption("GIFT Nifty is the best single read of how India may open. When US cash markets are closed, their futures carry the after-hours move, so the scoring "
               "uses futures for 'US' when they are fresh (it never counts both).")


def _tab_india(parts, mi: MIConfig) -> None:
    ind, nd = parts["india"], parts["nifty_daily"]
    if not ind.ok:
        st.error(f"Indian market data unavailable: {ind.error}")
        return
    s = ind.data
    v = s.vix
    cards = [("NIFTY 50", f"{s.nifty.last:,.2f}", f"{s.nifty.change_pct:+.2f}% · prev close {s.nifty.prev_close:,.2f}", _tone(s.nifty.change_pct))]
    if s.banknifty:
        cards.append(("BANK NIFTY", f"{s.banknifty.last:,.2f}", f"{s.banknifty.change_pct:+.2f}%", _tone(s.banknifty.change_pct)))
    if v:
        cards.append(("INDIA VIX", f"{v.last:.2f}", f"{v.change_pct:+.2f}% · implied daily move ±{v.last / 252 ** 0.5:.2f}%", "down" if v.change_pct > 0 else "up"))
    if s.nifty.advances is not None:
        cards.append(("NIFTY 50 BREADTH", f"{s.nifty.advances} up / {s.nifty.declines} down", "advances vs declines", "up" if s.nifty.advances > s.nifty.declines else "down"))
    render_metric_row(cards)
    _stamp(ind, mi.max_age_hours["quotes"])

    a, b = st.columns(2, gap="medium")
    with a:
        st.markdown("##### Previous day high / low")
        if nd.ok and len(nd.data) >= 2:
            pdv = live.previous_day(nd.data)
            last, prev = pdv["last"], pdv["prev"]
            df = pd.DataFrame({"": ["Latest session", "Previous session"], "Date": [f"{pdv['last_date']:%d %b}", f"{pdv['prev_date']:%d %b}"],
                               "Open": [last["Open"], prev["Open"]], "High": [last["High"], prev["High"]], "Low": [last["Low"], prev["Low"]], "Close": [last["Close"], prev["Close"]]})
            st.dataframe(df.style.format({c: "{:,.2f}" for c in ("Open", "High", "Low", "Close")}), hide_index=True, width="stretch")
            px = s.nifty.last
            where = ("above the previous day's high (breakout)" if px > prev["High"] else "below the previous day's low (breakdown)" if px < prev["Low"]
                     else f"inside the previous day's range, {(px - prev['Low']) / (prev['High'] - prev['Low']) * 100:.0f}% of the way up")
            md(f'<div class="callout c-acc">NIFTY at {px:,.2f} is <b>{where}</b>.</div>')
            _stamp(nd, mi.max_age_hours["quotes"])
        else:
            st.info("Daily candles unavailable.")
    with b:
        st.markdown("##### Sector performance (today / last session)")
        secs = sorted(s.sectors, key=lambda x: x.change_pct)
        fig = go.Figure(go.Bar(y=[x.name.replace("NIFTY ", "").title() for x in secs], x=[x.change_pct for x in secs], orientation="h",
                               marker_color=[UP if x.change_pct >= 0 else DOWN for x in secs], text=[f"{x.change_pct:+.2f}%" for x in secs], textposition="outside",
                               cliponaxis=False, hovertemplate="%{y}: %{x:+.2f}%<extra></extra>"))
        fig.update_layout(height=60 + 26 * len(secs), margin=dict(l=10, r=40, t=10, b=10), xaxis_title="Change %")
        plot(fig, key="mi_sectors")


def _tab_institutions(parts, mi: MIConfig) -> None:
    fii, pos = parts["fii"], parts["fii_pos"]
    st.markdown("##### FII / DII cash-market activity")
    if fii.ok:
        df = fii.data
        last = df.iloc[-1]
        render_metric_row([(f"FII / FPI net ({df.index[-1]:%d %b})", f"Rs {last['fii_net']:+,.0f} cr", f"bought {last['fii_buy']:,.0f} · sold {last['fii_sell']:,.0f}", _tone(last["fii_net"])),
                           (f"DII net ({df.index[-1]:%d %b})", f"Rs {last['dii_net']:+,.0f} cr", f"bought {last['dii_buy']:,.0f} · sold {last['dii_sell']:,.0f}", _tone(last["dii_net"])),
                           ("Combined net", f"Rs {last['fii_net'] + last['dii_net']:+,.0f} cr", "FII + DII", _tone(last["fii_net"] + last["dii_net"])),
                           ("5-day FII net", f"Rs {df['fii_net'].tail(5).sum():+,.0f} cr" if len(df) >= 2 else "n/a", f"over {min(len(df), 5)} day(s) on record", _tone(df["fii_net"].tail(5).sum()))])
        fig = go.Figure([go.Bar(x=df.index, y=df["fii_net"], name="FII / FPI", marker_color="#3b82f6"), go.Bar(x=df.index, y=df["dii_net"], name="DII", marker_color="#a78bfa")])
        fig.update_layout(barmode="group", height=260, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="Net, Rs crore", legend=dict(orientation="h", y=1.1))
        fig.update_xaxes(type="category", tickformat="%d %b")
        plot(fig, key="mi_flows")
        _stamp(fii, mi.max_age_hours["institutional"])
        st.caption("NSE publishes provisional figures for one day at a time, so this app keeps each day it sees and the trend builds up as you use it.")
    else:
        st.error(f"FII/DII data unavailable: {fii.error}")
    st.markdown("##### FII index-futures positioning")
    if pos.ok:
        p = pos.data
        l = p.iloc[-1]
        render_metric_row([("FII long contracts", f"{l['fut_long']:,.0f}", "index futures", ""), ("FII short contracts", f"{l['fut_short']:,.0f}", "index futures", ""),
                           ("Net position", f"{l['net']:+,.0f}", f"{'change over ' + str(len(p) - 1) + ' sessions: ' + format(l['net'] - p['net'].iloc[0], '+,.0f') if len(p) > 1 else ''}", _tone(l["net"] - p["net"].iloc[0] if len(p) > 1 else l["net"])),
                           ("Long share", f"{l['long_pct']:.1f}%", "of long + short", "up" if l["long_pct"] > 50 else "down")])
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=p.index, y=p["net"], mode="lines+markers", name="Net position", line=dict(color="#3b82f6", width=2)))
        fig.add_trace(go.Scatter(x=p.index, y=p["long_pct"], mode="lines+markers", name="Long share %", yaxis="y2", line=dict(color=WARN, width=2, dash="dot")))
        fig.update_layout(height=260, margin=dict(l=10, r=10, t=10, b=10), yaxis=dict(title="Net contracts"), yaxis2=dict(title="Long share %", overlaying="y", side="right", showgrid=False),
                          legend=dict(orientation="h", y=1.1))
        fig.update_xaxes(type="category", tickformat="%d %b")
        plot(fig, key="mi_futpos")
        _stamp(pos, mi.max_age_hours["institutional"])
        st.caption("FII hold a structural net short in index futures (often as a hedge against their cash holdings), so the TREND in the net position and long share "
                   "matters more than the absolute level.")
    else:
        st.error(f"FII futures positioning unavailable: {pos.error}")


def _tab_options(cfg, snap, snap_err: str, mi: MIConfig) -> None:
    if snap is None:
        st.error(f"Options chain unavailable: {snap_err}")
        return
    f = live.chain_features(snap)
    render_metric_row([("PCR (OI)", f"{f['pcr']:.2f}" if f["pcr"] else "n/a", oc.pcr_reading(f["pcr"]), "up" if (f["pcr"] or 1) >= 1.3 else "down" if (f["pcr"] or 1) <= 0.7 else "flat"),
                       ("PCR (volume)", f"{f['pcr_vol']:.2f}" if f["pcr_vol"] else "n/a", "puts traded / calls traded", ""),
                       ("Max pain", f"{f['max_pain']:,.0f}" if f["max_pain"] else "n/a", "strike where option buyers lose most", ""),
                       ("Call wall", f"{f['call_wall']:,.0f}" if f["call_wall"] else "n/a", "most call OI · resistance", "down"),
                       ("Put wall", f"{f['put_wall']:,.0f}" if f["put_wall"] else "n/a", "most put OI · support", "up")])
    d_put, d_call = f["d_put"], f["d_call"]
    render_metric_row([("ATM strike", f"{snap.atm:,.0f}", f"spot {snap.spot:,.2f}", ""), ("ATM implied volatility", f"{f['atm_iv']:.1f}%" if f["atm_iv"] else "n/a", "average of call and put", ""),
                       ("Put OI change (near ATM)", "n/a" if d_put is None else f"{d_put:+,.0f}", "contracts added today (put writing = support)", _tone(d_put)),
                       ("Call OI change (near ATM)", "n/a" if d_call is None else f"{d_call:+,.0f}", "contracts added today (call writing = resistance)", "down" if (d_call or 0) > 0 else "up" if (d_call or 0) < 0 else ""),
                       ("Expiry", f"{snap.expiry:%d %b %Y}", f"{snap.source} · strike step {snap.step:g}", "")])
    md(f'<div class="muted" style="font-size:.74rem;margin:.2rem 0 .6rem">{pill("DELAYED" if snap.delayed else "LIVE", "warn" if snap.delayed else "up")} &nbsp; Source: <b>{esc(snap.source)} option chain</b> · '
       f'data as of <b>{_when(live._chain_asof(snap))}</b> {esc(_ago(live._chain_asof(snap)))}</div>')
    for pr in snap.problems:
        st.warning(f"Data check failed: {pr}")
    for n in snap.notes:
        st.caption(f"ℹ️ {n}")
    width = st.slider("Strikes shown each side of ATM", 4, 15, 8, key="mi_oc_width")
    render_options_chain(snap, cfg, width)
    plot(oi_chart(snap), key="mi_oi")


def _tab_economy(parts, mi: MIConfig, cfg) -> None:
    mac, us, inm, cal, nf = parts["macro"], parts["us_macro"], parts["india_macro"], parts["calendar"], parts["next_fomc"]
    st.markdown("##### Currency, crude and yields (scored)")
    if mac.ok:
        render_metric_row([(i.label, i.text, i.sub, {"fx": "", "crude": "", "dollar": "", "yield": "", "gold": ""}.get(i.kind, "")) for i in mac.data["items"]][:6])
        _stamp(mac, mi.max_age_hours["quotes"])
    else:
        st.error(f"Market macro data unavailable: {mac.error}")
    st.markdown("##### Policy rates, inflation, growth and jobs (context, not scored)")
    rows = []
    for f in (us, inm):
        if f.ok:
            for i in f.data:
                rows.append({"Indicator": i.label, "Value": i.text if i.ok else "unavailable", "Period": i.sub, "Data as of": _when(i.asof) if i.ok else "n/a",
                             "Age": _ago(i.asof) if i.ok else "", "Status": ("STALE" if i.asof and (now_ist() - i.asof).total_seconds() / 3600 > mi.max_age_hours["macro"] else "FRESH") if i.ok else "UNAVAILABLE",
                             "Source": i.source if i.ok else f"{i.source}: {i.error[:50]}"})
        else:
            rows.append({"Indicator": f.source, "Value": "unavailable", "Period": "", "Data as of": "n/a", "Age": "", "Status": "UNAVAILABLE", "Source": f.error[:60]})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("India's monthly CPI / WPI inflation, IIP and PMI have no free official API, so they are not fetched; add their release dates under 'Your events' below. "
               "Annual India GDP and inflation come from the World Bank and are flagged STALE when older than the freshness limit.")

    st.markdown("##### Economic calendar")
    c1, c2 = st.columns([3, 2], gap="medium")
    with c1:
        if cal.ok and cal.data:
            rows = ""
            for e in cal.data:
                imp = {"High": "down", "Medium": "warn", "Low": "flat"}[e.impact]
                fc = f' · forecast {esc(e.forecast)}' if e.forecast else ""
                pv = f' · previous {esc(e.previous)}' if e.previous else ""
                ac = f' · <b>actual {esc(e.actual)}</b>' if e.actual else ""
                rows += (f'<div class="lv" style="display:block"><div style="display:flex;justify-content:space-between;gap:10px"><span class="b">{esc(e.title)}</span>'
                         f'<span>{pill(e.impact.upper(), imp)} {pill(e.country, "flat")}</span></div>'
                         f'<div class="a" style="font-size:.76rem">{_when(e.when)} · {esc(e.source)}{fc}{pv}{ac}</div></div>')
            md(f'<div class="panel">{rows}</div>')
        else:
            st.info("No scheduled high or medium-impact events in the feed for the next 14 days. The weekly feed only covers the current week, so this is often short at weekends.")
        _stamp(cal, mi.max_age_hours["quotes"])
    with c2:
        if nf.ok:
            render_metric_row([("Next FOMC decision", f"{nf.data.when:%d %b %Y}", f"{nf.data.when:%H:%M} IST · US Federal Reserve", "")])
        else:
            md(f'<div class="callout c-flat"><b>Next FOMC:</b> {esc(nf.error)}. The Fed has not published the next calendar year yet.</div>')
        with st.expander("Your events (RBI MPC, India CPI / WPI / GDP / PMI)", expanded=False):
            ev = events.load_user_events()
            for i, e in enumerate(ev):
                a, b = st.columns([4, 1])
                a.write(f"**{e.title}** · {_when(e.when)} · {e.impact}")
                if b.button("Remove", key=f"mi_evdel_{i}"):
                    events.delete_user_event(i)
                    live.clear_cache()
                    st.rerun()
            with st.form("mi_evform", clear_on_submit=True):
                t = st.text_input("Event", placeholder="e.g. RBI MPC rate decision")
                d1, d2, d3 = st.columns(3)
                day = d1.date_input("Date", value=date.today())
                hh = d2.time_input("Time (IST)", value=datetime.strptime("10:00", "%H:%M").time())
                imp = d3.selectbox("Impact", ["High", "Medium", "Low"])
                if st.form_submit_button("Add event") and t.strip():
                    events.add_user_event(t, datetime.combine(day, hh).replace(tzinfo=IST), imp)
                    live.clear_cache()
                    st.rerun()
            st.caption("Entered by you and labelled that way. High-impact events within 24 hours lower the confidence figure.")


def _tab_news(parts, mi: MIConfig) -> None:
    nw = parts["news"]
    if not nw.ok:
        st.error(f"News unavailable: {nw.error}")
        return
    items = nw.data
    s = news.summarize(items)
    render_metric_row([("Headlines (48h)", f"{s['n']}", "after removing duplicates", ""), ("Positive", f"{s['counts']['positive']}", "keyword rule", "up"),
                       ("Negative", f"{s['counts']['negative']}", "keyword rule", "down"), ("Neutral", f"{s['counts']['neutral']}", "", ""),
                       ("Net sentiment", f"{s['net']:+.2f}", "recency-weighted, -1 to +1", _tone(s["net"]))])
    _stamp(nw, mi.max_age_hours["news"])
    md('<div class="callout c-flat"><b>Read headlines as context, not signals.</b> The label is a simple keyword rule on the headline only; it is often wrong, '
       'much of the news is already in the price, and a headline can never be a guaranteed trade signal. Click through and read the story.</div>')
    if s["sectors"]:
        chips = " ".join(pill(f"{k}: {v['net']:+.2f} ({v['n']})", "up" if v["net"] > 0.1 else "down" if v["net"] < -0.1 else "flat") for k, v in sorted(s["sectors"].items(), key=lambda kv: -kv[1]["n"]))
        md(f'<div style="margin:.4rem 0 .8rem"><span class="muted" style="font-size:.7rem">SECTOR NEWS TONE (count)</span><br>{chips}</div>')
    c = st.columns([1.2, 1.4, 1.6], vertical_alignment="bottom")
    label = c[0].selectbox("Show", ["All", "Positive", "Negative", "Neutral"], key="mi_news_label")
    topic = c[1].selectbox("About", ["Anything", "NIFTY / the market", *news.SECTOR_KEYS, *news.MACRO_KEYS], key="mi_news_topic")
    q = c[2].text_input("Search headlines", key="mi_news_q", placeholder="e.g. RBI, crude, HDFC…")
    shown = [n for n in items if (label == "All" or n.label == label.lower())
             and (topic == "Anything" or (topic == "NIFTY / the market" and n.affects_index) or topic in n.sectors or topic in n.macro)
             and (not q or q.lower() in n.title.lower())]
    rows = ""
    for n in shown[:40]:
        tone = {"positive": "up", "negative": "down", "neutral": "flat"}[n.label]
        tags = " ".join(pill(t, "acc") for t in (["NIFTY"] if n.affects_index else []) + n.sectors + n.macro)
        rows += (f'<div class="lv" style="display:block"><div style="display:flex;gap:10px;align-items:flex-start"><span>{pill(n.label.upper(), tone)}</span>'
                 f'<a href="{esc(n.link)}" target="_blank" style="color:inherit;font-weight:600;text-decoration:none">{esc(n.title)}</a></div>'
                 f'<div class="a" style="font-size:.74rem;margin-top:3px">{n.published.astimezone(IST):%d %b %H:%M} IST · {esc(n.source)} &nbsp; {tags}</div></div>')
    md(f'<div class="panel">{rows or "<div class=a>No headlines match.</div>"}</div>')
    st.caption(f"Showing {min(len(shown), 40)} of {len(shown)} matching headlines.")


def _tab_technical(a, cfg, parts, mi: MIConfig) -> None:
    if a is None:
        st.error("Live candle analysis is unavailable, so the intraday technical reading is missing.")
        return
    d, dec = a.d, a.decision
    render_metric_row([("Signal engine", {"CE": "BUY CE", "PE": "BUY PE"}.get(dec.action, "NO TRADE"), dec.label, {"CE": "up", "PE": "down"}.get(dec.action, "flat")),
                       ("Bullish score", f"{dec.bull_score:.0f}", "existing signal engine, 0-100", "up"), ("Bearish score", f"{dec.bear_score:.0f}", "existing signal engine, 0-100", "down"),
                       ("Market state", a.state["label"], f"{a.state['score']:+d} of ±{a.state['votes']} trend votes", {"Bullish": "up", "Bearish": "down"}.get(a.state["label"], "flat")),
                       ("Data", a.md.status, f"{a.md.source} · {a.interval} candles", "up" if a.md.status == "LIVE" else "flat")])
    st.caption("This tab reuses your existing signal engine and indicators unchanged: EMA 9/20/50, VWAP, RSI, MACD, volume, candlestick patterns, support / resistance and "
               "breakouts. Market Overview counts them as ONE group so they are not double-counted with the other factors.")
    tbl = indicator_summary(d, cfg.indicators, cfg.signal.rsi_overbought, cfg.signal.rsi_oversold)
    colour = lambda v: {"Bullish": f"color:{UP};font-weight:700", "Bearish": f"color:{DOWN};font-weight:700"}.get(v, "")
    st.dataframe(tbl.style.map(colour, subset=["Signal"]), hide_index=True, width="stretch")
    l, r = st.columns(2, gap="medium")
    with l:
        st.markdown("##### Support & resistance, breakouts")
        lv = pd.DataFrame([{"Level": round(x.price, 1), "Type": x.kind.title(), "Touches": x.touches, "Distance (pts)": round(x.price - a.price, 1)} for x in sorted(a.levels, key=lambda z: -z.price)])
        st.dataframe(lv, hide_index=True, width="stretch")
        last = d.iloc[-1]
        brk = "bullish breakout confirmed" if last.get("bull_f_breakout", 0) > 0 else "bearish breakdown confirmed" if last.get("bear_f_breakout", 0) > 0 else "no confirmed breakout or breakdown"
        md(f'<div class="callout c-acc">On the last completed candle: <b>{brk}</b>.</div>')
    with r:
        st.markdown("##### Daily trend (used by Market Overview)")
        nd = parts["nifty_daily"]
        if nd.ok and len(nd.data) > 60:
            s, txt = live.daily_trend(nd.data)
            md(f'<div class="panel"><div class="ph2"><span>Daily candles</span><span class="{_tone(s)}">{s:+.2f}</span></div><div class="cf s"><i>–</i><span>{esc(txt)}</span></div></div>')
            _stamp(nd, mi.max_age_hours["quotes"])
        st.markdown("##### Signal engine factors")
        st.dataframe(dec.factors, hide_index=True, width="stretch")


def _tab_backtest(cfg, mi: MIConfig) -> None:
    st.markdown("##### Backtest of the combined strategy")
    md('<div class="callout c-flat"><b>What is tested.</b> The same scoring and decision rules as the live page, applied each morning to data available BEFORE that day\'s open '
       '(verified with a leak test: scrambling the data from any day onward leaves every earlier feature unchanged). A candidate is traded at the next open with a stop-loss and two '
       'targets through the app\'s own simulator, including brokerage, slippage and charges. Nothing is fitted: the thresholds were fixed from the score distribution before looking at any result.</div>')
    c = st.columns([1, 1, 1, 1, 1], vertical_alignment="bottom")
    years = c[0].slider("Years of history", 2, 7, mi.bt_years, key="mi_bt_years")
    c[1].number_input("Stop (daily ATRs)", 0.3, 3.0, mi.bt_stop_atr, 0.1, key="mi_bt_stop")
    c[2].number_input("Target 1 (R)", 0.5, 3.0, mi.bt_t1_r, 0.5, key="mi_bt_t1")
    c[3].number_input("Target 2 (R)", 1.0, 5.0, mi.bt_t2_r, 0.5, key="mi_bt_t2")
    run = c[4].button("Run backtest", type="primary", key="mi_bt_run", width="stretch")
    mi = _cfg_from_state()
    if run:
        try:
            with st.spinner("Loading history for 26 series and replaying every morning…"):
                st.session_state["mi_bt"] = {"key": (mi, years), "res": _backtest(mi, cfg, years)}
        except Exception as exc:
            st.error(f"Backtest failed: {exc}")
            return
    res = st.session_state.get("mi_bt")
    if not res or res["key"] != (mi, years):
        st.info("Click **Run backtest**. The first run downloads about 26 daily histories (a few seconds).")
        return
    r: bt.MIBacktest = res["res"]
    if r.trades.empty:
        st.warning("The rules produced no candidates in this period.")
        return
    st.caption(f"{r.period[0]:%d %b %Y} to {r.period[1]:%d %b %Y} · {len(r.scores):,} mornings scored · a candidate on {r.candidate_share * 100:.0f}% of days · "
               f"NIFTY itself returned {r.buy_hold_pct:+.1f}% open-to-close summed over the period.")
    st.markdown("##### Did the candidates call the day's direction?")
    d = r.direction
    st.dataframe(d.style.format({c: "{:.1f}" for c in d.columns if c.startswith(("Open", "Base", "Edge", "Prev"))} | {"Avg move % (called direction)": "{:+.3f}"}), hide_index=True, width="stretch")
    st.caption("'Base rate' = how often NIFTY moved that way on ANY day. Edge = right % minus base rate. Previous close to close includes the opening gap, where overnight global "
               "information is mostly priced in; an entry at the open cannot capture that part. Compare the two edges.")
    st.markdown("##### Trades with a stop-loss and targets (entered at the open)")
    render_track(r.trades, cfg, "mi_backtest", "Combined strategy", r.baseline)
    with st.expander("Net P&L after brokerage, slippage and charges (1 lot, option-premium approximation)"):
        st.dataframe(pd.DataFrame([r.stats]).T.rename(columns={0: "Value"}), width="stretch")
        st.caption("Option P&L is approximated from index points (delta and time decay), so real fills would differ. Most one-day trades end at the close rather than at a target.")
    with st.expander("Factors that could NOT be tested (no free historical data)"):
        for u in r.untested:
            st.markdown(f"- {u}")
        st.caption("These are scored live but excluded from the backtest; weights were re-scaled over the factors that were tested. Past results do not predict future results.")


def _tab_settings(parts, mi: MIConfig) -> None:
    st.markdown("##### Scoring weights and rules")
    st.caption("Everything that shapes a score is configurable. Changes apply immediately. Group weights are relative; readings inside a group are re-normalised over the data that is available.")
    st.button("Reset to defaults", on_click=_reset_settings, key="mi_reset")
    cols = st.columns(3)
    for i, g in enumerate(GROUPS):
        cols[i % 3].number_input(GROUP_LABEL[g], 0.0, 50.0, DEFAULT_WEIGHTS[g], 1.0, key=f"mi_w_{g}")
    with st.expander("Weights of the readings inside each group"):
        for g in GROUPS:
            st.markdown(f"**{GROUP_LABEL[g]}**")
            sub = st.columns(len(DEFAULT_SUB[g]))
            for col, (k, v) in zip(sub, DEFAULT_SUB[g].items()):
                col.number_input(SUB_LABEL[k], 0.0, 1.0, v, 0.05, key=f"mi_s_{g}_{k}")
    st.markdown("##### Decision thresholds (a candidate needs ALL of these)")
    c = st.columns(5)
    c[0].number_input("Winning-side score ≥", 0.0, 100.0, DEFAULT_MI.min_bull_score, 1.0, key="mi_min_bull")
    c[1].number_input("Bullish-bearish gap ≥", 0.0, 100.0, DEFAULT_MI.min_net_score, 1.0, key="mi_min_net")
    c[2].number_input("Confidence ≥", 0.0, 100.0, DEFAULT_MI.min_confidence, 1.0, key="mi_min_conf")
    c[3].number_input("Groups agreeing ≥", 1, 9, DEFAULT_MI.min_groups_agree, 1, key="mi_min_agree")
    c[4].number_input("Confidence x when an event is due", 0.3, 1.0, DEFAULT_MI.event_confidence_penalty, 0.05, key="mi_event_pen")
    with st.expander("How old can data be before it counts as stale? (hours; stale data scores neutral)"):
        ac = st.columns(len(DEFAULT_MI.max_age_hours))
        for col, (k, v) in zip(ac, DEFAULT_MI.max_age_hours.items()):
            col.number_input(k.title(), 1.0, 24 * 400.0, v, 1.0, key=f"mi_age_{k}")
    st.markdown("##### Data sources used right now")
    rows = []
    for k, f in parts.items():
        mx = mi.max_age_hours.get({"global": "quotes", "gift": "gift", "india": "quotes", "nifty_daily": "quotes", "vix_daily": "quotes", "fii": "institutional",
                                   "fii_pos": "institutional", "macro": "quotes", "us_macro": "macro", "india_macro": "macro", "news": "news", "calendar": "quotes",
                                   "next_fomc": "macro"}[k], 96)
        rows.append({"Source": f.source or k, "What": k.replace("_", " "), "Status": _STATUS_PILL[f.status(mx)][0], "Data as of": _when(f.asof), "Age": _ago(f.asof), "Notes": f.error or f.note})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("Not available from any free, reliable API and therefore not fetched: India CPI / WPI / IIP / PMI monthly figures, RBI MPC schedule, FRED series "
               "(unreachable from here), Moneycontrol news. Nothing is substituted for them.")


# ----------------------------------------------------------------------------- page
def render(cfg, pref: str, interval: str, store) -> None:
    mi = _cfg_from_state()
    md('<div class="callout c-flat"><b>Educational use only.</b> Market Overview summarises evidence from many sources into scores and a candidate. The scores are NOT '
       'probabilities of profit, the sources can be delayed or wrong, and a candidate is never an instruction. Paper trading is the default; no real order is ever placed.</div>')
    top = st.columns([1, 5], vertical_alignment="center")
    refresh = top[0].button("Refresh data", key="mi_refresh", width="stretch")
    with st.spinner("Loading market data from about 13 sources…"):
        parts = live.load_all(force=refresh)
    client = _client(cfg)
    try:
        a = analyze(pref, client_token(client), interval, cfg, _client=client)
    except Exception:
        a = None
    snap, snap_err = None, ""
    try:
        snap, _exp = _chain(cfg, client_token(client), now_local(cfg.data).date().isoformat(), _client=client)
    except Exception as exc:
        snap_err = str(exc)
    readings, ctx = live.build_readings(parts, a, snap, mi)
    A = sc.assess(readings, mi, ctx)
    top[1].caption(f"Loaded {_when(now_ist())} · market data is cached for 30-3600 s depending on the source (use Refresh data to force a reload)")

    _final_assessment(A, cfg, mi, market_open(cfg.data))
    _practice(A, parts, cfg, mi, store, interval)
    md(f'<div class="callout c-flat"><b>Volatility:</b> {esc(A.volatility_detail)}.</div>')

    tabs = st.tabs(["Score breakdown", "Global markets", "India & breadth", "FII / DII", "Options", "Economy & calendar", "News", "Technicals", "Backtest", "Settings & sources"])
    with tabs[0]:
        _tab_breakdown(A, mi)
    with tabs[1]:
        _tab_global(parts, mi)
    with tabs[2]:
        _tab_india(parts, mi)
    with tabs[3]:
        _tab_institutions(parts, mi)
    with tabs[4]:
        _tab_options(cfg, snap, snap_err, mi)
    with tabs[5]:
        _tab_economy(parts, mi, cfg)
    with tabs[6]:
        _tab_news(parts, mi)
    with tabs[7]:
        _tab_technical(a, cfg, parts, mi)
    with tabs[8]:
        _tab_backtest(cfg, mi)
    with tabs[9]:
        _tab_settings(parts, mi)
