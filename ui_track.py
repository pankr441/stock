"""Track-record UI: KPI cards, performance charts, date filter and the filterable trade table.

Pure presentation: every number comes from `track_record` (scoring) and is only laid out here.
Winning = price reached Target 1 before the stop-loss, Losing = stop-loss hit first, End of day = neither.
"""
from datetime import timedelta

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from track_record import breakdown, performance
from ui_components import render_metric_row
from ui_kit import ACCENT, DOWN, FLAT, UP, WARN, md, plot

_GREEN_BG, _RED_BG, _AMBER_BG = "rgba(34,197,94,.14)", "rgba(239,68,68,.14)", "rgba(245,185,66,.09)"


def exit_reason(outcome: str) -> str:
    o = outcome or ""
    for key, label in (("Target 2", "Target 2"), ("Target 1", "Target 1"), ("Stop-loss", "Stop-loss"), ("end of day", "End of day")):
        if key in o:
            return label
    return "Pending"


def _finished(df: pd.DataFrame) -> pd.DataFrame:
    done = df[df["correct"].notna()].sort_values("signal_time").copy()
    done["correct"] = done["correct"].astype(bool)
    return done


def _tone(x: float) -> str:
    return "up" if x > 0 else "down" if x < 0 else "flat"


# ----------------------------------------------------------------------------- date filter
def date_filter(df: pd.DataFrame, key: str) -> pd.DataFrame:
    """Quick presets plus a custom range; returns the signals inside it."""
    if df.empty:
        return df
    days = pd.to_datetime(df["signal_time"]).dt.date
    lo, hi = days.min(), days.max()
    dk, pk = f"{key}_dates", f"{key}_preset"
    cur = st.session_state.get(dk)
    if cur and (len(cur) != 2 or cur[0] < lo or cur[1] > hi):
        st.session_state.pop(dk, None)

    def apply_preset() -> None:
        p = st.session_state.get(pk) or "All"
        span = {"Today": 0, "7D": 6, "30D": 29}.get(p)
        st.session_state[dk] = (lo, hi) if span is None else (max(lo, hi - timedelta(days=span)), hi)

    c = st.columns([1.6, 1.4, 3], vertical_alignment="bottom")
    c[0].segmented_control("Period", ["All", "Today", "7D", "30D"], default="All", key=pk, on_change=apply_preset)
    rng = c[1].date_input("Date range", value=(lo, hi), min_value=lo, max_value=hi, key=dk)
    if not isinstance(rng, (tuple, list)) or len(rng) != 2:
        return df
    return df[(days >= rng[0]) & (days <= rng[1])]


def _money(x: float, cur: str) -> str:
    return f"{'+' if x > 0 else '-' if x < 0 else ''}{cur}{abs(x):,.0f}"


# ----------------------------------------------------------------------------- KPI cards
def render_kpis(perf: dict, cfg, baseline: tuple[int, int] | None = None) -> None:
    cur = cfg.data.currency
    risk_amt = cfg.risk.capital * cfg.risk.max_risk_pct / 100
    n = perf["n"]
    sub_total = f'{perf["flat"]} closed at end of day' + (f' · {perf["pending"]} pending' if perf["pending"] else "")
    rate_sub = f'95% range {perf["ci_low"] * 100:.0f}-{perf["ci_high"] * 100:.0f}%'
    rate_tone = "flat"
    if baseline and baseline[1]:
        b = baseline[0] / baseline[1]
        rate_sub += f' · random entries {b * 100:.0f}%'
        rate_tone = "up" if perf["win_rate"] - b > 0.02 else "down" if perf["win_rate"] - b < -0.02 else "flat"
    render_metric_row([
        ("Total trades", f"{n}", sub_total, ""),
        ("Winning trades", f'{perf["wins"]}', "reached Target 1 first", "up" if perf["wins"] else ""),
        ("Losing trades", f'{perf["losses"]}', "hit the stop-loss first", "down" if perf["losses"] else ""),
        ("Win rate", f'{perf["win_rate"] * 100:.1f}%', rate_sub, rate_tone),
    ])
    render_metric_row([
        ("Total points", f'{perf["points"]:+,.1f}', "sum of price points gained / lost", _tone(perf["points"])),
        ("Cumulative P&L", f'{perf["total_r"]:+.2f} R', f'≈ {_money(perf["total_r"] * risk_amt, cur)} at {cfg.risk.max_risk_pct:g}% risk / trade', _tone(perf["total_r"])),
        ("Average R:R", f'1 : {perf["planned_rr"]:.1f}', f'realised {perf["avg_r"]:+.2f} R per trade', _tone(perf["avg_r"])),
        ("Max drawdown", f'{perf["max_dd_r"]:.2f} R', f'≈ {_money(perf["max_dd_r"] * risk_amt, cur)} peak to trough', "down" if perf["max_dd_r"] < 0 else "flat"),
    ])


def insight_text(perf: dict, label: str, baseline: tuple[int, int] | None) -> str:
    msg = (f"**{label}:** {perf['wins']} of {perf['n']} signals reached Target 1 before the stop-loss (**{perf['win_rate'] * 100:.1f}%**). "
           f"Average result **{perf['avg_r']:+.2f} R** per signal (1 R = the amount risked to the stop-loss).")
    if baseline and baseline[1]:
        b = baseline[0] / baseline[1]
        gap = perf["win_rate"] - b
        verdict = ("**clearly better**" if gap > 0.10 else "**slightly better**" if gap > 0.02 else "**no better**" if gap > -0.02 else "**worse**")
        msg += (f" Random entries with the same stops and targets, taken at the same times of day, win **{b * 100:.1f}%** "
                f"({baseline[0]} of {baseline[1]}), so the signals are {verdict} than luck on this data.")
    if perf["n"] < 30:
        msg += " Fewer than 30 signals is a **small sample**; the win rate can swing a lot, so do not rely on it yet."
    return msg


# ----------------------------------------------------------------------------- charts
def _marker_colors(points: pd.Series) -> list[str]:
    return [UP if p > 0 else DOWN if p < 0 else FLAT for p in points.astype(float)]


def _hover_data(done: pd.DataFrame) -> list[list]:
    t = pd.to_datetime(done["signal_time"]).dt.strftime("%d %b %H:%M")
    typ = done["direction"].map({"CE": "CALL", "PE": "PUT"})
    return [[a, b, exit_reason(c), float(d)] for a, b, c, d in zip(t, typ, done["outcome"], done["r_multiple"].astype(float))]


def _cumulative_fig(done: pd.DataFrame) -> go.Figure:
    x = list(range(1, len(done) + 1))
    cum = done["r_multiple"].astype(float).cumsum().to_numpy()
    dd = cum - np.maximum.accumulate(np.concatenate([[0.0], cum]))[1:]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.72, 0.28], vertical_spacing=0.05)
    fig.add_trace(go.Scatter(x=[0] + x, y=np.concatenate([[0.0], cum]), mode="lines", line=dict(color=ACCENT, width=2), fill="tozeroy",
                             fillcolor="rgba(59,130,246,.10)", hoverinfo="skip", showlegend=False), 1, 1)
    fig.add_trace(go.Scatter(x=x, y=cum, mode="markers", name="Trades", marker=dict(color=_marker_colors(done["points"]), size=7, line=dict(color="rgba(128,128,128,.55)", width=1)),
                             customdata=_hover_data(done), showlegend=False,
                             hovertemplate="<b>Trade %{x}</b> · %{customdata[0]}<br>%{customdata[1]} · %{customdata[2]}<br>"
                                           "Result %{customdata[3]:+.2f} R<br>Cumulative %{y:+.2f} R<extra></extra>"), 1, 1)
    fig.add_trace(go.Scatter(x=x, y=dd, mode="lines", line=dict(color=DOWN, width=1), fill="tozeroy", fillcolor="rgba(239,68,68,.25)",
                             name="Drawdown", showlegend=False, hovertemplate="Drawdown %{y:.2f} R<extra></extra>"), 2, 1)
    fig.add_hline(y=0, line_dash="dot", line_color="#3a455c", row=1, col=1)
    fig.update_yaxes(title_text="Cumulative P&L (R)", row=1, col=1)
    fig.update_yaxes(title_text="Drawdown (R)", row=2, col=1)
    fig.update_xaxes(title_text="Trade number", row=2, col=1)
    fig.update_layout(height=430, margin=dict(l=10, r=10, t=10, b=10), hovermode="closest")
    return fig


def _trades_fig(done: pd.DataFrame) -> go.Figure:
    x = list(range(1, len(done) + 1))
    fig = go.Figure(go.Bar(x=x, y=done["r_multiple"].astype(float), marker_color=_marker_colors(done["points"]), customdata=_hover_data(done),
                           hovertemplate="<b>Trade %{x}</b> · %{customdata[0]}<br>%{customdata[1]} · %{customdata[2]}<br>Result %{y:+.2f} R<extra></extra>"))
    fig.add_hline(y=0, line_color="#3a455c")
    fig.update_layout(height=340, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="Result per trade (R)", xaxis_title="Trade number", bargap=0.25)
    return fig


def _donut_fig(perf: dict) -> go.Figure:
    fig = go.Figure(go.Pie(labels=["Winning", "Losing", "End of day"], values=[perf["wins"], perf["losses"], perf["flat"]], hole=0.68,
                           marker=dict(colors=[UP, DOWN, FLAT], line=dict(color="rgba(128,128,128,.55)", width=2)), textinfo="percent", sort=False,
                           hovertemplate="%{label}: %{value} trades<extra></extra>"))
    fig.update_layout(height=340, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=-0.05),
                      annotations=[dict(text=f'<b>{perf["n"]}</b><br>trades', showarrow=False, font=dict(size=14))])
    return fig


def _daily_fig(done: pd.DataFrame) -> go.Figure:
    g = done.assign(day=pd.to_datetime(done["signal_time"]).dt.strftime("%d %b")).groupby("day", sort=False).agg(
        r=("r_multiple", "sum"), n=("correct", "size"), wins=("correct", "sum"))
    fig = go.Figure(go.Bar(x=g.index, y=g["r"], marker_color=[UP if v > 0 else DOWN if v < 0 else FLAT for v in g["r"]],
                           text=[f"{v:+.1f}R" for v in g["r"]], textposition="outside", cliponaxis=False, customdata=np.c_[g["n"], g["wins"]],
                           hovertemplate="<b>%{x}</b><br>%{y:+.2f} R · %{customdata[0]} trades · %{customdata[1]} winners<extra></extra>"))
    fig.add_hline(y=0, line_color="#3a455c")
    fig.update_xaxes(type="category")
    fig.update_layout(height=340, margin=dict(l=10, r=10, t=20, b=10), yaxis_title="Daily result (R)", bargap=0.3)
    return fig


def render_performance_chart(df: pd.DataFrame, kind: str, key: str = "perf") -> None:
    """kind: cumulative (equity curve + drawdown) | trades (per-trade bars + win/loss donut) | daily (result per day)."""
    done = _finished(df)
    if done.empty:
        st.info("No finished trades to chart yet.")
        return
    if kind == "cumulative":
        plot(_cumulative_fig(done), key=f"{key}_cum")
    elif kind == "trades":
        a, b = st.columns([3, 1.2])
        with a:
            plot(_trades_fig(done), key=f"{key}_trades")
        with b:
            plot(_donut_fig(performance(df)), key=f"{key}_donut")
    else:
        plot(_daily_fig(done), key=f"{key}_daily")


# ----------------------------------------------------------------------------- table
_SORTS = {"Newest first": ("signal_time", False), "Oldest first": ("signal_time", True), "Best result (R)": ("r_multiple", False),
          "Worst result (R)": ("r_multiple", True), "Highest score": ("score", False)}
_COLS = {"signal_time": "Signal Time", "type": "Trade Type", "score": "Score", "strength": "Strength", "entry": "Entry", "stop": "Stop Loss",
         "t1": "Target 1", "t2": "Target 2", "reason": "Exit Reason", "points": "Points", "r_multiple": "Result (R)", "exit_time": "Closed Time"}


def _table_frame(df: pd.DataFrame) -> pd.DataFrame:
    t = df.copy()
    t["type"] = t["direction"].map({"CE": "CALL", "PE": "PUT"})
    t["reason"] = t["outcome"].map(exit_reason)
    for c in ("signal_time", "exit_time"):
        t[c] = pd.to_datetime(t[c])
    for c in ("score", "entry", "stop", "t1", "t2", "points", "r_multiple"):
        t[c] = pd.to_numeric(t[c], errors="coerce")
    return t


def _style(disp: pd.DataFrame):
    pending = disp["Exit Reason"].eq("Pending")

    def row(r):
        out = []
        for c in disp.columns:
            css = "background-color:%s;" % _AMBER_BG if pending[r.name] else ""
            v = r[c]
            if c == "Trade Type":
                css += "color:%s;font-weight:700;" % (UP if v == "CALL" else DOWN)
            elif c == "Stop Loss":
                css += "color:%s;" % DOWN
            elif c in ("Target 1", "Target 2"):
                css += "color:%s;" % UP
            elif c == "Exit Reason" and pending[r.name]:
                css += "color:%s;font-weight:700;" % WARN
            elif c in ("Points", "Result (R)") and pd.notna(v):
                css += ("background-color:%s;color:%s;font-weight:700;" % ((_GREEN_BG, UP) if v > 0 else (_RED_BG, DOWN) if v < 0 else ("transparent", FLAT)))
            out.append(css)
        return out

    fmt = {"Score": "{:.0f}", "Entry": "{:,.2f}", "Stop Loss": "{:,.2f}", "Target 1": "{:,.2f}", "Target 2": "{:,.2f}",
           "Points": "{:+,.2f}", "Result (R)": "{:+.2f}"}
    when = lambda t: "—" if pd.isna(t) else t.strftime("%d %b %H:%M")
    return disp.style.apply(row, axis=1).format(fmt, na_rep="—").format({"Signal Time": when, "Closed Time": when})


def render_trade_table(df: pd.DataFrame, cfg, key: str, name: str) -> None:
    """Search, type / result filters, sorting, colour-coded rows and CSV export."""
    t = _table_frame(df)
    c = st.columns([2.2, 1.3, 2.4, 1.5, 1.1], vertical_alignment="bottom")
    q = c[0].text_input("Search", key=f"{key}_q", placeholder="Search time, type or exit reason…", label_visibility="collapsed")
    sides = c[1].segmented_control("Type", ["CALL", "PUT"], selection_mode="multi", key=f"{key}_side", label_visibility="collapsed")
    result = c[2].segmented_control("Result", ["Winning", "Losing", "End of day", "Pending"], key=f"{key}_res", label_visibility="collapsed")
    sort = c[3].selectbox("Sort", list(_SORTS), key=f"{key}_sort", label_visibility="collapsed")

    if q:
        hay = (t["signal_time"].dt.strftime("%d %b %H:%M %A").fillna("") + " " + t["type"] + " " + t["reason"] + " " + t["strength"].fillna("")).str.lower()
        t = t[hay.str.contains(q.strip().lower(), regex=False)]
    if sides:
        t = t[t["type"].isin(sides)]
    if result:
        t = t[{"Winning": t["reason"].isin(["Target 1", "Target 2"]), "Losing": t["reason"].eq("Stop-loss"),
               "End of day": t["reason"].eq("End of day"), "Pending": t["reason"].eq("Pending")}[result]]
    col, asc = _SORTS[sort]
    t = t.sort_values(col, ascending=asc, na_position="last")

    disp = t[list(_COLS)].rename(columns=_COLS).reset_index(drop=True)
    c[4].download_button("Export CSV", disp.to_csv(index=False).encode(), f"{name}.csv", "text/csv", key=f"{key}_csv", width="stretch")
    if disp.empty:
        st.info("No trades match these filters.")
        return
    st.dataframe(_style(disp), hide_index=True, width="stretch", height=min(40 + 35 * len(disp), 560))
    st.caption(f"{len(disp)} of {len(df)} trades shown · green = profitable, red = losing, amber = pending · click a column header to sort.")


# ----------------------------------------------------------------------------- page body
def render_track(df: pd.DataFrame, cfg, name: str, label: str, baseline: tuple[int, int] | None = None) -> None:
    """Everything below the source switch: filters -> KPIs -> charts -> trade history -> breakdown."""
    if df.empty:
        st.info("No signals to show.")
        return
    f = date_filter(df, f"tr_{name}")
    perf = performance(f)
    if perf["n"] == 0:
        st.info("No finished signals in this period." + (f" {perf['pending']} still pending." if perf["pending"] else ""))
    else:
        render_kpis(perf, cfg, baseline)
        md(f'<div class="callout c-acc">{_md_to_html(insight_text(perf, label, baseline))}</div>')
        st.markdown("##### Performance")
        t1, t2, t3 = st.tabs(["Cumulative P&L", "Winning vs losing trades", "Daily performance"])
        with t1:
            render_performance_chart(f, "cumulative", f"tr_{name}")
        with t2:
            render_performance_chart(f, "trades", f"tr_{name}")
        with t3:
            render_performance_chart(f, "daily", f"tr_{name}")
    st.markdown("##### Trade history")
    render_trade_table(f, cfg, f"tr_{name}", name)
    if perf["n"]:
        with st.expander("Breakdown by direction and by signal strength"):
            done = _finished(f)
            a, b = st.columns(2)
            a.dataframe(breakdown(done.assign(direction=done["direction"].map({"CE": "CALL", "PE": "PUT"})), "direction").rename(columns={"direction": "Direction"}),
                        hide_index=True, width="stretch")
            b.dataframe(breakdown(done, "strength").rename(columns={"strength": "Strength"}), hide_index=True, width="stretch")


def _md_to_html(text: str) -> str:
    import html
    import re
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", html.escape(text))
