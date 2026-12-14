"""Plotly figures for Option Chain Intelligence (pure: they take analysis objects and return figures; the page renders them)."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from oci_analysis import ChainAnalysis
from oci_config import AnalysisRules
from ui_kit import ACCENT, DOWN, FLAT, UP, WARN


def _window(an: ChainAnalysis, each_side: int) -> pd.DataFrame:
    t = an.table
    return t[(t.index >= an.atm - each_side * an.step) & (t.index <= an.atm + each_side * an.step)]


def _marks(fig: go.Figure, an: ChainAnalysis, horizontal: bool = False) -> None:
    """Spot, support and resistance markers on a strike axis."""
    for value, color, text, dash in ((an.spot, WARN, f"Spot {an.spot:,.0f}", "dash"),
                                     (an.support.strike if an.support else None, UP, "Support", "dot"),
                                     (an.resistance.strike if an.resistance else None, DOWN, "Resistance", "dot")):
        if value is None:
            continue
        kw = dict(line_dash=dash, line_color=color, line_width=1.5, annotation_text=text, annotation_font_color=color, annotation_font_size=10)
        if horizontal:
            fig.add_hline(y=value, **kw)
        else:
            fig.add_vline(x=value, **kw)


def oi_chart(an: ChainAnalysis, each_side: int = 12) -> go.Figure:
    w = _window(an, each_side)
    fig = go.Figure([go.Bar(x=w.index, y=w["ce_oi"], name="Call OI (resistance)", marker_color=DOWN),
                     go.Bar(x=w.index, y=w["pe_oi"], name="Put OI (support)", marker_color=UP)])
    _marks(fig, an)
    fig.update_layout(barmode="group", height=340, margin=dict(l=10, r=10, t=30, b=10), xaxis_title="Strike", yaxis_title="Open interest",
                      legend=dict(orientation="h", y=1.12), xaxis=dict(dtick=an.step * 2))
    return fig


def oi_change_chart(an: ChainAnalysis, each_side: int = 12) -> go.Figure:
    w = _window(an, each_side)
    fig = go.Figure([go.Bar(x=w.index, y=w["ce_oi_chg"], name="Call ΔOI", marker_color=DOWN),
                     go.Bar(x=w.index, y=w["pe_oi_chg"], name="Put ΔOI", marker_color=UP)])
    _marks(fig, an)
    fig.update_layout(barmode="group", height=340, margin=dict(l=10, r=10, t=30, b=10), xaxis_title="Strike", yaxis_title="Day change in OI",
                      legend=dict(orientation="h", y=1.12), xaxis=dict(dtick=an.step * 2))
    if w[["ce_oi_chg", "pe_oi_chg"]].isna().all().all():
        fig.add_annotation(text="Change in OI is not available from the data source", showarrow=False, xref="paper", yref="paper", x=0.5, y=0.5)
    return fig


def pcr_chart(hist: pd.DataFrame, rules: AnalysisRules) -> go.Figure:
    fig = go.Figure()
    if len(hist):
        fig.add_trace(go.Scatter(x=hist["ts"], y=hist["pcr_oi"], mode="lines", name="PCR (OI)", line=dict(color=ACCENT, width=2)))
    for y, color, text in ((rules.pcr_bull, UP, "Bullish above"), (rules.pcr_bear, DOWN, "Bearish below")):
        fig.add_hline(y=y, line_dash="dot", line_color=color, annotation_text=text, annotation_font_color=color, annotation_font_size=10)
    fig.update_layout(height=300, margin=dict(l=10, r=10, t=30, b=10), yaxis_title="PCR", showlegend=False)
    if not len(hist):
        fig.add_annotation(text="PCR history builds up as snapshots are recorded", showarrow=False, xref="paper", yref="paper", x=0.5, y=0.5)
    return fig


def spot_chart(candles: pd.DataFrame | None, an: ChainAnalysis) -> go.Figure:
    fig = go.Figure()
    if candles is not None and len(candles):
        fig.add_trace(go.Candlestick(x=candles.index, open=candles["Open"], high=candles["High"], low=candles["Low"], close=candles["Close"], name="NIFTY",
                                     increasing_line_color=UP, decreasing_line_color=DOWN))
        if candles["vwap"].notna().any():
            fig.add_trace(go.Scatter(x=candles.index, y=candles["vwap"], mode="lines", name="VWAP", line=dict(color=ACCENT, width=1.2)))
    else:
        fig.add_annotation(text="Candle data unavailable", showarrow=False, xref="paper", yref="paper", x=0.5, y=0.5)
    _marks(fig, an, horizontal=True)
    if an.max_pain:
        fig.add_hline(y=an.max_pain, line_dash="longdash", line_color=FLAT, annotation_text=f"Max pain {an.max_pain:,.0f}", annotation_font_size=10,
                      annotation_position="bottom right")
    fig.update_layout(height=380, margin=dict(l=10, r=10, t=30, b=10), xaxis_rangeslider_visible=False, legend=dict(orientation="h", y=1.1))
    return fig


def levels_chart(an: ChainAnalysis) -> go.Figure:
    """Support and resistance levels as bars (open interest) laid out on the price axis, with the spot marked."""
    fig = go.Figure()
    for kind, color in (("support", UP), ("resistance", DOWN)):
        lv = [x for x in an.levels if x.kind == kind]
        if lv:
            fig.add_trace(go.Bar(y=[x.strike for x in lv], x=[x.oi for x in lv], orientation="h", name=kind.title(), marker_color=color, width=an.step * 0.7,
                                 text=[f"{x.strength * 100:.0f}%" for x in lv], textposition="auto",
                                 hovertemplate="Strike %{y:,.0f}<br>OI %{x:,.0f}<extra></extra>"))
    fig.add_hline(y=an.spot, line_dash="dash", line_color=WARN, annotation_text=f"Spot {an.spot:,.0f}", annotation_font_color=WARN, annotation_font_size=10)
    fig.update_layout(height=340, margin=dict(l=10, r=10, t=30, b=10), xaxis_title="Open interest at the level", yaxis_title="Strike", legend=dict(orientation="h", y=1.12))
    if not an.levels:
        fig.add_annotation(text="No levels identified", showarrow=False, xref="paper", yref="paper", x=0.5, y=0.5)
    return fig


def equity_chart(trades: dict[str, pd.DataFrame]) -> go.Figure:
    fig = go.Figure()
    for name, t in trades.items():
        if len(t):
            fig.add_trace(go.Scatter(x=t["exit_time"], y=np.cumsum(t["net"]), mode="lines+markers", name=name, line_shape="hv"))
    fig.add_hline(y=0, line_color=FLAT, line_width=1)
    fig.update_layout(height=320, margin=dict(l=10, r=10, t=30, b=10), yaxis_title="Cumulative net P&L (₹)", legend=dict(orientation="h", y=1.12))
    return fig


def reliability_chart(table: pd.DataFrame) -> go.Figure:
    fig = go.Figure([go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Perfect calibration", line=dict(color=FLAT, dash="dot"))])
    if len(table):
        fig.add_trace(go.Scatter(x=table["predicted"], y=table["observed"], mode="lines+markers", name="Model (test period)", line=dict(color=ACCENT),
                                 text=[f"n={n}" for n in table["n"]]))
    fig.update_layout(height=280, margin=dict(l=10, r=10, t=30, b=10), xaxis_title="Predicted P(up)", yaxis_title="Observed share up",
                      legend=dict(orientation="h", y=1.15))
    return fig
