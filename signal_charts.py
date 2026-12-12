"""Plotly charts for the signal analyzer."""
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from candlestick_patterns import PATTERNS, active_patterns
from config import AppConfig
from risk_management import TradePlan

UP, DOWN = "#22c55e", "#ef4444"
EMA_COLORS = ["#f5b942", "#38bdf8", "#a78bfa", "#8d6e63"]


def _price_crosshair(fig: go.Figure) -> None:
    """Horizontal line that follows the mouse across the price panel, with finer price ticks to read it against."""
    fig.update_yaxes(showspikes=True, spikemode="across", spikesnap="cursor", spikethickness=1, spikedash="dot", spikecolor="#9aa4b2",
                     nticks=16, tickformat=",.2f", row=1, col=1)
    fig.update_layout(spikedistance=-1, hoverdistance=-1)


def signal_chart(d: pd.DataFrame, cfg: AppConfig, interval_min: int, forming: pd.DataFrame | None = None,
                 levels=None, plan: TradePlan | None = None, plan_time=None, view_bars: int = 150,
                 show_bb: bool = True, show_patterns: bool = True, show_sr: bool = True,
                 show_signals: bool = True, height: int = 860) -> go.Figure:
    v = d.iloc[-view_bars:]
    cur = cfg.data.currency
    has_vol = bool(d.attrs.get("has_volume"))
    rows = 4 if has_vol else 3
    heights = [0.52, 0.12, 0.16, 0.20] if has_vol else [0.6, 0.18, 0.22]
    fig = make_subplots(rows=rows, cols=1, shared_xaxes=True, vertical_spacing=0.025, row_heights=heights)
    r_rsi, r_macd = (3, 4) if has_vol else (2, 3)

    fig.add_trace(go.Candlestick(x=v.index, open=v["Open"], high=v["High"], low=v["Low"], close=v["Close"], name=cfg.data.name,
                                 increasing_line_color=UP, decreasing_line_color=DOWN), 1, 1)
    if forming is not None and len(forming):
        fig.add_trace(go.Candlestick(x=forming.index, open=forming["Open"], high=forming["High"], low=forming["Low"],
                                     close=forming["Close"], name="Forming (not used for signals)",
                                     increasing_line_color="rgba(150,150,150,0.9)", decreasing_line_color="rgba(150,150,150,0.9)",
                                     increasing_fillcolor="rgba(0,0,0,0)", decreasing_fillcolor="rgba(0,0,0,0)"), 1, 1)

    for i, p in enumerate(cfg.indicators.ema_periods):
        fig.add_trace(go.Scatter(x=v.index, y=v[f"ema_{p}"], name=f"EMA {p}", line=dict(color=EMA_COLORS[i % 4], width=1.3), hoverinfo="skip"), 1, 1)
    vw_name = "VWAP" if d.attrs.get("has_volume") else "VWAP (price-only proxy)"
    fig.add_trace(go.Scatter(x=v.index, y=v["vwap"], name=vw_name, line=dict(color="#e040fb", width=1.5, dash="dash"), hoverinfo="skip"), 1, 1)
    if show_bb:
        for col, nm in (("bb_upper", "BB upper"), ("bb_lower", "BB lower")):
            fig.add_trace(go.Scatter(x=v.index, y=v[col], name=nm, line=dict(color="rgba(150,150,150,0.7)", width=1, dash="dot"),
                                     fill="tonexty" if col == "bb_lower" else None, fillcolor="rgba(150,150,150,0.08)", hoverinfo="skip"), 1, 1)

    if show_sr and levels:
        x0, x1 = v.index[0], v.index[-1]
        lo, hi = v["Low"].min(), v["High"].max()
        pad = (hi - lo) * 0.15
        for lv in levels:
            if lo - pad <= lv.price <= hi + pad:
                col = "rgba(239,68,68,0.75)" if lv.kind == "resistance" else "rgba(34,197,94,0.75)"
                fig.add_shape(type="line", x0=x0, x1=x1, y0=lv.price, y1=lv.price, line=dict(color=col, width=1, dash="dashdot"), row=1, col=1)
                fig.add_annotation(x=x1, y=lv.price, text=f"{'R' if lv.kind == 'resistance' else 'S'} {lv.price:,.2f} ({lv.touches}x)",
                                   showarrow=False, xanchor="left", font=dict(size=9, color=col), row=1, col=1)

    if show_patterns:
        atr = v["atr"].fillna(v["High"] - v["Low"])
        shown = active_patterns(cfg.patterns)
        for name, (direction, _, text) in PATTERNS.items():
            col = f"p_{name}"
            if col not in v or name not in shown:
                continue
            m = v[col]
            if not m.any():
                continue
            bull = direction == "bull"
            y = (v["Low"][m] - 0.6 * atr[m]) if bull else (v["High"][m] + 0.6 * atr[m])
            fig.add_trace(go.Scatter(
                x=v.index[m], y=y, mode="markers+text", name=name, text=[name] * int(m.sum()),
                textposition="bottom center" if bull else "top center", textfont=dict(size=9, color=UP if bull else DOWN),
                marker=dict(symbol="triangle-up" if bull else "triangle-down", size=9, color=UP if bull else DOWN),
                hovertext=[f"<b>{name}</b> ({'bullish' if bull else 'bearish'})"] * int(m.sum()), hoverinfo="text",
                showlegend=False), 1, 1)

    if show_signals:
        sg = v[v["signal"] != ""]
        for side, sym, col, nm in (("CE", "star-triangle-up", "#00e676", f"BUY {cfg.data.call_label}"),
                                   ("PE", "star-triangle-down", "#ff1744", f"BUY {cfg.data.put_label}")):
            s = sg[sg["signal"] == side]
            if len(s):
                y = s["Low"] - 1.4 * s["atr"] if side == "CE" else s["High"] + 1.4 * s["atr"]
                fig.add_trace(go.Scatter(
                    x=s.index, y=y, mode="markers+text", name=nm, text=[f"{nm} {x:.0f}" for x in s["sig_score"]],
                    textposition="bottom center" if side == "CE" else "top center", textfont=dict(size=10, color=col),
                    marker=dict(symbol=sym, size=15, color=col, line=dict(color="white", width=1)),
                    hovertext=[f"<b>{nm}</b> score {sc:.0f}<br>Entry {e:,.2f} · SL {sl:,.2f}<br>T1 {t1:,.2f} · T2 {t2:,.2f}"
                               for sc, e, sl, t1, t2 in zip(s["sig_score"], s["sig_entry"], s["sig_stop"], s["sig_t1"], s["sig_t2"])],
                    hoverinfo="text"), 1, 1)

    if plan is not None and plan_time is not None:
        end = (forming.index[-1] if forming is not None and len(forming) else v.index[-1]) + pd.Timedelta(minutes=interval_min)
        for nm, val, col in (("Entry", plan.entry, "#90a4ae"), ("SL", plan.stop, DOWN), ("T1", plan.t1, UP), ("T2", plan.t2, "#00e676")):
            fig.add_shape(type="line", x0=max(plan_time, v.index[0]), x1=end, y0=val, y1=val, line=dict(color=col, width=1.6), row=1, col=1)
            fig.add_annotation(x=end, y=val, text=f"{nm} {val:,.2f}", showarrow=False, xanchor="left", font=dict(size=10, color=col), row=1, col=1)

    if has_vol:
        colors = [UP if c >= o else DOWN for o, c in zip(v["Open"], v["Close"])]
        fig.add_trace(go.Bar(x=v.index, y=v["Volume"], marker_color=colors, name="Volume"), 2, 1)
        fig.add_trace(go.Scatter(x=v.index, y=v["vol_ma"], name="Vol MA", line=dict(color="#ffa726", width=1), hoverinfo="skip"), 2, 1)
        fig.update_yaxes(title_text="Volume", row=2, col=1)

    fig.add_trace(go.Scatter(x=v.index, y=v["rsi"], name="RSI", line=dict(color="#ab47bc", width=1.4)), r_rsi, 1)
    for lvl, col in ((cfg.signal.rsi_overbought, DOWN), (50, "gray"), (cfg.signal.rsi_oversold, UP)):
        fig.add_hline(y=lvl, line_dash="dash", line_color=col, line_width=1, row=r_rsi, col=1)
    fig.update_yaxes(range=[0, 100], title_text="RSI", row=r_rsi, col=1)

    fig.add_trace(go.Bar(x=v.index, y=v["macd_hist"], name="Hist", marker_color=[UP if x >= 0 else DOWN for x in v["macd_hist"].fillna(0)], hoverinfo="skip"), r_macd, 1)
    fig.add_trace(go.Scatter(x=v.index, y=v["macd"], name="MACD", line=dict(color="#42a5f5", width=1.2)), r_macd, 1)
    fig.add_trace(go.Scatter(x=v.index, y=v["macd_signal"], name="Signal", line=dict(color="#ffa726", width=1.2), hoverinfo="skip"), r_macd, 1)
    fig.update_yaxes(title_text="MACD", row=r_macd, col=1)

    intraday = interval_min < 1440
    breaks = [dict(bounds=["sat", "mon"])]
    if intraday:
        o, c = cfg.data.session_open, cfg.data.session_close
        breaks.append(dict(bounds=[c[0] + c[1] / 60, o[0] + o[1] / 60], pattern="hour"))
    fig.update_xaxes(rangebreaks=breaks, rangeslider_visible=False)
    fig.update_yaxes(title_text=f"{cfg.data.name} ({cur})", row=1, col=1)
    _price_crosshair(fig)
    fig.update_layout(height=height, hovermode="x unified", hoverlabel=dict(font_size=11, namelength=-1), margin=dict(l=10, r=70, t=30, b=10),
                      legend=dict(orientation="h", y=1.03, font=dict(size=10)), uirevision="nifty",
                      xaxis_rangeslider_visible=False)
    return fig


def live_chart(d: pd.DataFrame, extra: pd.DataFrame, trail: pd.DataFrame | None, cfg: AppConfig, interval_min: int,
               levels=None, plan: TradePlan | None = None, plan_time=None, price: float | None = None,
               view_bars: int = 120, height: int = 640, minute_line: pd.DataFrame | None = None,
               five_line: pd.DataFrame | None = None) -> go.Figure:
    """Single-panel streaming chart. `extra` = tick-built candles after the last completed bar (last row = live).
    `minute_line` / `five_line` = 1-minute / 5-minute candles drawn as a close-price line with one marker per bar."""
    v = d.iloc[-view_bars:]
    has_vol = bool(d.attrs.get("has_volume"))
    rows, heights = (3, [0.62, 0.14, 0.24]) if has_vol else (2, [0.76, 0.24])
    r_rsi = rows
    fig = make_subplots(rows=rows, cols=1, shared_xaxes=True, vertical_spacing=0.02, row_heights=heights)
    fig.add_trace(go.Candlestick(x=v.index, open=v["Open"], high=v["High"], low=v["Low"], close=v["Close"], name=cfg.data.name,
                                 increasing_line_color=UP, decreasing_line_color=DOWN))
    live_idx = None
    if extra is not None and len(extra):
        done, live = extra.iloc[:-1], extra.iloc[-1:]
        if len(done):
            fig.add_trace(go.Candlestick(x=done.index, open=done["Open"], high=done["High"], low=done["Low"], close=done["Close"],
                                         name="Closing (from ticks)", increasing_line_color=UP, decreasing_line_color=DOWN, showlegend=False))
        fig.add_trace(go.Candlestick(x=live.index, open=live["Open"], high=live["High"], low=live["Low"], close=live["Close"],
                                     name="Live candle", increasing_line_color="#00e676", decreasing_line_color="#ff1744",
                                     increasing_line_width=3, decreasing_line_width=3,
                                     increasing_fillcolor="rgba(0,230,118,0.35)", decreasing_fillcolor="rgba(255,23,68,0.35)"))
        live_idx = live.index[0]
    for i, p in enumerate(cfg.indicators.ema_periods):
        fig.add_trace(go.Scatter(x=v.index, y=v[f"ema_{p}"], name=f"EMA {p}", line=dict(color=EMA_COLORS[i % 4], width=1.2), hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=v.index, y=v["vwap"], name="VWAP", line=dict(color="#e040fb", width=1.4, dash="dash"), hoverinfo="skip"))

    if trail is not None and len(trail):
        fig.add_trace(go.Scatter(x=trail.index, y=trail["price"], mode="lines", name="Ticks", line=dict(color="#90a4ae", width=1),
                                 hovertemplate="%{x|%H:%M:%S}  %{y:,.2f}<extra>tick</extra>"))
    if minute_line is not None and len(minute_line):
        m = minute_line[minute_line.index >= v.index[0]]
        fig.add_trace(go.Scatter(x=m.index + pd.offsets.Second(30), y=m["Close"], mode="lines+markers", name="1-min close",
                                 line=dict(color="#cfd8dc", width=1), marker=dict(size=3, color="#cfd8dc"),
                                 customdata=m[["Open", "High", "Low"]].to_numpy(),
                                 hovertemplate="%{x|%H:%M} (1 min)  O %{customdata[0]:,.2f}  H %{customdata[1]:,.2f}  L %{customdata[2]:,.2f}  "
                                               "C %{y:,.2f}<extra></extra>"))

    if five_line is not None and len(five_line):
        f5 = five_line[five_line.index >= v.index[0]]
        fig.add_trace(go.Scatter(x=f5.index + pd.offsets.Second(150), y=f5["Close"], mode="lines+markers", name="5-min close",
                                 line=dict(color="#26c6da", width=1.6), marker=dict(size=5, symbol="diamond", color="#26c6da"),
                                 customdata=f5[["Open", "High", "Low"]].to_numpy(),
                                 hovertemplate="%{x|%H:%M} (5 min)  O %{customdata[0]:,.2f}  H %{customdata[1]:,.2f}  L %{customdata[2]:,.2f}  "
                                               "C %{y:,.2f}<extra></extra>"))

    x_first = v.index[0]
    x_last = (live_idx if live_idx is not None else v.index[-1]) + pd.Timedelta(minutes=interval_min)
    if levels:
        lo, hi = v["Low"].min(), v["High"].max()
        pad = (hi - lo) * 0.2
        for lv in levels:
            if lo - pad <= lv.price <= hi + pad:
                col = "rgba(239,68,68,0.7)" if lv.kind == "resistance" else "rgba(34,197,94,0.7)"
                fig.add_shape(type="line", x0=x_first, x1=x_last, y0=lv.price, y1=lv.price, line=dict(color=col, width=1, dash="dashdot"))
                fig.add_annotation(x=x_last, y=lv.price, text=f"{'R' if lv.kind == 'resistance' else 'S'} {lv.price:,.2f}", showarrow=False,
                                   xanchor="left", font=dict(size=9, color=col))
    sg = v[v["signal"] != ""]
    for side, sym, col, nm in (("CE", "star-triangle-up", "#00e676", f"BUY {cfg.data.call_label}"),
                               ("PE", "star-triangle-down", "#ff1744", f"BUY {cfg.data.put_label}")):
        s = sg[sg["signal"] == side]
        if len(s):
            y = s["Low"] - 1.2 * s["atr"] if side == "CE" else s["High"] + 1.2 * s["atr"]
            fig.add_trace(go.Scatter(x=s.index, y=y, mode="markers+text", name=nm, text=[f"{nm} {x:.0f}" for x in s["sig_score"]],
                                     textposition="bottom center" if side == "CE" else "top center", textfont=dict(size=10, color=col),
                                     marker=dict(symbol=sym, size=14, color=col, line=dict(color="white", width=1))))
    if plan is not None and plan_time is not None:
        for nm, val, col in (("Entry", plan.entry, "#90a4ae"), ("SL", plan.stop, DOWN), ("T1", plan.t1, UP), ("T2", plan.t2, "#00e676")):
            fig.add_shape(type="line", x0=max(plan_time, x_first), x1=x_last, y0=val, y1=val, line=dict(color=col, width=1.5))
            fig.add_annotation(x=x_last, y=val, text=f"{nm} {val:,.2f}", showarrow=False, xanchor="left", font=dict(size=10, color=col))
    if price is not None:
        fig.add_shape(type="line", x0=x_first, x1=x_last, y0=price, y1=price, line=dict(color="#ffd54f", width=1, dash="dot"))
        fig.add_annotation(x=x_last, y=price, text=f"<b>{price:,.2f}</b>", showarrow=False, xanchor="left", bgcolor="#ffd54f",
                           font=dict(size=11, color="black"))

    if has_vol:
        fig.add_trace(go.Bar(x=v.index, y=v["Volume"], name="Volume", marker_color=[UP if c >= o else DOWN for o, c in zip(v["Open"], v["Close"])],
                             opacity=0.7, showlegend=False), 2, 1)
        fig.add_trace(go.Scatter(x=v.index, y=v["vol_ma"], name="Vol MA", line=dict(color="#ffa726", width=1), showlegend=False, hoverinfo="skip"), 2, 1)
        fig.update_yaxes(title_text="Volume", row=2, col=1)
    fig.add_trace(go.Scatter(x=v.index, y=v["rsi"], name="RSI", line=dict(color="#a78bfa", width=1.4), showlegend=False), r_rsi, 1)
    for lvl, col in ((cfg.signal.rsi_overbought, DOWN), (50, "#4b5365"), (cfg.signal.rsi_oversold, UP)):
        fig.add_hline(y=lvl, line_dash="dash", line_color=col, line_width=1, row=r_rsi, col=1)
    fig.update_yaxes(range=[0, 100], title_text="RSI", row=r_rsi, col=1)

    breaks = [dict(bounds=["sat", "mon"])]
    if interval_min < 1440:
        o, c = cfg.data.session_open, cfg.data.session_close
        breaks.append(dict(bounds=[c[0] + c[1] / 60, o[0] + o[1] / 60], pattern="hour"))
    fig.update_xaxes(rangebreaks=breaks, rangeslider_visible=False, tickformat="%H:%M<br>%d %b", showspikes=True, spikemode="across",
                     spikethickness=1, spikedash="dot")
    fig.update_yaxes(title_text=f"{cfg.data.name} ({cfg.data.currency})", side="left", row=1, col=1)
    _price_crosshair(fig)
    fig.update_layout(height=height, hovermode="x unified", hoverlabel=dict(font_size=11, namelength=-1), margin=dict(l=10, r=90, t=20, b=10), uirevision="livegraph",
                      legend=dict(orientation="h", y=1.04, font=dict(size=10)), xaxis_rangeslider_visible=False, transition=dict(duration=0))
    return fig


def oi_chart(snap, width_strikes: int = 10) -> go.Figure:
    df = snap.df
    df = df[(df.index >= snap.atm - width_strikes * snap.step) & (df.index <= snap.atm + width_strikes * snap.step)]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=df.index, y=df["ce_oi"], name="Call OI", marker_color=DOWN))
    fig.add_trace(go.Bar(x=df.index, y=df["pe_oi"], name="Put OI", marker_color=UP))
    fig.add_vline(x=snap.spot, line_dash="dash", line_color="#ffa726", annotation_text=f"Spot {snap.spot:,.0f}")
    fig.update_layout(barmode="group", height=340, margin=dict(l=10, r=10, t=30, b=10), xaxis_title="Strike",
                      yaxis_title="Open interest", legend=dict(orientation="h", y=1.1))
    return fig


def equity_chart(eq: pd.DataFrame, capital: float, currency: str = "₹") -> go.Figure:
    fig = go.Figure(go.Scatter(x=eq["time"], y=eq["equity"], mode="lines+markers", line=dict(color=UP, width=2), name="Equity"))
    fig.add_hline(y=capital, line_dash="dot", line_color="gray")
    fig.update_layout(height=340, margin=dict(l=10, r=10, t=30, b=10), yaxis_title=f"Equity ({currency})", title="Simulated equity curve")
    return fig
