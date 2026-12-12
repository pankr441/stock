"""Plotly chart builders."""
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def price_chart(df, ticker: str, currency: str = "₹") -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Candlestick(
        x=df.index, open=df["Open"], high=df["High"], low=df["Low"], close=df["Close"],
        name="Price", increasing_line_color="#26a69a", decreasing_line_color="#ef5350"))
    fig.add_trace(go.Scatter(x=df.index, y=df["BB_Upper"], name="BB Upper",
                             line=dict(color="rgba(150,150,150,0.8)", width=1, dash="dot")))
    fig.add_trace(go.Scatter(x=df.index, y=df["BB_Lower"], name="BB Lower", fill="tonexty",
                             fillcolor="rgba(150,150,150,0.12)",
                             line=dict(color="rgba(150,150,150,0.8)", width=1, dash="dot")))
    fig.add_trace(go.Scatter(x=df.index, y=df["SMA_20"], name="SMA 20",
                             line=dict(color="#ffa726", width=1.5)))
    fig.add_trace(go.Scatter(x=df.index, y=df["SMA_50"], name="SMA 50",
                             line=dict(color="#42a5f5", width=1.5)))
    fig.update_layout(title=f"{ticker} - Price, SMA 20/50 & Bollinger Bands",
                      yaxis_title=f"Price ({currency})", xaxis_rangeslider_visible=False,
                      height=520, hovermode="x unified", legend=dict(orientation="h", y=1.02))
    return fig


def volume_rsi_chart(df) -> go.Figure:
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.05,
                        row_heights=[0.3, 0.4, 0.3],
                        subplot_titles=("Volume", "RSI (14)", "MACD (12, 26, 9)"))
    colors = ["#26a69a" if c >= o else "#ef5350" for o, c in zip(df["Open"], df["Close"])]
    fig.add_trace(go.Bar(x=df.index, y=df["Volume"], marker_color=colors, name="Volume"), 1, 1)

    fig.add_trace(go.Scatter(x=df.index, y=df["RSI"], name="RSI",
                             line=dict(color="#ab47bc", width=1.5)), 2, 1)
    for level, color in ((70, "#ef5350"), (30, "#26a69a")):
        fig.add_hline(y=level, line_dash="dash", line_color=color, row=2, col=1)
    fig.update_yaxes(range=[0, 100], row=2, col=1)

    fig.add_trace(go.Bar(x=df.index, y=df["MACD_Hist"], name="Histogram",
                         marker_color="rgba(150,150,150,0.6)"), 3, 1)
    fig.add_trace(go.Scatter(x=df.index, y=df["MACD"], name="MACD",
                             line=dict(color="#42a5f5", width=1.3)), 3, 1)
    fig.add_trace(go.Scatter(x=df.index, y=df["MACD_Signal"], name="Signal",
                             line=dict(color="#ffa726", width=1.3)), 3, 1)
    fig.update_layout(height=620, showlegend=False, hovermode="x unified")
    return fig


def live_candle_chart(df, name: str, intraday: bool, prev_close=None, height: int = 360,
                      session=((9, 15), (15, 30)), currency: str = "₹") -> go.Figure:
    """Compact candlestick + volume panel used in the live watchlist grid."""
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.02,
                        row_heights=[0.78, 0.22])
    fig.add_trace(go.Candlestick(
        x=df.index, open=df["Open"], high=df["High"], low=df["Low"], close=df["Close"],
        name=name, increasing_line_color="#26a69a", decreasing_line_color="#ef5350"), 1, 1)
    if len(df) >= 20:
        fig.add_trace(go.Scatter(x=df.index, y=df["Close"].rolling(20).mean(), name="SMA 20",
                                 line=dict(color="#ffa726", width=1)), 1, 1)
    if prev_close and intraday:
        fig.add_hline(y=prev_close, line_dash="dot", line_color="rgba(150,150,150,0.8)",
                      annotation_text="Prev close", row=1, col=1)
    colors = ["#26a69a" if c >= o else "#ef5350" for o, c in zip(df["Open"], df["Close"])]
    fig.add_trace(go.Bar(x=df.index, y=df["Volume"], marker_color=colors, name="Volume"), 2, 1)

    breaks = [dict(bounds=["sat", "mon"])]
    if intraday:  # hide nights so candles from consecutive sessions sit together
        (oh, om), (ch, cm) = session
        breaks.append(dict(bounds=[ch + cm / 60, oh + om / 60], pattern="hour"))
    fig.update_xaxes(rangebreaks=breaks, rangeslider_visible=False)
    fig.update_layout(title=dict(text=name, x=0.01), height=height, showlegend=False,
                      margin=dict(l=10, r=10, t=40, b=10), hovermode="x unified",
                      xaxis_rangeslider_visible=False, uirevision=name)
    fig.update_yaxes(title_text=currency, row=1, col=1)
    return fig


def backtest_chart(tf) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=tf.index, y=tf["Strategy_Cum"] * 100, name="ML Strategy",
                             line=dict(color="#26a69a", width=2)))
    fig.add_trace(go.Scatter(x=tf.index, y=tf["BuyHold_Cum"] * 100, name="Buy & Hold",
                             line=dict(color="#ffa726", width=2)))
    fig.update_layout(title="Out-of-sample cumulative return", yaxis_title="Return (%)",
                      height=380, hovermode="x unified", legend=dict(orientation="h", y=1.1))
    return fig
