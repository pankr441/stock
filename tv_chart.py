"""TradingView-style live chart (TradingView Lightweight Charts, Apache-2.0, vendored in assets/).

Python only prepares data; `assets/tv_chart.js` draws it. Compared with the Plotly chart this gives a free-moving
crosshair with the exact price shown on the axis, an OHLC readout, a coloured last-price tag, and in-place updates.
"""
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from candlestick_patterns import pattern_catalog
from chart_patterns import CHART_PATTERNS, picture as chart_picture
from config import AppConfig
from risk_management import TradePlan
from signal_engine import STRAT_TAG_SCORE

_ASSETS = Path(__file__).parent / "assets"
_TAG_FILE = Path(__file__).parent / "data" / "strat_tags.json"
UP, DOWN, FLAT = "#22c55e", "#ef4444", "#94a3b8"
CALL, PUT = "#00b386", "#eb5b3c"          # same colours as the call and put cards, so one side is one colour
EMA_COLORS = ["#f5b942", "#38bdf8", "#a78bfa", "#8d6e63"]
MAX_BARS = 450
MAX_MINUTES = 1125                  # about three sessions of 1-minute bars (older bars fall back to the candle's own values)

_component = None
_js_mtime = None


def _renderer():
    global _component, _js_mtime
    code_path = _ASSETS / "tv_chart.js"
    mtime = code_path.stat().st_mtime
    if _component is None or mtime != _js_mtime:
        lib = (_ASSETS / "lightweight-charts.standalone.js").read_text(encoding="utf-8")
        code = code_path.read_text(encoding="utf-8")
        _js_mtime = mtime
        # New name so a JS fix reaches the browser without restarting Streamlit.
        _component = st.components.v2.component(f"tv_live_chart_{int(mtime)}", js=lib + "\n" + code)
    return _component


def _secs(idx: pd.DatetimeIndex) -> list[int]:
    """Exchange wall-clock time as epoch seconds (the chart prints them as-is, so the axis shows exchange time)."""
    return pd.DatetimeIndex(idx).as_unit("s").asi8.tolist()


def keep_strat_labels(saved: dict, fresh: list[dict]) -> dict:
    """Union of tags already shown and tags found now. A later score change must not delete one."""
    out = {int(k): dict(v) for k, v in saved.items()}
    for lb in fresh:
        out[int(lb["t"])] = dict(lb)
    return out


def _side_n(text: str) -> tuple[str, int]:
    raw = str(text).upper().split()
    side = "BUY" if "BUY" in raw else "SELL"
    n = int(raw[-1]) if raw and raw[-1].isdigit() else 1
    return side, n


def chart_calls(labels: list[dict], interval_min: int) -> list[dict]:
    """One chip each time the call flips. The number is how many strategies agree, and a repeat keeps the higher count."""
    gap = max(int(interval_min), 1) * 60 * 12
    out, last_side, last_t = [], None, None
    for lb in sorted((dict(x) for x in labels), key=lambda x: int(x["t"])):
        side, n = _side_n(lb.get("text", ""))
        t = int(lb["t"])
        if side == last_side and last_t is not None and t - last_t <= gap:
            shown = _side_n(out[-1]["text"])[1]
            if n > shown:
                out[-1]["text"] = f"{side} {n}"
            continue
        last_side, last_t = side, t
        lb["text"] = f"{side} {n}"
        lb["color"] = CALL if side == "BUY" else PUT
        out.append(lb)
    return out


def _stick_strat_labels(chart_key: str, fresh: list[dict]) -> list[dict]:
    try:
        book = json.loads(_TAG_FILE.read_text(encoding="utf-8")) if _TAG_FILE.exists() else {}
    except (OSError, ValueError):
        book = {}
    if not isinstance(book, dict):
        book = {}
    saved = book.get(chart_key) if isinstance(book.get(chart_key), dict) else {}
    kept = keep_strat_labels(saved, fresh)
    if kept != {int(k): v for k, v in saved.items()}:
        book[chart_key] = {str(k): v for k, v in kept.items()}
        try:
            _TAG_FILE.parent.mkdir(exist_ok=True)
            _TAG_FILE.write_text(json.dumps(book), encoding="utf-8")
        except OSError:
            pass
    return list(kept.values())


def _points(index: pd.DatetimeIndex, values: pd.Series, nd: int = 4) -> list[list]:
    ok = values.notna().to_numpy()
    return [[t, round(float(v), nd)] for t, v, k in zip(_secs(index), values.to_numpy(), ok) if k]


def chart_show(prefix: str, ema_periods, *, expander: bool = True) -> dict:
    """One checkbox per thing drawn on the chart. All start on; untick to hide that one."""
    def body() -> dict:
        layers = [f"EMA {p}" for p in ema_periods] + [
            "VWAP", "Volume", "RSI", "Candle patterns", "Support / resistance", "Trade plan", "Buy arrows", "BUY / SELL", "Last price"]
        show: dict = {}
        cols = st.columns(5)
        for i, name in enumerate(layers):
            key = f"{prefix}_on_{name}"
            if key not in st.session_state:
                st.session_state[key] = True
            show[name] = cols[i % 5].checkbox(name, key=key)
        return show

    if not expander:
        return body()
    with st.expander("Show on chart"):
        return body()


def apply_chart_show(payload: dict, show: dict | None) -> dict:
    """Drop whatever the user unticked. `show` None leaves the chart unchanged."""
    if not show:
        payload["show_sig"] = ""
        return payload
    def on(name: str) -> bool:
        return bool(show.get(name, True))

    payload["lines"] = [ln for ln in payload["lines"] if on(ln["name"])]
    if not on("Volume"):
        payload["has_volume"] = False
        payload["volume"] = []
    if not on("RSI"):
        payload["has_rsi"] = False
        payload["rsi"] = []
    if not on("Buy arrows"):
        payload["markers"] = []
    if not on("Last price"):
        payload["last_price"] = None
    if not on("Candle patterns"):
        payload["labels"] = [lb for lb in payload["labels"] if lb.get("kind") != "pat"]
    if not on("BUY / SELL"):
        payload["labels"] = [lb for lb in payload["labels"] if lb.get("kind") != "strat"]
    for inf in payload["info"].values():
        if "pat" in inf and not on("Candle patterns"):
            inf.pop("pat")
        if "strat" in inf and not on("BUY / SELL"):
            inf.pop("strat")
        if "sig" in inf and not on("Buy arrows"):
            inf.pop("sig")
    payload["levels"] = [lv for lv in payload["levels"]
                         if not (lv.get("title") in ("R", "S") and not on("Support / resistance"))
                         and not (lv.get("title") in ("Entry", "SL", "T1", "T2") and not on("Trade plan"))]
    payload["show_sig"] = ",".join(k for k, v in show.items() if not v)
    return payload


def tv_payload(d: pd.DataFrame, extra: pd.DataFrame | None, cfg: AppConfig, interval_min: int, levels=None, plan: TradePlan | None = None,
               plan_time=None, price: float | None = None, prev_close: float | None = None, view_bars: int = 120,
               height: int = 700, minutes: pd.DataFrame | None = None, marker_df: pd.DataFrame | None = None, readout_min: int = 1,
               quote_url: str = "", index_symbol: str = "", show: dict | None = None) -> dict:
    v = d.iloc[-MAX_BARS:]
    ohlc = v[["Open", "High", "Low", "Close"]]
    if extra is not None and len(extra):
        e = extra[["Open", "High", "Low", "Close"]]
        ohlc = pd.concat([ohlc, e[e.index > v.index[-1]]])
    ohlc = ohlc.dropna()
    min_rows = []
    if minutes is not None and len(minutes) and interval_min > readout_min:   # lets the readout show the exact minute / 5-minute bar under the mouse
        m = minutes[["Open", "High", "Low", "Close"]].dropna()
        m = m[m.index >= ohlc.index[0]].iloc[-MAX_MINUTES:]
        min_rows = [[t, round(o, 4), round(h, 4), round(l, 4), round(c, 4)] for t, (o, h, l, c) in zip(_secs(m.index), m.to_numpy(dtype=float))]
    has_vol = bool(d.attrs.get("has_volume"))
    session_min = (cfg.data.session_close[0] * 60 + cfg.data.session_close[1]) - (cfg.data.session_open[0] * 60 + cfg.data.session_open[1])

    lines = [dict(name=f"EMA {p}", color=EMA_COLORS[i % 4], width=1.2, dash=False, points=_points(v.index, v[f"ema_{p}"]))
             for i, p in enumerate(cfg.indicators.ema_periods)]
    lines.append(dict(name="VWAP", color="#e040fb", width=1.4, dash=True, points=_points(v.index, v["vwap"])))

    markers = []
    src = marker_df if marker_df is not None else v
    sg = src[src["signal"] != ""]
    for side, shape, col, pos, label in (("CE", "arrowUp", CALL, "belowBar", cfg.data.call_label), ("PE", "arrowDown", PUT, "aboveBar", cfg.data.put_label)):
        s = sg[sg["signal"] == side]
        if marker_df is None:
            times, scores = _secs(s.index), s["sig_score"].tolist()
        else:                       # chart candles differ from the signal's: put each marker on the chart candle that contains the signal bar
            at = ohlc.index.searchsorted(s.index, side="right") - 1
            ok = at >= 0
            times, scores = _secs(ohlc.index[at[ok]]), s["sig_score"].to_numpy()[ok].tolist()
        markers += [dict(t=t, pos=pos, color=col, shape=shape, text=f"BUY {label} {sc:.0f}") for t, sc in dict(zip(times, scores)).items()]
    markers.sort(key=lambda m: m["t"])

    # Candle info for the hover readout, plus text labels for the chart (laid out without overlap by the chart code).
    info: dict[int, dict] = {}
    labels: list[dict] = []
    if marker_df is None:
        for name, (direction, _, text) in pattern_catalog().items():
            col = f"p_{name}"
            if col not in src:
                continue
            hit = src[src[col].fillna(False).astype(bool)]
            color = UP if direction == "bull" else DOWN if direction == "bear" else FLAT
            for t in _secs(hit.index):
                info.setdefault(t, {}).setdefault("pat", []).append([name, direction, text])
                labels.append(dict(t=t, side="dn" if direction == "bull" else "up", text=name, color=color, kind="pat", tip=text))
    for row_t, r in (zip(_secs(sg.index), sg.itertuples()) if marker_df is None else []):
        info.setdefault(row_t, {})["sig"] = [r.signal, round(float(r.sig_score), 0), round(float(r.sig_entry), 2), round(float(r.sig_stop), 2),
                                             round(float(r.sig_t1), 2), round(float(r.sig_t2), 2)]
    markers.sort(key=lambda m: m["t"])

    # Strategy consensus: a "STRAT BUY n" / "STRAT SELL n" tag where n strategies agree and the consensus first reaches +/- STRAT_TAG_SCORE.
    # Once a tag has been shown on a candle it stays there, even if a later refresh no longer calls that candle the crossing bar.
    if marker_df is None and "strat_score" in src:
        sc = src["strat_score"].fillna(0.0)
        fresh = []
        for side, hit, tag, color, where in (("buy", (sc >= STRAT_TAG_SCORE) & (sc.shift(1) < STRAT_TAG_SCORE), "STRAT BUY", CALL, "dn"),
                                             ("sell", (sc <= -STRAT_TAG_SCORE) & (sc.shift(1) > -STRAT_TAG_SCORE), "STRAT SELL", PUT, "up")):
            sel = src[hit.to_numpy()]
            for t, n in zip(_secs(sel.index), sel[f"strat_{side}_n"]):
                fresh.append(dict(t=int(t), side=where, text=f"{tag} {int(n)}", color=color, kind="strat"))
        on_chart = set(_secs(ohlc.index))
        stuck = [lb for lb in _stick_strat_labels(f"{cfg.data.market}|{cfg.data.name}|{interval_min}", fresh) if int(lb["t"]) in on_chart]
        labels.extend(chart_calls(stuck, interval_min))
        has = src[(src["strat_buy_n"] > 0) | (src["strat_sell_n"] > 0)]
        for t, b, s_, sc_ in zip(_secs(has.index), has["strat_buy_n"], has["strat_sell_n"], has["strat_score"]):
            info.setdefault(t, {})["strat"] = [int(b), int(s_), round(float(sc_), 0)]
    markers.sort(key=lambda m: m["t"])

    # The newest BUY CE / BUY PE arrow is flagged so the chart can make it blink (pattern markers never start with "BUY ").
    for m in reversed(markers):
        if m["text"].startswith("BUY "):
            m["latest"] = True
            break

    out_levels = []
    if levels:
        lo, hi = float(v["Low"].min()), float(v["High"].max())
        pad = (hi - lo) * 0.2
        for lv in levels:
            if lo - pad <= lv.price <= hi + pad:
                res = lv.kind == "resistance"
                out_levels.append(dict(price=float(lv.price), color="rgba(239,68,68,.75)" if res else "rgba(34,197,94,.75)", style=2,
                                       title=f"{'R' if res else 'S'}", axis=False))
    if plan is not None and plan_time is not None:
        for nm, val, col in (("Entry", plan.entry, "#90a4ae"), ("SL", plan.stop, DOWN), ("T1", plan.t1, UP), ("T2", plan.t2, "#00e676")):
            out_levels.append(dict(price=float(val), color=col, style=0, title=nm, axis=True, width=1))

    last = price if price is not None else float(ohlc["Close"].iloc[-1])
    ref = prev_close if prev_close else float(ohlc["Open"].iloc[0])
    vol = []
    if has_vol:
        vol = [[t, float(x), bool(c >= o)] for t, x, o, c in zip(_secs(v.index), v["Volume"].fillna(0), v["Open"], v["Close"])]
    payload = dict(
        sig=f"{cfg.data.market}|{cfg.data.name}|{interval_min}|{has_vol}|{len(lines)}|{readout_min}",
        title=f"{cfg.data.name} · {interval_min if interval_min < 60 else interval_min // 60}{'m' if interval_min < 60 else 'h'} · {cfg.data.tz_label}",
        height=height, view_bars=int(view_bars), bars_per_day=int(session_min // interval_min), interval_min=int(interval_min), minutes=min_rows,
        readout_min=int(readout_min),
        candles=[[t, round(o, 4), round(h, 4), round(l, 4), round(c, 4)] for t, (o, h, l, c) in zip(_secs(ohlc.index), ohlc.to_numpy(dtype=float))],
        volume=vol, has_volume=has_vol, lines=lines, has_rsi=True, rsi=_points(v.index, v["rsi"], 2),
        rsi_levels=[[cfg.signal.rsi_overbought, DOWN], [50, "#4b5365"], [cfg.signal.rsi_oversold, UP]],
        markers=markers, labels=labels, info=info, levels=out_levels, last_price=float(last), last_color=UP if last >= ref else DOWN,
        quote_url=quote_url, index_symbol=index_symbol, prev_close=float(prev_close or 0),
        session_open_min=int(cfg.data.session_open[0] * 60 + cfg.data.session_open[1]),
        session_close_min=int(cfg.data.session_close[0] * 60 + cfg.data.session_close[1]),
        tz_offset=int(datetime.now(ZoneInfo(cfg.data.tz)).utcoffset().total_seconds()),
    )
    apply_chart_show(payload, show)
    payload["range_key"] = f"{cfg.data.market}|{cfg.data.name}|{interval_min}|{readout_min}"
    payload["sig"] = f"{payload['range_key']}|{int(payload['has_volume'])}|{int(payload['has_rsi'])}|{payload.get('show_sig', '')}"
    return payload


def pattern_read(name: str) -> tuple[str, str, str, str]:
    """(lean, what it is, what comes next, net prediction). Empty lean if the name is unknown."""
    spec = pattern_catalog().get(name)
    if spec is None:
        return "", "", "", ""
    direction, _, text = spec
    what, _, nxt = text.partition(" Next: ")
    what = what.removeprefix("What: ").strip()
    nxt = nxt.strip()
    lean = {"bull": "Bullish", "bear": "Bearish"}.get(direction, "Indecision")
    if name in CHART_PATTERNS and direction == "bull":
        net = "Buy a call. Price closed outside the shape. It can still fail."
    elif name in CHART_PATTERNS:
        net = "Buy a put. Price closed outside the shape. It can still fail."
    elif direction == "bull":
        net = "Buy a call, but only after the next candle closes the right way. It can still fail."
    elif direction == "bear":
        net = "Buy a put, but only after the next candle closes the right way. It can still fail."
    else:
        net = "Do not trade this shape. Wait until a later candle leaves it."
    return lean, what, nxt, net


# Each picture is a few candles: (open, high, low, close) on a 0–100 scale, 100 at the top.
_C = tuple[float, float, float, float]
_SHAPES: dict[str, tuple[_C, ...]] = {
    "Hammer": ((68, 78, 8, 74),),
    "Hanging Man": ((68, 78, 8, 74),),
    "Inverted Hammer": ((22, 90, 16, 30),),
    "Shooting Star": ((24, 92, 16, 32),),
    "Dragonfly Doji": ((84, 88, 8, 84),),
    "Gravestone Doji": ((16, 92, 12, 16),),
    "Standard Doji": ((50, 76, 24, 50),),
    "Long-Legged Doji": ((50, 94, 6, 50),),
    "Spinning Top": ((44, 78, 22, 56),),
    "Bullish Marubozu": ((14, 90, 12, 88),),
    "Bearish Marubozu": ((88, 90, 12, 14),),
    "Bullish Belt Hold": ((12, 88, 12, 84),),
    "Bearish Belt Hold": ((88, 88, 14, 16),),
    "Bullish Engulfing": ((62, 72, 40, 46), (40, 84, 32, 78)),
    "Bearish Engulfing": ((36, 58, 30, 52), (58, 70, 18, 24)),
    "Piercing Pattern": ((72, 82, 28, 36), (26, 70, 20, 58)),
    "Dark Cloud Cover": ((28, 40, 20, 74), (80, 88, 36, 46)),
    "Bullish Harami": ((78, 88, 18, 26), (40, 52, 34, 48)),
    "Bearish Harami": ((22, 34, 16, 80), (46, 58, 40, 44)),
    "Tweezer Bottom": ((64, 74, 18, 34), (28, 66, 18, 60)),
    "Bearish Tweezer Top": ((32, 84, 28, 64), (70, 84, 36, 42)),
    "Bullish Kicker": ((70, 80, 28, 34), (46, 92, 44, 86)),
    "Bearish Kicker": ((30, 42, 22, 72), (22, 28, 8, 12)),
    "Meeting Lines": ((76, 86, 18, 30), (16, 42, 10, 30)),
    "Bullish Separating Lines": ((62, 72, 30, 38), (62, 86, 56, 80)),
    "Morning Star": ((74, 84, 26, 34), (42, 50, 34, 44), (36, 82, 30, 76)),
    "Evening Star": ((26, 38, 18, 72), (64, 74, 56, 66), (70, 78, 22, 28)),
    "Three White Soldiers": ((20, 46, 16, 42), (38, 66, 34, 62), (56, 88, 52, 84)),
    "Three Black Crows": ((80, 86, 54, 58), (60, 66, 34, 38), (40, 46, 14, 18)),
    "Three Inside Up": ((76, 86, 22, 30), (40, 58, 34, 54), (48, 88, 44, 82)),
    "Three Inside Down": ((24, 36, 16, 78), (46, 62, 40, 48), (52, 58, 14, 20)),
    "Three Outside Up": ((58, 68, 34, 42), (36, 76, 30, 72), (64, 90, 58, 86)),
    "Three Outside Down": ((40, 52, 32, 64), (68, 76, 24, 30), (36, 42, 12, 16)),
    "Bullish Abandoned Baby": ((72, 82, 40, 46), (26, 34, 16, 26), (48, 86, 46, 80)),
    "Bearish Abandoned Baby": ((28, 40, 18, 70), (74, 86, 68, 74), (52, 58, 14, 20)),
    "Bearish Doji Star": ((28, 40, 18, 72), (78, 90, 66, 78)),
    "Upside Gap Two Crows": ((26, 38, 16, 64), (72, 82, 58, 66), (78, 86, 50, 58)),
    "Bullish Three-Line Strike": ((22, 42, 18, 38), (36, 58, 32, 54), (50, 74, 46, 70), (78, 84, 16, 20)),
    "Bearish Three-Line Strike": ((78, 84, 58, 62), (64, 70, 42, 46), (50, 56, 26, 30), (22, 84, 16, 80)),
    "Rising Three Methods": ((18, 72, 14, 68), (58, 66, 42, 48), (52, 60, 38, 44), (46, 54, 34, 40), (40, 90, 36, 86)),
    "Falling Three Methods": ((82, 88, 30, 34), (46, 58, 40, 50), (50, 62, 44, 54), (54, 66, 48, 58), (62, 70, 12, 16)),
    "Mat Hold": ((16, 62, 12, 58), (70, 78, 52, 56), (64, 72, 50, 54), (60, 68, 48, 52), (48, 90, 44, 86)),
    "Bearish Mat Hold": ((84, 90, 36, 40), (48, 62, 32, 42), (44, 58, 30, 38), (40, 54, 28, 36), (52, 60, 12, 16)),
    "Concealing Baby Swallow": ((78, 88, 40, 46), (62, 72, 24, 30), (36, 44, 16, 28), (48, 70, 12, 18)),
    "Ladder Bottom": ((78, 88, 52, 56), (60, 68, 36, 40), (44, 52, 20, 24), (30, 36, 18, 26), (34, 82, 28, 76)),
}


def pattern_svg(name: str) -> str:
    """A small picture of the pattern. Swing names draw the shape. Others draw candles."""
    drawn = chart_picture(name)
    if drawn:
        return drawn
    candles = _SHAPES.get(name) or ((40, 70, 24, 58),)
    n = len(candles)
    width, height, pad = 24 + n * 34, 150, 10
    inner = height - 2 * pad
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="100%" height="{height}" viewBox="0 0 {width} {height}">',
             f'<rect width="{width}" height="{height}" fill="#151a24"/>']
    gap = (width - 2 * pad) / n
    body_w = min(18, gap * 0.55)
    for i, (o, h, l, c) in enumerate(candles):
        up = c >= o
        color = "#22c55e" if up else "#ef4444"
        cx = pad + gap * i + gap / 2

        def y(px: float, inner: float = inner) -> float:
            return pad + (100 - px) / 100 * inner

        top, bot = y(max(o, c)), y(min(o, c))
        if bot - top < 2:
            top, bot = (top + bot) / 2 - 1, (top + bot) / 2 + 1
        parts.append(f'<line x1="{cx:.1f}" y1="{y(h):.1f}" x2="{cx:.1f}" y2="{y(l):.1f}" stroke="{color}" stroke-width="2"/>')
        parts.append(f'<rect x="{cx - body_w / 2:.1f}" y="{top:.1f}" width="{body_w:.1f}" height="{bot - top:.1f}" fill="{color}" rx="1"/>')
    parts.append("</svg>")
    return "".join(parts)


def pattern_state_key(chart_key: str) -> str:
    return f"_pat_{chart_key}"


def render_pattern_info(name: str, picked: dict | None = None) -> None:
    """Picture plus a short read. `picked` adds the candle time and the strategy count."""
    lean, what, nxt, net = pattern_read(name)
    if not lean:
        st.caption("That pattern is not in the list.")
        return
    svg = pattern_svg(name)
    components.html(
        f'<body style="margin:0;background:#151a24;overflow:hidden">{svg}</body>',
        height=150, scrolling=False)
    when = ""
    if picked and picked.get("name") == name and picked.get("t"):
        when = datetime.fromtimestamp(int(picked["t"]), tz=ZoneInfo("UTC")).strftime("%d %b %H:%M")
    shown = {"Bullish": "Up", "Bearish": "Down"}.get(lean, "Wait")
    st.caption(shown + (f" · candle {when}" if when else ""))
    if name in CHART_PATTERNS:
        st.caption("Dashed lines are the shape. The coloured line is price. The dot is the break.")
    else:
        st.caption("A green candle closed up. A red candle closed down.")
    st.markdown("**The shape**")
    st.write(what)
    st.markdown("**What you wait for**")
    st.write(nxt)
    st.markdown("**Call or put**")
    st.write(net)
    if not picked or picked.get("name") != name:
        return
    strat = picked.get("strat")
    if isinstance(strat, (list, tuple)) and len(strat) >= 3:
        nb, ns = int(strat[0]), int(strat[1])
        side = "a call" if nb > ns else "a put" if ns > nb else "neither"
        st.caption(f"On this candle, {nb} strategies say buy and {ns} say sell. That leans toward {side}.")
    sig = picked.get("sig")
    if isinstance(sig, (list, tuple)) and sig:
        side = "a call" if sig[0] == "CE" else "a put"
        st.caption(f"The full setup on this candle was buy {side}. Score {float(sig[1]):.0f}.")


def render_tv_chart(payload: dict, key: str = "tv_live") -> None:
    result = _renderer()(key=key, data=payload, on_pattern_change=lambda: None)
    picked = getattr(result, "pattern", None) if result is not None else None
    if isinstance(picked, dict) and picked.get("name") in pattern_catalog():
        st.session_state[pattern_state_key(key)] = picked
