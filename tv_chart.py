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

from candlestick_patterns import PATTERNS, active_patterns
from config import AppConfig
from risk_management import TradePlan
from signal_engine import STRAT_TAG_SCORE

_ASSETS = Path(__file__).parent / "assets"
_TAG_FILE = Path(__file__).parent / "data" / "strat_tags.json"
UP, DOWN = "#22c55e", "#ef4444"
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


def tv_payload(d: pd.DataFrame, extra: pd.DataFrame | None, cfg: AppConfig, interval_min: int, levels=None, plan: TradePlan | None = None,
               plan_time=None, price: float | None = None, prev_close: float | None = None, view_bars: int = 120,
               height: int = 700, minutes: pd.DataFrame | None = None, marker_df: pd.DataFrame | None = None, readout_min: int = 1,
               quote_url: str = "", index_symbol: str = "") -> dict:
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
    pat_names = ([(n, direction == "bull") for n, (direction, _, _) in PATTERNS.items() if n in active_patterns(cfg.patterns) and f"p_{n}" in src]
                 if marker_df is None else [])
    for name, bull in pat_names:
        hit = src[src[f"p_{name}"].fillna(False).astype(bool)]
        for t in _secs(hit.index):
            info.setdefault(t, {}).setdefault("pat", []).append([name, bull])
            labels.append(dict(t=t, side="dn" if bull else "up", text=name, color=UP if bull else DOWN, kind="pat"))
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
    return dict(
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


def render_tv_chart(payload: dict, key: str = "tv_live") -> None:
    _renderer()(key=key, data=payload)
