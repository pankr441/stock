"""Reusable terminal-style components. Pages call these so the look stays consistent and no HTML is duplicated."""
import math
import re

import streamlit as st

import options_chain as oc
from data_provider import now_local
from ui_kit import esc, kpi, md, pill

_FEED_TONE = {"LIVE": "up", "QUIET": "warn", "DELAYED": "warn", "CONNECTING": "warn", "ERROR": "flat", "CLOSED": "flat", "HISTORICAL": "flat"}
_MOOD_TONE = {"Bullish": "up", "Bearish": "down", "Sideways": "flat"}


def bold(text: str) -> str:
    """Escape, then turn **x** into <b>x</b>."""
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", esc(text))


# ----------------------------------------------------------------------------- metric card
def render_metric_card(col, label: str, value: str, sub: str = "", tone: str = "", bar: float | None = None) -> None:
    """One KPI card. tone: up | down | flat | warn (colours the value)."""
    kpi(col, label, value, sub, tone, bar)


def render_metric_row(items: list[tuple], gap: str = "small") -> None:
    """items = [(label, value, sub, tone), ...] laid out as equal cards."""
    cols = st.columns(len(items), gap=gap)
    for col, it in zip(cols, items):
        render_metric_card(col, *it)


# ----------------------------------------------------------------------------- ticker bar
def render_market_status(cfg, a, price: float, prev_close: float, status: str, detail: str, is_open: bool, arrow: str = "") -> None:
    """Top bar: instrument, price, change, day range, market status, trend, data feed and last-updated time."""
    cur = cfg.data.currency
    chg_pts = price - prev_close if prev_close else 0.0
    chg_pct = (price / prev_close - 1) * 100 if prev_close else a.day_change_pct
    tone = "up" if chg_pts >= 0 else "down"
    glyph = "▲" if chg_pts >= 0 else "▼"
    s, mood = a.state, a.state["label"]
    kind = "INDEX" if cfg.data.yahoo_symbol.startswith("^") else "STOCK / ETF"
    exch = "NSE" if cfg.data.market == "IN" else "NYSE · NASDAQ"
    ohlc = (f'<div class="ohlc"><b>O</b>{s["day_open"]:,.2f} <b>H</b>{s["day_high"]:,.2f} <b>L</b>{s["day_low"]:,.2f} '
            f'<b>Prev close</b>{prev_close:,.2f}</div>')
    mkt = pill("MARKET OPEN", "up") if is_open else pill("MARKET CLOSED", "flat")
    md(f'<div class="tb"><div><div class="nm">{esc(cfg.data.name)} {pill(f"{exch} · {kind}", "acc")}</div>'
       f'<div class="px"><span class="price">{esc(cur)}{price:,.2f}{(" " + arrow) if arrow else ""}</span>'
       f'<span class="chg {tone}">{glyph} {chg_pts:+,.2f} ({chg_pct:+.2f}%)</span></div>{ohlc}</div>'
       f'<div class="cells">'
       f'<div class="cell"><div class="k">Market</div>{mkt}</div>'
       f'<div class="cell"><div class="k">Trend today</div>{pill(mood.upper(), _MOOD_TONE.get(mood, "flat"))}</div>'
       f'<div class="cell"><div class="k">Data feed</div>{pill(status, _FEED_TONE.get(status, "flat"))}<div class="d">{esc(detail)}</div></div>'
       f'<div class="cell"><div class="k">Last updated</div><div style="font-weight:700;font-variant-numeric:tabular-nums">'
       f'{now_local(cfg.data):%H:%M:%S} <span class="muted" style="font-weight:500">{esc(cfg.data.tz_label)}</span></div></div>'
       f'</div></div>')


# ----------------------------------------------------------------------------- signal card
def signal_card_html(tone: str, eyebrow: str, title: str, suffix: str = "", subtitle: str = "", score: float | None = None,
                     score_label: str = "", ticks: tuple = (), grid: list | None = None, chips: str = "") -> str:
    """Generic headline card (used by the live signal and the next-day prediction).

    tone: up | down | wait | closed. grid = [(label, value, detail, css_class), ...]."""
    suf = f"<small>{esc(suffix)}</small>" if suffix else ""
    sc = ""
    if score is not None:
        marks = "".join(f'<u style="left:{v:.0f}%"></u>' for v, _ in ticks)
        labs = "".join(f"<span>{esc(t)} {v:.0f}</span>" for v, t in ticks)
        sc = (f'<div class="score"><div class="n">{score:.0f}<small>/100</small></div><div class="lb">{esc(score_label)}</div></div>')
        meter = f'<div class="meter"><i style="width:{max(0, min(100, score)):.0f}%"></i>{marks}</div><div class="mlab"><span>0</span>{labs}<span>100</span></div>'
    else:
        meter = ""
    gr = ""
    if grid:
        cells = "".join(f'<div><div class="k">{esc(k)}</div><div class="v {esc(c)}">{esc(v)}</div><div class="d">{esc(d)}</div></div>' for k, v, d, c in grid)
        gr = f'<div class="grid" style="--n:{len(grid)}">{cells}</div>'
    sub = f'<div class="sub">{bold(subtitle)}</div>' if subtitle else ""
    chp = f'<div class="chips">{chips}</div>' if chips else ""
    return (f'<div class="sc sc-{tone}"><div class="row1"><div><div class="eb">{esc(eyebrow)}</div>'
            f'<div class="ti">{esc(title)}{suf}</div>{sub}</div>{sc}</div>{meter}{gr}{chp}</div>')


def render_signal_card(ex, a, cfg) -> None:
    """BUY CALL / BUY PUT / NO TRADE card with score, entry, stop-loss, targets and risk:reward."""
    dec, p = a.decision, a.decision.plan
    call, put = cfg.data.call_label, cfg.data.put_label
    sig = cfg.signal
    if ex.kind == "buy":
        up = ex.side == "CE"
        word, label = ("CALL", call) if up else ("PUT", put)
        title, suffix, tone = f"BUY {word}", (f"({label})" if label.upper() != word else ""), "up" if up else "down"
        when = f" · formed {dec.signal_close_time:%H:%M}" if dec.signal_close_time is not None else ""
        eyebrow = f"Signal · {a.interval} candles{when}"
    elif ex.kind == "wait":
        title, suffix, tone, eyebrow = "NO TRADE", "", "wait", f"Signal · {a.interval} candles · waiting for a setup"
    else:
        title, suffix, tone, eyebrow = "MARKET CLOSED", "", "closed", "Last session · not tradable"

    em = "—"
    if ex.kind == "buy" and p:
        t1d, t2d = abs(p.t1 - p.entry), abs(p.t2 - p.entry)
        grid = [("Entry", f"{p.entry:,.2f}", "reference price", ""), ("Stop-loss", f"{p.stop:,.2f}", f"-{p.risk_pts:,.2f} pts", "down"),
                ("Target 1", f"{p.t1:,.2f}", f"+{t1d:,.2f} pts", "up"), ("Target 2", f"{p.t2:,.2f}", f"+{t2d:,.2f} pts", "up"),
                ("Risk : reward", f"1 : {p.rr1:.1f}", f"to T2  1 : {p.rr2:.1f}", "")]
    else:
        why = "no setup" if ex.kind == "wait" else "market closed"
        grid = [(k, em, why, "flat") for k in ("Entry", "Stop-loss", "Target 1", "Target 2", "Risk : reward")]

    chips = ""
    if ex.kind != "closed":
        strength_tone = "up" if dec.score >= sig.strong_threshold else "acc" if dec.score >= sig.moderate_threshold else "flat"
        chips += pill(f"{dec.label} setup", strength_tone) + pill(ex.agree, "flat")
    chips += pill(a.md.status, _FEED_TONE.get(a.md.status, "flat"))
    md(signal_card_html(tone, eyebrow, title, suffix, ex.subtitle, None if ex.kind == "closed" else dec.score, dec.label,
                        ((sig.moderate_threshold, "min"), (sig.strong_threshold, "strong")), grid, chips))
    for c in ex.cautions:
        if not c.startswith("Why not yet"):
            st.warning(c)


def render_confirmations(ex) -> None:
    """Checklist of the technical confirmations behind the signal."""
    cls = {"✅": ("y", "✓"), "❌": ("n", "✕"), "➖": ("s", "–")}
    rows = "".join(f'<div class="cf {cls[i][0]}"><i>{cls[i][1]}</i><span>{esc(t)}</span></div>' for i, t in ex.checks)
    if not rows:
        rows = '<div class="cf s"><i>–</i><span>No live checks while the market is closed.</span></div>'
    head = ex.checks_title or "Technical confirmations"
    right = esc(ex.agree) if ex.agree else ""
    md(f'<div class="panel"><div class="ph2"><span>{esc(head)}</span><span>{right}</span></div>{rows}</div>')


def render_missing(why: list[str]) -> None:
    rows = "".join(f'<div class="cf n"><i>!</i><span>{esc(w)}</span></div>' for w in why)
    md(f'<div class="panel"><div class="ph2"><span>What is missing</span></div>{rows}</div>')


# ----------------------------------------------------------------------------- options ladder
def compact(x, market: str) -> str:
    """12,34,567 -> '12.35L' (India) / '1.23M' (US)."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    a = abs(float(x))
    if market == "IN":
        s = f"{a / 1e7:.2f}Cr" if a >= 1e7 else f"{a / 1e5:.2f}L" if a >= 1e5 else f"{a / 1e3:.1f}K" if a >= 1e3 else f"{a:.0f}"
    else:
        s = f"{a / 1e6:.2f}M" if a >= 1e6 else f"{a / 1e3:.1f}K" if a >= 1e3 else f"{a:.0f}"
    return ("-" if x < 0 else "") + s


def _num(x, d: int = 2) -> str:
    return "–" if x is None or (isinstance(x, float) and math.isnan(x)) or x == 0 else f"{float(x):,.{d}f}"


def options_chain_html(snap, cfg, width: int = 10) -> str:
    mk = cfg.data.market
    df = snap.df
    keep = df[(df.index >= snap.atm - width * snap.step) & (df.index <= snap.atm + width * snap.step)]
    peak = max(float(keep["ce_oi"].max() or 0), float(keep["pe_oi"].max() or 0), 1.0)

    def chg(v):
        if v is None or (isinstance(v, float) and math.isnan(v)):
            return '<td class="dim">–</td>'
        return f'<td class="{"pos" if v > 0 else "neg" if v < 0 else "dim"}">{"+" if v > 0 else ""}{compact(v, mk)}</td>'

    def oi(v, kind, extra):
        w = min(100.0, float(v or 0) / peak * 100)
        return f'<td class="bar {kind} {extra}" style="--w:{w:.0f}%">{compact(v, mk)}</td>'

    rows = []
    for k, r in keep.iterrows():
        mc, mp = oc.moneyness(k, snap.atm, "CE"), oc.moneyness(k, snap.atm, "PE")
        ci, pi = ("itm" if mc == "ITM" else ""), ("itm" if mp == "ITM" else "")
        atm = ' class="atm"' if abs(k - snap.atm) < 1e-9 else ""
        rows.append(
            f'<tr{atm}><td class="tg">{mc}</td>{oi(r["ce_oi"], "cb", ci)}'
            f'{chg(r["ce_oi_chg"])}<td class="{ci}">{compact(r["ce_vol"], mk)}</td><td class="{ci}">{_num(r["ce_iv"], 1)}</td>'
            f'<td class="{ci}"><b>{_num(r["ce_ltp"])}</b></td>'
            f'<td class="k">{oc.fmt_strike(k)}</td>'
            f'<td class="{pi}"><b>{_num(r["pe_ltp"])}</b></td><td class="{pi}">{_num(r["pe_iv"], 1)}</td><td class="{pi}">{compact(r["pe_vol"], mk)}</td>'
            f'{chg(r["pe_oi_chg"])}{oi(r["pe_oi"], "pb", pi)}<td class="tg">{mp}</td></tr>')
    head2 = ("<tr><th></th><th>OI</th><th>Chg OI</th><th>Volume</th><th>IV %</th><th>LTP</th><th>Strike</th>"
             "<th>LTP</th><th>IV %</th><th>Volume</th><th>Chg OI</th><th>OI</th><th></th></tr>")
    cw = cfg.data.call_label.upper()
    pw = cfg.data.put_label.upper()
    cl, pl = ("CALLS" if cw == "CALL" else f"CALLS · {cw}"), ("PUTS" if pw == "PUT" else f"PUTS · {pw}")
    head1 = (f'<tr><th class="grp c" colspan="6">{cl}</th><th class="grp">SPOT {snap.spot:,.2f}</th>'
             f'<th class="grp p" colspan="6">{pl}</th></tr>')
    return f'<div class="oc-wrap"><table class="oc"><thead>{head1}{head2}</thead><tbody>{"".join(rows)}</tbody></table></div>'


def render_options_chain(snap, cfg, width: int = 10) -> None:
    md('<div class="oc-legend"><span><i style="background:rgba(59,130,246,.5)"></i>ATM (nearest to spot)</span>'
       '<span><i style="background:rgba(245,185,66,.35)"></i>ITM (already in the money)</span>'
       '<span><i style="background:var(--line2)"></i>OTM (needs a bigger move)</span>'
       '<span><i style="background:rgba(239,68,68,.5)"></i>Call OI bar (resistance)</span>'
       '<span><i style="background:rgba(34,197,94,.5)"></i>Put OI bar (support)</span>'
       '<span><b class="up">+</b> / <b class="down">-</b> change in OI today</span></div>')
    md(options_chain_html(snap, cfg, width))


def pcr_tone(pcr: float | None) -> str:
    if pcr is None:
        return "flat"
    return "up" if pcr >= 1.3 else "down" if pcr <= 0.7 else "flat"
