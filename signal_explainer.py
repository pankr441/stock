"""Plain-English explanation of a trading decision (pure logic, no Streamlit)."""
from dataclasses import dataclass, field

from config import AppConfig
from signal_engine import FACTOR_LABEL

_KEY = {label: key for key, label in FACTOR_LABEL.items()}

# factor -> {side: (text when it agrees, text when it does not)}
_TEXT = {
    "vwap": {"CE": ("Price is above today's average price (VWAP)", "Price is not above today's average price (VWAP)"),
             "PE": ("Price is below today's average price (VWAP)", "Price is not below today's average price (VWAP)")},
    "ema": {"CE": ("Short-term trend is up (fast average is above the slow one)", "Short-term trend is not clearly up"),
            "PE": ("Short-term trend is down (fast average is below the slow one)", "Short-term trend is not clearly down")},
    "rsi": {"CE": ("Momentum is positive (RSI above 50 and not overheated)", "Momentum is not positive (RSI)"),
            "PE": ("Momentum is negative (RSI below 50 and not oversold)", "Momentum is not negative (RSI)")},
    "macd": {"CE": ("MACD shows buying momentum building", "MACD does not show buying momentum"),
             "PE": ("MACD shows selling momentum building", "MACD does not show selling momentum")},
    "pattern": {"CE": ("A bullish candle pattern formed{name}", "No bullish candle pattern"),
                "PE": ("A bearish candle pattern formed{name}", "No bearish candle pattern")},
    "breakout": {"CE": ("Price broke above a resistance level and is holding", "No confirmed break above resistance"),
                 "PE": ("Price broke below a support level and is holding", "No confirmed break below support")},
    "volume": {"CE": ("Trading volume is above normal on the up-move", "Volume is not above normal on the up-move"),
               "PE": ("Trading volume is above normal on the down-move", "Volume is not above normal on the down-move")},
}


@dataclass
class Plain:
    kind: str                 # "buy" | "wait" | "closed"
    side: str | None          # "CE" | "PE" | None
    icon: str
    headline: str
    subtitle: str
    css: str                  # up | down | wait | closed
    strength: str             # e.g. "●●●○○ Moderate (72/100)"
    steps: list[str] = field(default_factory=list)
    steps_title: str = "What to do"
    checks: list[tuple[str, str]] = field(default_factory=list)   # (icon, text)
    checks_title: str = "Why the app says this"
    agree: str = ""
    cautions: list[str] = field(default_factory=list)


def meter(score: float) -> str:
    n = max(0, min(5, round(score / 20)))
    return "●" * n + "○" * (5 - n)


def _plain_reason(text: str, cfg: AppConfig) -> str:
    """Swap engine jargon in a blocker message for the market's own words."""
    call = cfg.data.call_label if cfg.data.call_label.isupper() and len(cfg.data.call_label) == 2 else cfg.data.call_label.title()
    put = cfg.data.put_label if cfg.data.put_label.isupper() and len(cfg.data.put_label) == 2 else cfg.data.put_label.title()
    return (text.replace("CE (bullish)", f"{call} (bullish)").replace("PE (bearish)", f"{put} (bearish)")
            .replace("factors confirm", "signs agree with").replace("S/R breakout", "breakout")
            .replace("Bull (", "Bullish (").replace("bear (", "bearish ("))


def _label(score: float, cfg: AppConfig) -> str:
    s = cfg.signal
    return "Strong" if score >= s.strong_threshold else "Moderate" if score >= s.moderate_threshold else "Weak"


def _checks(dec, side: str, pattern_name: str) -> list[tuple[str, str]]:
    col = "Bullish pts" if side == "CE" else "Bearish pts"
    out = []
    for _, r in dec.factors.iterrows():
        key = _KEY.get(r["Factor"])
        if key is None:
            continue
        if r[col] != r[col]:                      # NaN -> factor unavailable (no volume)
            out.append(("➖", "Volume check skipped: this instrument has no traded volume"))
            continue
        agrees = r[col] >= 0.5 * r["Weight"]
        yes, no = _TEXT[key][side]
        nm = f" ({pattern_name})" if key == "pattern" and pattern_name else ""
        out.append(("✅", yes.format(name=nm)) if agrees else ("❌", no))
    return out


def explain(a, cfg: AppConfig, rec=None, size=None, expiry=None) -> Plain:
    """Turn the engine's Decision into plain language for a non-technical reader."""
    dec, md, d = a.decision, a.md, a.d
    call, put = cfg.data.call_label, cfg.data.put_label
    name, cur, word = cfg.data.name, cfg.data.currency, cfg.data.lot_word
    cautions = []
    if md.status == "DELAYED":
        cautions.append("The price data is delayed, so this signal may already be out of date. Use it for learning only.")

    if md.status == "HISTORICAL":
        return Plain("closed", None, "🌙", "MARKET CLOSED", f"{name} is not trading right now. Nothing to do until the market opens.",
                     "closed", "", steps=["Come back when the market opens.", "The graph shows the last session for reference."],
                     checks_title="", cautions=cautions)

    p = dec.plan
    side = p.direction if p else ("CE" if dec.bull_score >= dec.bear_score else "PE")
    pat = ""
    recent = d.iloc[-cfg.signal.pattern_lookback:]
    col = "pat_bull_name" if side == "CE" else "pat_bear_name"
    names = [x for x in recent[col].tolist() if x]
    if names:
        pat = names[-1]
    checks = _checks(dec, side, pat)
    agree_n = sum(1 for i, _ in checks if i == "✅")
    total = sum(1 for i, _ in checks if i != "➖")
    agree = f"{agree_n} of {total} signs agree"
    strength = f"{meter(dec.score)}  {_label(dec.score, cfg)} ({dec.score:.0f}/100)"

    if p:
        up = side == "CE"
        kind = call if up else put
        steps = []
        if rec is not None:
            exp = f", expiry {expiry:%d %b}" if expiry else ""
            steps.append(f"**Buy:** {name} **{rec.strike:g} {kind}** ({rec.moneyness}{exp}) at about **{cur}{rec.ltp:,.2f}** per share "
                         f"(≈ {cur}{rec.lot_cost:,.0f} for 1 {word}).")
        else:
            steps.append(f"**Buy:** an at-the-money **{kind}** option on {name}. "
                         "(The exact strike is not shown because reliable options-chain data is unavailable.)")
        steps.append(f"**Enter** when {name} is around **{p.entry:,.2f}**.")
        steps.append(f"**Stop-loss:** get out if {name} {'falls to' if up else 'rises to'} **{p.stop:,.2f}** "
                     f"({p.risk_pts:,.2f} points against you). This protects you from a bigger loss.")
        steps.append(f"**Take profit:** book some profit at **{p.t1:,.2f}** (Target 1), and the rest at **{p.t2:,.2f}** (Target 2).")
        if rec is not None:
            steps.append(f"**On the option itself (rough estimates):** stop near {cur}{rec.sl_premium:,.2f}, "
                         f"Target 1 near {cur}{rec.t1_premium:,.2f}, Target 2 near {cur}{rec.t2_premium:,.2f}.")
        if size is not None:
            steps.append(f"**How much:** {size.lots} {word}(s) ({size.quantity} units). If the stop-loss is hit you lose about "
                         f"**{cur}{size.est_risk:,.0f}** (your limit is {cur}{size.max_risk:,.0f})." if size.lots
                         else f"**How much:** your risk limit is too small for even 1 {word} here. {size.note}")
        steps.append(f"**Reward vs risk:** Target 1 aims to earn {p.rr1:.1f}× what you risk; Target 2 about {p.rr2:.1f}×.")
        when = f"{dec.signal_close_time:%H:%M}" if dec.signal_close_time is not None else ""
        steps.append(f"**Timing:** the signal formed when the candle closed at {when}. It stays valid for about "
                     f"{cfg.signal.signal_valid_bars} candles; skip it if price has already reached Target 1.")
        return Plain("buy", side, "🟢" if up else "🔴", f"BUY {kind}",
                     (f"The market looks set to go **UP**. A {kind} option makes money if {name} rises." if up
                      else f"The market looks set to go **DOWN**. A {kind} option makes money if {name} falls."),
                     "up" if up else "down", strength, steps, "What to do", checks, "Why the app says this", agree, cautions)

    lean = "UP" if side == "CE" else "DOWN"
    s = cfg.signal
    wait_steps = ["**Do nothing for now.** There is no clear trade.",
                  "Check again after the next candle closes - the graph updates by itself.",
                  f"A trade signal appears only when at least **{s.min_confirmations} signs agree**"
                  + (", including a candle pattern or a breakout" if s.require_trigger else "")
                  + f", and the strength reaches **{s.moderate_threshold:.0f}/100**."]
    reasons = [_plain_reason(b, cfg) for b in dec.blockers[:3]]
    return Plain("wait", side, "⚪", "WAIT - no trade right now",
                 f"No clear setup. The market is only leaning slightly **{lean}** ({dec.score:.0f}/100), which is not strong enough.",
                 "wait", strength, wait_steps, "What to do", checks, f"Signs for a {'Call' if side == 'CE' else 'Put'} (it needs more ✅)",
                 agree, cautions + [f"Why not yet: {r}" for r in reasons])


GLOSSARY = """
- **Call / CE** - an option that makes money when the price **goes up**. **Put / PE** - makes money when the price **goes down**.
- **Stop-loss** - the price where you exit to limit a loss. The app never suggests a trade without one.
- **Target 1 / Target 2** - prices where you take profit. Target 1 first, then Target 2.
- **Strike** - the price level the option is based on. **ATM** = near today's price, **ITM** = already profitable, **OTM** = needs a bigger move.
- **VWAP** - the day's volume-weighted average price. Price above it is a bullish sign, below it a bearish sign.
- **RSI** - a momentum meter from 0 to 100 (above 50 = buyers stronger, below 50 = sellers stronger).
- **Strength score (0-100)** - how many signs agree. 80+ strong, 60-79 moderate, under 60 = no trade. It is **not** a chance of winning.
- **Lot / contract** - the minimum size you can trade. The app sizes it so a stop-loss hit costs no more than your risk limit.
"""
