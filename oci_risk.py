"""Risk management for option-buying signals: stop-loss and targets in premium, reward/risk, position sizing, exposure and daily limits.

Only long options are ever traded, so the worst case on any trade is the premium paid. Pure logic - no network, no Streamlit.
"""
from dataclasses import dataclass, field
from datetime import datetime

from fo_broker import round_tick
from oci_config import RiskRules
from oci_strikes import StrikeChoice

HARD_MAX_LOTS = 20            # absolute ceiling per order, whatever the settings say


@dataclass
class OciPlan:
    kind: str
    strike: float
    symbol: str | None
    entry: float
    sl: float
    t1: float
    t2: float
    risk_per_unit: float
    rr_t1: float
    rr_t2: float
    rr_effective: float       # reward available before the nearest opposing level, over the risk
    lots: int
    lot_size: int
    qty: int
    cost: float               # premium paid for the whole position
    max_loss: float           # loss if the stop-loss is hit (before charges)
    notes: list[str] = field(default_factory=list)


@dataclass
class DayState:
    date: str = ""
    realized: float = 0.0
    trades: int = 0


def sizing_lots(entry: float, sl: float, rules: RiskRules, lot_size: int, funds: float, open_exposure: float = 0.0,
                freeze_qty: int | None = None) -> tuple[int, str]:
    """Lots allowed by risk per trade, maximum exposure, available funds, the lot ceiling and the exchange freeze quantity."""
    risk_per_lot = (entry - sl) * lot_size
    cost_per_lot = entry * lot_size
    if risk_per_lot <= 0 or cost_per_lot <= 0:
        return 0, "Invalid entry / stop-loss"
    by_risk = int(rules.capital * rules.risk_per_trade_pct / 100 // risk_per_lot)
    room = max(rules.capital * rules.max_exposure_pct / 100 - open_exposure, 0.0)
    by_exposure = int(room // cost_per_lot)
    by_funds = int(funds // (cost_per_lot * (1 + rules.funds_buffer_pct / 100)))
    lots = min(by_risk, by_exposure, by_funds, rules.max_lots, HARD_MAX_LOTS)
    if freeze_qty:
        lots = min(lots, int(freeze_qty // lot_size))
    if lots >= 1:
        return lots, ""
    limiting = {"risk per trade": by_risk, "maximum exposure": by_exposure, "available funds": by_funds}
    name = min(limiting, key=limiting.get)
    if name == "risk per trade":
        return 0, f"One lot risks ₹{risk_per_lot:,.0f}, above the allowed ₹{rules.capital * rules.risk_per_trade_pct / 100:,.0f} per trade"
    if name == "maximum exposure":
        return 0, f"One lot (₹{cost_per_lot:,.0f}) would exceed the maximum exposure of {rules.max_exposure_pct:g}% of capital"
    return 0, f"Not enough funds for one lot (need about ₹{cost_per_lot:,.0f}, have ₹{funds:,.0f})"


def build_plan(choice: StrikeChoice, atr: float | None, spot: float, opposing_level: float | None, rules: RiskRules, funds: float,
               open_exposure: float = 0.0, freeze_qty: int | None = None) -> tuple[OciPlan | None, str]:
    """(plan, "") or (None, reason). The stop comes from the ATR translated to premium through delta, bounded by min / max % of the premium."""
    if not atr or atr != atr or atr <= 0:
        return None, "ATR is unavailable, so a stop-loss cannot be set"
    entry = choice.entry
    dist = min(max(rules.sl_atr_mult * atr * choice.delta, entry * rules.min_sl_pct / 100), entry * rules.max_sl_pct / 100)
    sl = round_tick(entry - dist)
    if sl >= entry:
        return None, "Stop-loss is not below the entry price"
    risk = entry - sl
    t1, t2 = round_tick(entry + rules.t1_r * risk), round_tick(entry + rules.t2_r * risk)
    sign = 1 if choice.kind == "CE" else -1
    notes: list[str] = []
    reward1 = t1 - entry
    if opposing_level is not None and sign * (opposing_level - spot) > 0:
        room_pts = sign * (opposing_level - spot)
        reward1 = min(reward1, room_pts * choice.delta)
        notes.append(f"Nearest {'resistance' if sign > 0 else 'support'} {opposing_level:,.0f} is {room_pts:,.0f} pts away")
    rr_eff = reward1 / risk
    if rr_eff < rules.min_rr:
        return None, f"Reward/risk to the nearest {'resistance' if sign > 0 else 'support'} is only {rr_eff:.2f} (minimum {rules.min_rr:g})"
    lots, why = sizing_lots(entry, sl, rules, rules.lot_size, funds, open_exposure, freeze_qty)
    if lots < 1:
        return None, why
    qty = lots * rules.lot_size
    return OciPlan(choice.kind, choice.strike, choice.symbol, entry, sl, t1, t2, risk, (t1 - entry) / risk, (t2 - entry) / risk, rr_eff, lots,
                   rules.lot_size, qty, entry * qty, risk * qty, notes), ""


def entry_block(rules: RiskRules, day: DayState, now: datetime, open_positions: int = 0, unrealized: float = 0.0, max_open: int = 1) -> str:
    """Why no new trade may be opened right now ('' = allowed)."""
    limit = rules.capital * rules.max_daily_loss_pct / 100
    if day.realized + unrealized <= -limit:
        return f"Daily loss limit reached (₹{-(day.realized + unrealized):,.0f} of ₹{limit:,.0f})"
    if day.trades >= rules.max_trades_per_day:
        return f"Maximum trades per day ({rules.max_trades_per_day}) reached"
    if open_positions >= max_open:
        return "A position is already open"
    if now.hour * 60 + now.minute >= rules.no_entry_after[0] * 60 + rules.no_entry_after[1]:
        return "Too late in the session for new entries"
    return ""


def square_off_due(rules: RiskRules, now: datetime) -> bool:
    return now.hour * 60 + now.minute >= rules.square_off[0] * 60 + rules.square_off[1]


def validate_order(rules: RiskRules, plan: OciPlan, lot_size_known: int | None, symbol: str | None, funds: float, day: DayState, now: datetime,
                   open_positions: int, open_exposure: float, unrealized: float = 0.0, freeze_qty: int | None = None) -> list[str]:
    """Every pre-trade check an order must pass before it may reach ANY broker (paper or real). Empty list = valid."""
    problems = []
    if not isinstance(symbol, str) or not symbol:
        problems.append("Instrument details missing: no contract symbol")
    if not lot_size_known or lot_size_known != plan.lot_size:
        problems.append(f"Lot size mismatch (plan {plan.lot_size}, exchange {lot_size_known})")
    if plan.qty != plan.lots * plan.lot_size or plan.lots < 1:
        problems.append("Quantity is not a whole number of lots")
    if freeze_qty and plan.qty > freeze_qty:
        problems.append(f"Quantity {plan.qty} exceeds the exchange freeze limit {freeze_qty}")
    if plan.sl >= plan.entry:
        problems.append("A stop-loss below the entry price is required")
    if plan.cost * (1 + rules.funds_buffer_pct / 100) > funds:
        problems.append(f"Insufficient funds (need about ₹{plan.cost:,.0f}, have ₹{funds:,.0f})")
    if plan.max_loss > rules.capital * rules.risk_per_trade_pct / 100 * 1.001:
        problems.append("Position risk exceeds the per-trade risk limit")
    if plan.cost + open_exposure > rules.capital * rules.max_exposure_pct / 100:
        problems.append("Order would exceed the maximum capital exposure")
    block = entry_block(rules, day, now, open_positions, unrealized)
    if block:
        problems.append(block)
    return problems
