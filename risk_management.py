"""Risk management: trade plan (always with a stop-loss), sizing, daily limits, costs."""
from dataclasses import dataclass

from config import CostConfig, RiskConfig


@dataclass(frozen=True)
class TradePlan:
    """A directional plan on the NIFTY index. Cannot be constructed without a valid stop-loss."""
    direction: str   # "CE" (long index) or "PE" (short index)
    entry: float
    stop: float
    t1: float
    t2: float
    atr: float

    def __post_init__(self):
        sign = 1 if self.direction == "CE" else -1
        if self.direction not in ("CE", "PE"):
            raise ValueError("direction must be CE or PE")
        if not (self.stop == self.stop) or sign * (self.entry - self.stop) <= 0:
            raise ValueError("A trade requires a stop-loss on the losing side of entry")
        if sign * (self.t1 - self.entry) <= 0 or sign * (self.t2 - self.t1) <= 0:
            raise ValueError("Targets must be beyond entry and ordered T1 < T2")

    @property
    def risk_pts(self) -> float:
        return abs(self.entry - self.stop)

    @property
    def rr1(self) -> float:
        return abs(self.t1 - self.entry) / self.risk_pts

    @property
    def rr2(self) -> float:
        return abs(self.t2 - self.entry) / self.risk_pts


def build_trade_plan(direction: str, entry: float, atr: float, structure_stop: float,
                     opposing_level: float | None, cfg: RiskConfig) -> tuple[TradePlan | None, str]:
    """Stop from candle structure when sensible, else ATR; targets as R-multiples.

    Returns (plan, "") or (None, reason). Refuses setups with no room to run before the nearest
    opposing support/resistance, or with reward/risk below the configured minimum.
    """
    if not (atr and atr > 0) or entry != entry:
        return None, "ATR unavailable"
    sign = 1 if direction == "CE" else -1
    lo, hi = cfg.sl_min_atr * atr, cfg.sl_max_atr * atr
    struct = sign * (entry - structure_stop) if structure_stop == structure_stop else float("nan")
    dist = struct if (struct == struct and lo <= struct <= hi) else cfg.sl_atr_mult * atr
    dist = min(max(dist, lo), hi)

    if cfg.t1_r < cfg.min_rr:
        return None, f"T1 reward/risk {cfg.t1_r:.1f} is below the minimum {cfg.min_rr:.1f}"
    if opposing_level is not None and opposing_level == opposing_level:
        room = sign * (opposing_level - entry)
        if 0 < room < cfg.min_room_r * dist:
            kind = "resistance" if direction == "CE" else "support"
            return None, f"Nearest {kind} {opposing_level:,.0f} is only {room:.0f} pts away (< {cfg.min_room_r:.1f}R)"
    plan = TradePlan(direction, round(entry, 2), round(entry - sign * dist, 2),
                     round(entry + sign * cfg.t1_r * dist, 2), round(entry + sign * cfg.t2_r * dist, 2), float(atr))
    return plan, ""


@dataclass(frozen=True)
class PositionSize:
    lots: int
    quantity: int
    risk_per_lot: float
    est_risk: float
    max_risk: float
    capital_needed: float
    note: str = ""


def estimate_premium(spot: float, cfg: RiskConfig) -> float:
    return spot * cfg.atm_premium_pct / 100


def position_size(cfg: RiskConfig, risk_pts: float, premium: float | None = None,
                  delta: float | None = None) -> PositionSize:
    """Lots such that a stop-out loses at most `max_risk_pct` of capital.

    Option loss at the stop is approximated as index risk points x delta (capped at the premium).
    """
    delta = delta or cfg.delta_assumption
    max_risk = cfg.capital * cfg.max_risk_pct / 100
    loss_per_unit = risk_pts * delta
    if premium:
        loss_per_unit = min(loss_per_unit, premium)
    risk_per_lot = loss_per_unit * cfg.lot_size
    lots = int(max_risk // risk_per_lot) if risk_per_lot > 0 else 0
    note = ""
    if premium:
        by_capital = int(cfg.capital // (premium * cfg.lot_size))
        if by_capital < lots:
            lots, note = by_capital, "Limited by available capital"
    if lots < 1:
        note = (f"One lot risks about ₹{risk_per_lot:,.0f}, above your max risk ₹{max_risk:,.0f}. "
                "Skip, or raise capital/risk %.") if risk_per_lot > max_risk else "Insufficient capital for one lot"
    return PositionSize(max(lots, 0), max(lots, 0) * cfg.lot_size, risk_per_lot, max(lots, 0) * risk_per_lot,
                        max_risk, (premium or 0) * cfg.lot_size * max(lots, 0), note)


def daily_limit_check(cfg: RiskConfig, realized_pnl_today: float, trades_today: int) -> tuple[bool, str]:
    """(allowed, reason). Blocks new trades after the daily loss limit or the trade-count cap."""
    limit = cfg.capital * cfg.daily_loss_limit_pct / 100
    if realized_pnl_today <= -limit:
        return False, f"Daily loss limit reached (₹{-realized_pnl_today:,.0f} of ₹{limit:,.0f}). No new trades today."
    if trades_today >= cfg.max_trades_per_day:
        return False, f"Max trades per day ({cfg.max_trades_per_day}) reached."
    return True, ""


def fill_price(price: float, side: str, cfg: CostConfig) -> float:
    """Apply adverse slippage: buys fill higher, sells fill lower (never below one cent)."""
    adj = price + cfg.slippage_points if side == "BUY" else price - cfg.slippage_points
    return max(adj, 0.01)


def leg_charges(price: float, qty: int, side: str, cfg: CostConfig) -> float:
    """Brokerage + STT + exchange + SEBI + stamp + GST + per-unit fees for one option order leg."""
    turnover = price * qty
    exchange = turnover * cfg.exchange_txn_pct / 100
    sebi = turnover * cfg.sebi_pct / 100
    stt = turnover * cfg.stt_sell_pct / 100 if side == "SELL" else 0.0
    stamp = turnover * cfg.stamp_buy_pct / 100 if side == "BUY" else 0.0
    gst = (cfg.brokerage_per_order + exchange + sebi) * cfg.gst_pct / 100
    return cfg.brokerage_per_order + exchange + sebi + stt + stamp + gst + qty * cfg.per_unit_fee


def lots_for_partial(lots: int) -> int:
    """Lots booked at Target 1 (half, rounded down; a single lot is held to Target 2)."""
    return lots // 2 if lots >= 2 else 0
