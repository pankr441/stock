"""Rules of the automated F&O trader: configuration, entry gating, sizing and exits. Pure logic - no network, no threads.

Only long options are traded (buy a CALL on a bullish signal, buy a PUT on a bearish one) and every position is
closed by selling the same contract, so the worst case on any trade is the premium paid.
"""
from dataclasses import dataclass, field
from datetime import datetime

from config import RiskConfig

HARD_MAX_LOTS = 20            # absolute ceiling per order, whatever the settings say
HARD_MAX_ORDERS_PER_DAY = 60  # runaway-protection: the engine halts if it ever gets this far
LIVE_PHRASE = "ENABLE LIVE TRADING"


@dataclass(frozen=True)
class AlgoConfig:
    underlyings: tuple = ("NIFTY 50",)
    interval: str = "5m"
    auto_entry: bool = True            # open positions on signals
    auto_exit: bool = True             # close positions on SL / target / trailing / signal flip / time
    # --- sizing
    sizing: str = "fixed"              # "fixed" lots, or "risk" (lots from max risk % of capital)
    lots: int = 1
    max_lots: int = 2
    max_open_positions: int = 1
    # --- entry filters
    min_score: float = 70.0
    max_signal_age_bars: int = 1       # a signal older than this many completed candles is ignored
    max_chase_atr: float = 0.5         # skip if the index already ran this many ATR past the signal price
    require_chain_confirm: bool = False  # NIFTY only: also need Option Chain Intelligence to give the same direction
    avoid_expiry_day: bool = True      # use the next expiry when the nearest one is today
    no_entry_after: tuple = (14, 45)
    square_off: tuple = (15, 15)
    # --- exits (percent of the premium paid)
    sl_pct: float = 25.0
    target_pct: float = 50.0           # 0 = no fixed target (let the trailing stop work)
    use_trailing: bool = True
    trail_activate_pct: float = 20.0   # trailing starts once the premium is this far above entry
    trail_pct: float = 15.0            # stop = peak premium minus this percent
    exit_on_opposite: bool = True      # close when the engine flips to the opposite signal
    exit_on_index_stop: bool = True    # close when the index crosses the signal's stop-loss level
    # --- account limits
    max_daily_loss: float = 3000.0     # rupees (realised + open); reached -> square off and stop for the day
    max_trades_per_day: int = 4
    cooldown_min_after_loss: int = 10
    # --- order handling
    limit_buffer_pct: float = 0.5      # limit price this far through the market so it fills
    fill_timeout_s: int = 15
    market_after_attempts: int = 2     # an exit that failed this many times is sent as a MARKET order
    product: str = "MIS"
    poll_s: float = 3.0
    pref: str = "auto"


@dataclass
class ManagedPosition:
    id: str
    symbol: str
    underlying: str
    kind: str                          # "CE" | "PE"
    qty: int
    lot_size: int
    entry: float
    sl: float
    target: float                      # 0 = none
    peak: float
    strike: float = 0.0
    expiry: str = ""
    index_stop: float | None = None
    opened_at: str = ""
    signal_time: str = ""
    source: str = "algo"               # "algo" | "manual"
    managed: bool = True               # exits handled by the engine
    trail_on: bool = False
    status: str = "OPEN"               # OPEN | CLOSED
    exit_price: float | None = None
    exit_reason: str = ""
    closed_at: str = ""
    pnl: float | None = None           # net of estimated charges
    exit_attempts: int = 0
    last_ltp: float = 0.0


@dataclass
class DayStats:
    date: str = ""
    realized: float = 0.0
    trades: int = 0
    orders: int = 0
    last_loss_at: str = ""
    halted: bool = False
    halt_reason: str = ""
    traded_signals: dict = field(default_factory=dict)   # underlying -> signal_time already acted on


def new_position(pid: str, symbol: str, underlying: str, kind: str, qty: int, lot_size: int, fill: float, cfg: AlgoConfig,
                 strike: float = 0.0, expiry: str = "", index_stop: float | None = None, signal_time: str = "",
                 source: str = "algo", managed: bool = True, now: str = "") -> ManagedPosition:
    return ManagedPosition(pid, symbol, underlying, kind, qty, lot_size, fill, round(fill * (1 - cfg.sl_pct / 100), 2),
                           round(fill * (1 + cfg.target_pct / 100), 2) if cfg.target_pct > 0 else 0.0, fill, strike, expiry,
                           index_stop, now, signal_time, source, managed)


def update_trailing(pos: ManagedPosition, ltp: float, cfg: AlgoConfig) -> None:
    """Raise the peak and, once the trade is in profit by the activation level, ratchet the stop up (never down)."""
    pos.peak = max(pos.peak, ltp)
    if cfg.use_trailing and pos.peak >= pos.entry * (1 + cfg.trail_activate_pct / 100):
        pos.trail_on = True
        pos.sl = max(pos.sl, round(pos.peak * (1 - cfg.trail_pct / 100), 2))


def _minutes(t: tuple) -> int:
    return t[0] * 60 + t[1]


def past(now: datetime, t: tuple) -> bool:
    return now.hour * 60 + now.minute >= _minutes(t)


def exit_reason(pos: ManagedPosition, ltp: float, index_price: float | None, signal_action: str, now: datetime,
                cfg: AlgoConfig) -> str:
    """Why the position should be closed now ('' = hold). Also updates the trailing stop."""
    update_trailing(pos, ltp, cfg)
    if past(now, cfg.square_off):
        return "Square-off time"
    if cfg.exit_on_index_stop and pos.index_stop is not None and index_price is not None:
        if (pos.kind == "CE" and index_price <= pos.index_stop) or (pos.kind == "PE" and index_price >= pos.index_stop):
            return f"Index hit the signal's stop-loss level ({pos.index_stop:,.2f})"
    if ltp <= pos.sl:
        return "Trailing stop-loss hit" if pos.trail_on else "Stop-loss hit"
    if pos.target and ltp >= pos.target:
        return "Target reached"
    if cfg.exit_on_opposite and signal_action and signal_action != pos.kind and signal_action in ("CE", "PE"):
        return "Signal flipped to the opposite direction"
    return ""


def entry_block(cfg: AlgoConfig, day: DayStats, open_count: int, now: datetime, underlying: str, action: str, score: float,
                bars_ago: int | None, signal_time: str, index_price: float, signal_entry: float, atr: float,
                unrealized: float = 0.0) -> str:
    """Reason a fresh signal must NOT be traded ('' = go)."""
    if day.halted:
        return f"Trading halted: {day.halt_reason}"
    if action not in ("CE", "PE"):
        return "No signal"
    if past(now, cfg.no_entry_after):
        return "Too late in the session for new entries"
    if score < cfg.min_score:
        return f"Signal score {score:.0f} is below the minimum {cfg.min_score:.0f}"
    if bars_ago is None or bars_ago > cfg.max_signal_age_bars:
        return "Signal is too old"
    if day.traded_signals.get(underlying) == signal_time:
        return "This signal was already acted on"
    if open_count >= cfg.max_open_positions:
        return f"Already at the maximum of {cfg.max_open_positions} open position(s)"
    if day.trades >= cfg.max_trades_per_day:
        return f"Max trades per day ({cfg.max_trades_per_day}) reached"
    if day.realized + unrealized <= -cfg.max_daily_loss:
        return "Daily loss limit reached"
    if day.last_loss_at:
        waited = (now - datetime.fromisoformat(day.last_loss_at)).total_seconds() / 60
        if waited < cfg.cooldown_min_after_loss:
            return f"Cooling off after a loss ({cfg.cooldown_min_after_loss - waited:.0f} min left)"
    if atr and abs(index_price - signal_entry) > cfg.max_chase_atr * atr:
        return "Index has already moved too far from the signal price"
    return ""


def entry_lots(cfg: AlgoConfig, premium: float, lot_size: int, funds: float, risk: RiskConfig,
               risk_pts: float | None = None, delta: float | None = None) -> tuple[int, str]:
    """Lots to buy: fixed or risk-based, then capped by max lots, the hard ceiling and available funds."""
    if cfg.sizing == "risk" and risk_pts:
        from risk_management import position_size

        lots = position_size(risk, risk_pts, premium, delta).lots
    else:
        lots = cfg.lots
    lots = min(lots, cfg.max_lots, HARD_MAX_LOTS)
    affordable = int(funds // (premium * lot_size * 1.03)) if premium > 0 and lot_size > 0 else 0
    if affordable < lots:
        lots = affordable
        if lots < 1:
            return 0, f"Not enough funds for one lot (need about ₹{premium * lot_size * 1.03:,.0f}, have ₹{funds:,.0f})"
    return max(lots, 0), "" if lots >= 1 else "Sizing gave zero lots"


def limit_price(side: str, ref: float, cfg: AlgoConfig, attempt: int = 0) -> float:
    """Marketable limit: a little through the market, wider on every retry."""
    from fo_broker import round_tick

    buf = cfg.limit_buffer_pct * (1 + attempt) / 100
    return round_tick(ref * (1 + buf) if side == "BUY" else ref * (1 - buf))
