"""Paper trading of Option Chain Intelligence signals, with the same pre-trade checks a real broker would need.

* `OciTrader` works with any broker that has the app's small interface (`funds / place / order`): the simulated `QuotePaperBroker` here,
  or later `fo_broker.GrowwBroker`. Real orders are refused unless `ExecutionRules.live_enabled` is True, and that flag has no switch in the UI.
* Every entry goes through `oci_risk.validate_order` first: funds, lot size, instrument details, quantity, stop-loss, exposure and daily limits.
* Exits are software-managed on each fresh chain: stop-loss, target 1 (half is booked when 2+ lots, then the stop moves to entry), target 2, square-off.
"""
import json
import logging
import threading
from collections import deque
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

from config import CostConfig
from fo_broker import FILLED, OPEN, PaperBroker
from oci_config import ExecutionRules, RiskRules
from oci_risk import DayState, square_off_due, validate_order
from oci_signals import Signal
from oci_strikes import contract_id
from risk_management import leg_charges

STATE_FILE = Path(__file__).parent / "data" / "oci_paper.json"
logger = logging.getLogger("oci.trader")


@dataclass
class OciPosition:
    id: str
    symbol: str
    kind: str
    strike: float
    expiry: str
    qty: int                      # still open
    qty0: int
    lot_size: int
    entry: float                  # actual average fill
    sl: float
    t1: float
    t2: float
    opened_at: str
    signal_key: str
    status: str = "OPEN"
    partial_done: bool = False
    last_price: float = 0.0
    exit_price: float | None = None
    exit_reason: str = ""
    closed_at: str = ""
    pnl: float = 0.0              # net of estimated charges, including partial exits
    order_ids: list = field(default_factory=list)


class QuotePaperBroker(PaperBroker):
    """The app's paper broker, filling buys at the ask and sells at the bid of the latest chain (last price when a side is not quoted)."""
    name, is_live = "Paper", False

    def __init__(self, quote_fn, capital: float, costs: CostConfig, slippage: float):
        super().__init__(lambda syms: {s: p for s in syms if (p := quote_fn(s, "LTP"))}, capital, costs, slippage)
        self.quote_fn = quote_fn

    def _try_fill(self, o) -> None:
        if o.status != OPEN:
            return
        px = self.quote_fn(o.symbol, o.side)
        if not px:
            return
        base = self.ltp_fn
        self.ltp_fn = lambda syms: {o.symbol: px}
        try:
            super()._try_fill(o)
        finally:
            self.ltp_fn = base


class OciTrader:
    def __init__(self, costs: CostConfig, capital: float, execution: ExecutionRules, now_fn, state_file: Path | None = STATE_FILE, broker=None):
        self.costs, self.execution, self.now_fn, self.state_file = costs, execution, now_fn, state_file
        self._lock = threading.RLock()
        self._quotes: dict[str, dict] = {}              # symbol -> {"bid", "ask", "ltp"} from the latest chain
        self.positions: list[OciPosition] = []
        self.day = DayState()
        self.events: deque = deque(maxlen=200)
        self.broker = broker or QuotePaperBroker(self._quote, capital, costs, execution.slippage_points)
        self._seq = 0
        self._load()

    # ------------------------------------------------------------------ quotes
    def _quote(self, symbol: str, side: str) -> float | None:
        q = self._quotes.get(symbol)
        if not q:
            return None
        ref = q.get("ask") if side == "BUY" else q.get("bid") if side == "SELL" else None
        px = ref if self.execution.use_bid_ask and ref == ref and ref else q.get("ltp")
        return float(px) if px == px and px else None

    def update_quotes(self, chain, expiry_label: str) -> None:
        """Remember bid / ask / last price of every contract in the latest chain, by symbol."""
        quotes = {}
        for kind in ("CE", "PE"):
            p = kind.lower()
            for k in chain.index:
                quotes[contract_id(chain, k, kind, expiry_label)] = {"bid": chain.at[k, f"{p}_bid"], "ask": chain.at[k, f"{p}_ask"], "ltp": chain.at[k, f"{p}_ltp"]}
        with self._lock:
            self._quotes = quotes

    # ------------------------------------------------------------------ persistence / logging
    def log(self, level: str, msg: str) -> None:
        with self._lock:
            self.events.append({"t": self.now_fn().strftime("%H:%M:%S"), "level": level, "msg": msg})
        logger.log({"error": logging.ERROR, "warn": logging.WARNING}.get(level, logging.INFO), msg)

    def _persist(self) -> None:
        if not self.state_file:
            return
        with self._lock:
            data = {"day": asdict(self.day), "positions": [asdict(p) for p in self.positions][-200:], "seq": self._seq,
                    "broker": self.broker.snapshot() if isinstance(self.broker, PaperBroker) else None}
        try:
            self.state_file.parent.mkdir(exist_ok=True)
            tmp = self.state_file.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, default=str), encoding="utf-8")
            tmp.replace(self.state_file)
        except OSError:
            pass

    def _load(self) -> None:
        if not (self.state_file and self.state_file.exists()):
            return
        try:
            d = json.loads(self.state_file.read_text(encoding="utf-8"))
            self.positions = [OciPosition(**p) for p in d.get("positions", [])]
            self.day, self._seq = DayState(**d.get("day", {})), int(d.get("seq", 0))
            if d.get("broker") and isinstance(self.broker, PaperBroker):
                self.broker.restore(d["broker"])
        except (OSError, ValueError, TypeError, KeyError):
            self.positions, self.day = [], DayState()

    # ------------------------------------------------------------------ views
    def open_positions(self) -> list[OciPosition]:
        with self._lock:
            return [p for p in self.positions if p.status == "OPEN"]

    def open_exposure(self) -> float:
        return sum(p.entry * p.qty for p in self.open_positions())

    def unrealized(self) -> float:
        return sum((p.last_price - p.entry) * p.qty for p in self.open_positions() if p.last_price)

    def roll_day(self, now: datetime) -> None:
        today = now.date().isoformat()
        if self.day.date != today:
            with self._lock:
                self.day = DayState(date=today)
            self._persist()

    # ------------------------------------------------------------------ entry
    def enter(self, signal: Signal, lot_size_known: int | None, freeze_qty: int | None, rules: RiskRules, now: datetime) -> str:
        """Try to open a position for the signal. Returns a message; nothing is ordered unless every pre-trade check passes."""
        plan = signal.plan
        if plan is None or signal.direction is None:
            return "There is no trade plan to execute"
        with self._lock:
            if getattr(self.broker, "is_live", False) and not self.execution.live_enabled:
                self.log("error", "Blocked: live execution is disabled")
                return "Blocked: live execution is disabled"
            self.roll_day(now)
            funds = self.broker.funds().available
            problems = validate_order(rules, plan, lot_size_known, plan.symbol, funds, self.day, now, len(self.open_positions()), self.open_exposure(),
                                      self.unrealized(), freeze_qty)
            if problems:
                self.log("warn", "Entry refused: " + "; ".join(problems))
                return "Entry refused: " + "; ".join(problems)
            oid = self.broker.place(plan.symbol, "BUY", plan.qty, "MARKET")
            order = self.broker.order(oid)
            if order.status != FILLED or order.filled <= 0:
                self.log("warn", f"Entry order {oid} was not filled ({order.status}: {order.remark or 'no reason'})")
                return f"Entry order was not filled ({order.status}{': ' + order.remark if order.remark else ''})"
            fill = float(order.avg_price or plan.entry)
            self._seq += 1
            shift = fill - plan.entry                         # keep the planned distances to the stop and targets
            pos = OciPosition(f"O{now:%m%d%H%M%S}{self._seq:03d}", plan.symbol, plan.kind, plan.strike, signal.expiry.isoformat() if signal.expiry else "",
                              int(order.filled), int(order.filled), plan.lot_size, fill, round(plan.sl + shift, 2), round(plan.t1 + shift, 2),
                              round(plan.t2 + shift, 2), now.isoformat(timespec="seconds"), signal.key, last_price=fill, order_ids=[oid])
            self.positions.append(pos)
            self.day.trades += 1
            self.log("info", f"BUY {pos.qty} {pos.symbol} @ {fill:,.2f} (SL {pos.sl:,.2f}, T1 {pos.t1:,.2f}, T2 {pos.t2:,.2f})")
        self._persist()
        return f"Bought {pos.qty} {pos.symbol} @ ₹{fill:,.2f}"

    # ------------------------------------------------------------------ exits
    def _sell(self, pos: OciPosition, qty: int, reason: str) -> bool:
        oid = self.broker.place(pos.symbol, "SELL", qty, "MARKET")
        order = self.broker.order(oid)
        pos.order_ids.append(oid)
        if order.status != FILLED or order.filled <= 0:
            self.log("warn", f"Exit order {oid} for {pos.symbol} was not filled ({order.status}); will retry")
            return False
        px, n = float(order.avg_price), int(order.filled)
        pnl = (px - pos.entry) * n - leg_charges(pos.entry, n, "BUY", self.costs) - leg_charges(px, n, "SELL", self.costs)
        pos.pnl += pnl
        pos.qty -= n
        self.day.realized += pnl
        self.log("info", f"SELL {n} {pos.symbol} @ {px:,.2f}: P&L ₹{pnl:,.0f} ({reason})")
        if pos.qty <= 0:
            pos.status, pos.exit_price, pos.exit_reason, pos.closed_at = "CLOSED", px, reason, self.now_fn().isoformat(timespec="seconds")
        return True

    def manage(self, rules: RiskRules, now: datetime, fresh: bool) -> None:
        """Apply stop-loss, targets and square-off using the latest quotes. `fresh` is False when the chain is stale: nothing is traded then."""
        self.roll_day(now)
        with self._lock:
            for pos in self.open_positions():
                q = self._quotes.get(pos.symbol)
                price = None
                if q:
                    bid, ltp = q.get("bid"), q.get("ltp")
                    price = float(bid) if bid == bid and bid else float(ltp) if ltp == ltp and ltp else None
                if price:
                    pos.last_price = price
                carried = pos.opened_at[:10] != now.date().isoformat()
                if not fresh or not price:
                    if square_off_due(rules, now) or carried:
                        self.log("warn", f"{pos.symbol}: cannot square off because there is no fresh price")
                    continue
                reason = "Carried over from a previous day" if carried else "Square-off time" if square_off_due(rules, now) else \
                    "Stop-loss hit" if price <= pos.sl else "Target 2 reached" if price >= pos.t2 else ""
                if reason:
                    self._sell(pos, pos.qty, reason)
                elif price >= pos.t1 and not pos.partial_done:
                    lots = pos.qty // pos.lot_size
                    if rules.partial_at_t1 and lots >= 2:
                        self._sell(pos, (lots // 2) * pos.lot_size, "Target 1 reached (half booked)")
                    else:
                        self.log("info", f"{pos.symbol}: target 1 reached; stop moved to entry")
                    pos.partial_done = True
                    pos.sl = max(pos.sl, pos.entry)
            self._persist()

    def square_off_all(self, reason: str = "Manual square-off") -> int:
        n = 0
        with self._lock:
            for pos in self.open_positions():
                if self._quote(pos.symbol, "SELL") and self._sell(pos, pos.qty, reason):
                    n += 1
        self._persist()
        return n

    def reset_paper_account(self, capital: float) -> None:
        """Start the paper account over (cash, positions, history)."""
        with self._lock:
            if isinstance(self.broker, PaperBroker):
                self.broker = QuotePaperBroker(self._quote, capital, self.costs, self.execution.slippage_points)
            self.positions, self.day = [], DayState(date=self.now_fn().date().isoformat())
        self._persist()
