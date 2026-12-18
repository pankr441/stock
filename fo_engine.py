"""Automated F&O trader: follows the signal engine, places orders through a broker and manages every exit.

* Runs in a background thread (one per server process, see `get_trader` in fo_view.py) so it keeps working while pages reload.
* PAPER mode simulates fills against live option prices. LIVE mode sends real orders and needs the 4-digit Groww PIN.
* Buys to open, sells to close - and a sell is always capped at the broker's open quantity (reduce-only), so it can never go short.
* Hard stops that no setting can switch off: per-order lot ceiling, per-day order ceiling, halt after repeated errors,
  entries only on LIVE (not delayed) data.
* Exits are software-managed: if this process stops, open positions are NOT protected. The page says so and offers a square-off.
"""
import json
import threading
import time
from collections import deque
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from fo_algo import (HARD_MAX_LOTS, HARD_MAX_ORDERS_PER_DAY, AlgoConfig, DayStats, ManagedPosition, entry_block,
                     entry_lots, exit_reason, limit_price, new_position, update_trailing)
import fo_contracts
from fo_broker import OPEN, GrowwBroker, PaperBroker
from options_chain import recommend_strike
from risk_management import TradePlan, leg_charges
from signal_engine import strat_cross

_DIR = Path(__file__).parent / "data"
STATE_FILE, EVENT_FILE = _DIR / "fo_state.json", _DIR / "fo_events.jsonl"


class AutoTrader:
    def __init__(self, now_fn, market_open_fn, sleep_fn=time.sleep, state_file: Path | None = STATE_FILE, event_file: Path | None = EVENT_FILE):
        self.now_fn, self.market_open_fn, self.sleep = now_fn, market_open_fn, sleep_fn
        self.state_file, self.event_file = state_file, event_file
        self._state, self._io = threading.RLock(), threading.RLock()
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self.cfg = AlgoConfig()
        self.mode = "PAPER"
        self.live_armed = False
        self.running = False
        self.positions: dict[str, ManagedPosition] = {}
        self.day = DayStats()
        self.events: deque = deque(maxlen=300)
        self.checks: dict[str, str] = {}
        self.last_error, self.error_streak = "", 0
        self.app_cfgs: dict = {}
        self.analysis_fn = self.chain_fn = None
        self.chain_gate = None                 # (label, "CE"/"PE") -> (allowed, reason)
        self.data_broker: GrowwBroker | None = None
        self.paper: PaperBroker | None = None
        self._paper_snap: dict | None = None
        self._last_reconcile = 0.0
        self._seq = 0
        self._load()

    # ------------------------------------------------------------------ setup
    def configure(self, cfg: AlgoConfig, app_cfgs: dict, analysis_fn, chain_fn, data_broker: GrowwBroker) -> None:
        with self._state:
            self.cfg, self.app_cfgs, self.analysis_fn, self.chain_fn, self.data_broker = cfg, app_cfgs, analysis_fn, chain_fn, data_broker
            first = next(iter(app_cfgs.values()))
            if self.paper is None:
                self.paper = PaperBroker(lambda syms: self.data_broker.ltp(syms), first.risk.capital, first.costs)
                if self._paper_snap:
                    self.paper.restore(self._paper_snap)
            else:
                self.paper.ltp_fn = lambda syms: self.data_broker.ltp(syms)

    @property
    def broker(self):
        if self.mode == "LIVE":
            if not self.live_armed:
                raise RuntimeError("Live trading is not armed")
            return self.data_broker
        return self.paper

    def arm_live(self, phrase: str = "") -> None:
        """Turn on real orders. Call only after the Groww PIN has been checked."""
        del phrase
        with self._state:
            self.live_armed = True
            self.mode = "LIVE"
        self.log("warn", "LIVE trading armed: real orders will be sent")

    def set_paper(self) -> None:
        with self._state:
            self.mode, self.live_armed = "PAPER", False
        self.log("info", "Switched to PAPER mode (simulated orders)")

    # ------------------------------------------------------------------ logging / persistence
    def log(self, level: str, msg: str) -> None:
        ev = {"t": self.now_fn().strftime("%H:%M:%S"), "level": level, "msg": msg, "mode": self.mode}
        with self._state:
            self.events.append(ev)
        if self.event_file:
            try:
                self.event_file.parent.mkdir(exist_ok=True)
                with self.event_file.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({**ev, "date": self.now_fn().date().isoformat()}) + "\n")
            except OSError:
                pass

    def _persist(self) -> None:
        if not self.state_file:
            return
        with self._state:
            data = {"day": asdict(self.day), "positions": [asdict(p) for p in self.positions.values()],
                    "paper": self.paper.snapshot() if self.paper else self._paper_snap, "seq": self._seq}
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
            self.positions = {p["id"]: ManagedPosition(**p) for p in d.get("positions", [])}
            self.day = DayStats(**d.get("day", {}))
            self._paper_snap, self._seq = d.get("paper"), int(d.get("seq", 0))
        except (OSError, ValueError, TypeError):
            self.positions, self.day = {}, DayStats()

    def _new_id(self) -> str:
        self._seq += 1
        return f"P{self.now_fn():%m%d%H%M%S}{self._seq:03d}"

    # ------------------------------------------------------------------ control
    def start(self) -> None:
        if self.running:
            return
        if self.analysis_fn is None:
            raise RuntimeError("Connect Groww first")
        self._stop.clear()
        self.running = True
        self._thread = threading.Thread(target=self._loop, name="fo-autotrader", daemon=True)
        self._thread.start()
        self.log("info", f"Algo started in {self.mode} mode ({'entries + exits' if self.cfg.auto_entry else 'exits only'})")

    def stop(self) -> None:
        self._stop.set()
        self.running = False
        open_n = sum(p.status == "OPEN" for p in self.positions.values())
        self.log("warn" if open_n else "info", "Algo stopped" + (f" - {open_n} open position(s) are NO LONGER MONITORED" if open_n else ""))

    def halt(self, reason: str) -> None:
        with self._state:
            if self.day.halted:
                return
            self.day.halted, self.day.halt_reason = True, reason
        self.log("error", f"HALTED: {reason}")
        self._persist()

    def resume(self) -> None:
        with self._state:
            self.day.halted, self.day.halt_reason = False, ""
            self.error_streak = 0
        self.log("info", "Halt cleared by user")
        self._persist()

    def _loop(self) -> None:
        while not self._stop.is_set():
            t0 = time.monotonic()
            try:
                with self._io:
                    self.tick()
                self.error_streak = 0
                self.last_error = ""
            except Exception as exc:
                self.error_streak += 1
                self.last_error = f"{exc.__class__.__name__}: {str(exc)[:200]}"
                self.log("error", self.last_error)
                if self.error_streak >= 5:
                    self.halt(f"{self.error_streak} consecutive errors (last: {self.last_error})")
            self._stop.wait(max(0.5, self.cfg.poll_s - (time.monotonic() - t0)))
        self.running = False

    # ------------------------------------------------------------------ one cycle
    def tick(self) -> None:
        now = self.now_fn()
        self._roll_day(now)
        first = next(iter(self.app_cfgs.values()))
        if not self.market_open_fn(first.data, now):
            self.checks = {"*": "Market is closed"}
            return
        feeds = {}
        for label in self.cfg.underlyings:
            try:
                feeds[label] = self.analysis_fn(label)
            except Exception as exc:
                self.checks[label] = f"Data unavailable: {str(exc)[:80]}"
        self._flip_labels = set()
        self._manage_exits(now, feeds)
        if self.cfg.auto_entry:
            self._entries(now, feeds)
        if self.mode == "LIVE" and time.monotonic() - self._last_reconcile > 15:
            self._reconcile()

    def _roll_day(self, now: datetime) -> None:
        today = now.date().isoformat()
        if self.day.date != today:
            with self._state:
                self.day = DayStats(date=today)
                self.positions = {k: p for k, p in self.positions.items() if p.status == "OPEN"}
            self._persist()

    def _open(self) -> list[ManagedPosition]:
        with self._state:
            return [p for p in self.positions.values() if p.status == "OPEN"]

    def _unrealized(self) -> float:
        return sum((p.last_ltp - p.entry) * p.qty for p in self._open() if p.last_ltp)

    def mark_open(self) -> None:
        """Write the latest option price onto each open trade so Today's P&L can move."""
        open_pos = self._open()
        if not open_pos:
            return
        try:
            broker = self.broker
            ltps = broker.ltp([p.symbol for p in open_pos]) if broker is not None else {}
        except Exception:
            return
        for p in open_pos:
            px = ltps.get(p.symbol)
            if px:
                p.last_ltp = px

    # ------------------------------------------------------------------ exits
    def _manage_exits(self, now: datetime, feeds: dict) -> None:
        open_pos = self._open()
        if not open_pos:
            return
        ltps = self.broker.ltp([p.symbol for p in open_pos])
        for p in open_pos:
            ltp = ltps.get(p.symbol)
            if not ltp:
                self.checks[p.underlying] = f"No live price for {p.symbol}"
                continue
            p.last_ltp = ltp
            update_trailing(p, ltp, self.cfg)
            if not (p.managed and self.cfg.auto_exit):
                continue
            a = feeds.get(p.underlying)
            hit = self._strat_hit(a) if a is not None else None
            action = hit[0] if hit else (a.decision.action if a is not None else "")
            stale = p.opened_at[:10] != now.date().isoformat()
            why = "Position carried over from a previous day" if stale else exit_reason(
                p, ltp, a.price if a is not None else None, action, now, self.cfg)
            if why:
                if "flipped" in why.lower():
                    self._flip_labels.add(p.underlying)
                self._close(p, why, ltp)

    def square_off_all(self, reason: str = "Manual square-off") -> int:
        n = 0
        with self._io:
            for p in list(self._open()):
                try:
                    ltp = (self.broker.ltp([p.symbol]) or {}).get(p.symbol) or p.last_ltp or p.entry
                    self._close(p, reason, ltp)
                    n += 1
                except Exception as exc:
                    self.log("error", f"Exit {p.symbol} failed: {exc}")
        return n

    def _close(self, pos: ManagedPosition, reason: str, ltp: float, qty: int | None = None) -> None:
        held = self._broker_qty(pos.symbol)
        want = min(qty or pos.qty, pos.qty)
        sell = min(want, held) if held is not None else want
        if sell <= 0:
            self._finish(pos, pos.qty, None, "Closed outside the algo (no open quantity at the broker)")
            return
        self.log("info", f"EXIT {pos.symbol}: {reason} (premium {ltp:,.2f}, entry {pos.entry:,.2f})")
        filled, avg = self._execute("SELL", pos.symbol, sell, ltp, attempt=pos.exit_attempts, urgent=True)
        if filled <= 0:
            pos.exit_attempts += 1
            self.log("warn", f"Exit order for {pos.symbol} did not fill (attempt {pos.exit_attempts}); will retry")
            return
        self._finish(pos, filled, avg, reason)

    def _finish(self, pos: ManagedPosition, qty: int, exit_px: float | None, reason: str) -> None:
        cfg = next(iter(self.app_cfgs.values()))
        with self._state:
            if exit_px is not None:
                costs = self.app_cfgs.get(pos.underlying, cfg).costs
                pnl = (exit_px - pos.entry) * qty - leg_charges(pos.entry, qty, "BUY", costs) - leg_charges(exit_px, qty, "SELL", costs)
                self.day.realized += pnl
                if pnl < 0:
                    self.day.last_loss_at = self.now_fn().isoformat()
            else:
                pnl = None
            pos.qty -= qty
            if pnl is not None:
                pos.pnl = (pos.pnl or 0.0) + pnl
            if pos.qty <= 0:
                pos.status, pos.exit_price, pos.exit_reason = "CLOSED", exit_px, reason
                pos.closed_at = self.now_fn().isoformat(timespec="seconds")
        if exit_px is not None:
            self.log("info", f"Sold {qty} {pos.symbol} @ {exit_px:,.2f}: P&L ₹{pnl:,.0f} ({reason})")
        else:
            self.log("warn", f"{pos.symbol}: {reason}")
        self._persist()

    # ------------------------------------------------------------------ entries
    def _strat_hit(self, a) -> tuple[str, str, float, int] | None:
        """A fresh STRAT BUY (call) or STRAT SELL (put) on a recent completed candle. Same cross the chart tags."""
        d = getattr(a, "d", None)
        if d is None or "strat_score" not in getattr(d, "columns", []):
            return None
        sc = d["strat_score"]
        if len(sc) < 2:
            return None
        for bars_ago in range(self.cfg.max_signal_age_bars + 1):
            i = len(sc) - 1 - bars_ago
            if i < 1:
                break
            side = strat_cross(float(sc.iloc[i - 1]), float(sc.iloc[i]))
            if side:
                return side, f"strat:{sc.index[i]}", abs(float(sc.iloc[i])), bars_ago
        return None

    def _old_tag(self, a) -> str:
        """A BUY or SELL still painted on the chart, but too old for a new buy."""
        d = getattr(a, "d", None)
        if d is None or "strat_score" not in getattr(d, "columns", []):
            return ""
        sc = d["strat_score"]
        start = self.cfg.max_signal_age_bars + 1
        for bars_ago in range(start, start + 12):
            i = len(sc) - 1 - bars_ago
            if i < 1:
                break
            side = strat_cross(float(sc.iloc[i - 1]), float(sc.iloc[i]))
            if side:
                word = "BUY" if side == "CE" else "SELL"
                return f"{word} is on an older candle. It buys only the tag on the candle that just closed."
        return ""

    def _strat_plan(self, side: str, a) -> TradePlan | None:
        plan = getattr(a.decision, "plan", None)
        if plan is not None and plan.direction == side:
            return plan
        d = a.d
        atr = float(d["atr"].iloc[-1]) if "atr" in d.columns else 0.0
        if not atr or atr != atr or atr <= 0:
            return None
        price, sign = float(a.price), 1 if side == "CE" else -1
        return TradePlan(side, price, price - sign * atr, price + sign * atr, price + sign * 2 * atr, atr)

    def _entries(self, now: datetime, feeds: dict) -> None:
        for label in self.cfg.underlyings:
            a = feeds.get(label)
            if a is None:
                continue
            hits = []
            strat = self._strat_hit(a)
            if strat:
                side, sig, score, ago = strat
                plan = self._strat_plan(side, a)
                if plan is None:
                    self.checks[label] = "Strategy signal has no price levels"
                else:
                    hits.append((side, score, ago, sig, plan, "BUY" if side == "CE" else "SELL"))
            dec = a.decision
            if dec.action in ("CE", "PE") and dec.plan is not None:
                sig_time = str(dec.signal_time) if dec.signal_time is not None else ""
                hits.append((dec.action, dec.score, dec.bars_ago, sig_time, dec.plan, "BUY CE" if dec.action == "CE" else "BUY PE"))
            elif dec.action in ("CE", "PE") and not hits:
                self.checks[label] = "Signal has no trade plan"
            if not hits and dec.action not in ("CE", "PE"):
                self.checks[label] = self._old_tag(a) or "No BUY, SELL, BUY CE, or BUY PE"
            for action, score, ago, sig, plan, name in hits:
                if self._ready_for(label, action) == "stuck":
                    break
                if self._buy_option(now, label, a, action, score, ago, sig, plan, name, flip=label in self._flip_labels):
                    break

    def _ready_for(self, label: str, new_side: str) -> str:
        """'go' to buy. Another signal on the same side keeps the open trade and buys again. The opposite side is sold first."""
        for p in list(self._open()):
            if p.underlying != label or p.kind == new_side:
                continue
            ltp = (self.broker.ltp([p.symbol]) or {}).get(p.symbol) or p.last_ltp or p.entry
            held = "call" if p.kind == "CE" else "put"
            nxt = "put" if new_side == "PE" else "call"
            self._close(p, f"Signal flipped — sold the {held} to buy the {nxt}", ltp)
            if p.status == "OPEN":
                self.checks[label] = "Could not close the open option, so the new one was not bought"
                return "stuck"
            self._flip_labels.add(label)
        return "go"

    def _buy_option(self, now: datetime, label: str, a, action: str, score: float, bars_ago: int | None, sig_time: str,
                    plan: TradePlan, name: str, flip: bool = False) -> bool:
        """Buy the call (CE) or put (PE). Returns True when a position was opened."""
        app_cfg = self.app_cfgs[label]
        block = entry_block(self.cfg, self.day, len(self._open()), now, label, action, bars_ago, sig_time,
                            a.price, plan.entry, plan.atr, flip=flip)
        if not block and self.mode == "LIVE" and a.md.status != "LIVE":
            block = f"Market data is {a.md.status}, not LIVE - no real orders on delayed data"
        if block:
            self.checks[label] = block
            return False
        if self.cfg.require_chain_confirm:
            ok, why = self.chain_gate(label, plan.direction) if self.chain_gate else (False, "Option Chain Intelligence is not available")
            if not ok:
                self.checks[label] = why
                self.log("info", f"Skipped {label} {plan.direction}: {why}")
                return False
        try:
            snap = self.chain_fn(label, self.cfg.avoid_expiry_day)
            rec, msg = recommend_strike(snap, plan.direction, plan, a.price, app_cfg, score)
        except Exception as exc:
            self.checks[label] = f"Options chain unavailable: {str(exc)[:80]}"
            return False
        if rec is None:
            self.checks[label] = msg
            return False
        col = f"{plan.direction.lower()}_sym"
        symbol = snap.df.at[rec.strike, col] if col in snap.df.columns else None
        if not isinstance(symbol, str) or not symbol:
            self.checks[label] = "Contract symbol not provided by the chain"
            return False
        lot = app_cfg.risk.lot_size
        fresh = (self.broker.ltp([symbol]) or {}).get(symbol)      # the chain can be delayed; always price the order from a live quote
        if not fresh:
            self.checks[label] = f"No live price for {symbol}"
            return False
        funds = self.broker.funds().available
        lots, why = entry_lots(self.cfg, fresh, lot, funds, app_cfg.risk, plan.risk_pts, rec.delta)
        freeze = fo_contracts.freeze_qty(app_cfg.data.groww_trading_symbol, now.date(), app_cfg.data.groww_exchange)
        if freeze and lots * lot > freeze:
            lots = max(freeze // lot, 0)
        if lots < 1:
            self.checks[label] = why or "Order size exceeds the exchange limit"
            return False
        self.day.traded_signals[label] = sig_time           # one attempt per signal, whatever happens next
        self.log("info", f"{name} {label}: {symbol} x{lots} lot(s), score {score:.0f}, premium ~{fresh:,.2f}")
        filled, avg = self._execute("BUY", symbol, lots * lot, fresh, urgent=False)
        if filled <= 0:
            self.log("warn", f"Entry order for {symbol} did not fill; cancelled")
            self.checks[label] = "Entry order did not fill"
            self._persist()
            return False
        pos = new_position(self._new_id(), symbol, label, plan.direction, filled, lot, avg, self.cfg, rec.strike, snap.expiry.isoformat(),
                           plan.stop if self.cfg.exit_on_index_stop else None, sig_time, "algo", True, now.isoformat(timespec="seconds"))
        pos.last_ltp = avg
        with self._state:
            self.positions[pos.id] = pos
            self.day.trades += 1
        self.checks[label] = f"Entered {symbol}"
        self.log("info", f"Bought {filled} {symbol} @ {avg:,.2f}: SL {pos.sl:,.2f}, target {pos.target:,.2f}")
        self._persist()
        return True

    # ------------------------------------------------------------------ order execution
    def _broker_qty(self, symbol: str) -> int | None:
        """Open quantity at the executing broker (None if it cannot be read)."""
        try:
            return sum(p.qty for p in self.broker.positions() if p.symbol == symbol)
        except Exception as exc:
            self.log("warn", f"Could not read broker positions: {str(exc)[:80]}")
            return None

    def _execute(self, side: str, symbol: str, qty: int, ref: float, attempt: int = 0, urgent: bool = False,
                 exact_price: float | None = None, order_type: str | None = None) -> tuple[int, float]:
        """Place one order and wait for it. Returns (filled quantity, average price); unfilled remainders are cancelled."""
        if qty <= 0:
            raise ValueError("Invalid order quantity")
        if side == "BUY" and self.day.orders >= HARD_MAX_ORDERS_PER_DAY:
            self.halt(f"{HARD_MAX_ORDERS_PER_DAY} orders placed today (safety ceiling)")
            raise RuntimeError("Daily order ceiling reached")
        broker = self.broker
        use_market = order_type == "MARKET" or (urgent and attempt >= self.cfg.market_after_attempts)
        price = None if use_market else (exact_price if exact_price else limit_price(side, ref, self.cfg, attempt))
        oid = broker.place(symbol, side, qty, "MARKET" if use_market else "LIMIT", price, self.cfg.product)
        self.day.orders += 1
        self.log("info", f"{broker.name} order {oid}: {side} {qty} {symbol} " + ("MARKET" if use_market else f"LIMIT {price:,.2f}"))
        order = broker.order(oid)
        for _ in range(int(self.cfg.fill_timeout_s)):
            if order.status != OPEN:
                break
            self.sleep(1)
            order = broker.order(oid)
        if order.status == OPEN:
            try:
                broker.cancel(oid)
            except Exception as exc:
                self.log("warn", f"Cancel of {oid} failed: {str(exc)[:80]}")
            order = broker.order(oid)
        if order.status == "REJECTED":
            self.log("error", f"Order {oid} rejected: {order.remark or 'no reason given'}")
        return int(order.filled), float(order.avg_price or ref)

    def _reconcile(self) -> None:
        """LIVE only: make our records agree with what the broker actually holds."""
        self._last_reconcile = time.monotonic()
        held = {p.symbol: p.qty for p in self.broker.positions()}
        for p in self._open():
            have = held.get(p.symbol, 0)
            if have <= 0:
                self._finish(p, p.qty, None, "Closed outside the algo (not in the broker's positions)")
            elif have < p.qty:
                self.log("warn", f"{p.symbol}: broker holds {have}, records said {p.qty}; adjusted")
                p.qty = have

    # ------------------------------------------------------------------ manual trading
    def manual_order(self, label: str, symbol: str, side: str, lots: int, lot_size: int, order_type: str, price: float | None,
                     kind: str = "", strike: float = 0.0, expiry: str = "", ref_ltp: float = 0.0, manage: bool = False) -> str:
        """Place a manual order through the same guards as the algo. Returns a message for the user."""
        with self._io:
            if lots < 1 or lots > HARD_MAX_LOTS:
                return f"Lots must be between 1 and {HARD_MAX_LOTS}"
            qty = lots * lot_size
            if order_type == "LIMIT" and not price:
                return "Enter a limit price"
            if side == "BUY":
                funds = self.broker.funds().available
                need = (price or ref_ltp) * qty
                if need > funds:
                    return f"Not enough funds: need about ₹{need:,.0f}, available ₹{funds:,.0f}"
                filled, avg = self._execute("BUY", symbol, qty, ref_ltp or price or 0.0, exact_price=price if order_type == "LIMIT" else None,
                                            order_type=order_type)
                if filled <= 0:
                    return "Order was not filled and has been cancelled"
                pos = new_position(self._new_id(), symbol, label, kind or ("CE" if symbol.endswith("CE") else "PE"), filled, lot_size, avg, self.cfg,
                                   strike, expiry, None, "", "manual", manage, self.now_fn().isoformat(timespec="seconds"))
                pos.last_ltp = avg
                with self._state:
                    self.positions[pos.id] = pos
                self.log("info", f"Manual BUY filled: {filled} {symbol} @ {avg:,.2f}")
                self._persist()
                return f"Bought {filled} {symbol} @ ₹{avg:,.2f}" + (" - exits managed by the algo" if manage else "")
            held = self._broker_qty(symbol)
            if not held or held <= 0:
                return "Nothing to sell: this app only sells contracts you hold (no short selling)"
            sell = min(qty, held)
            filled, avg = self._execute("SELL", symbol, sell, ref_ltp or price or 0.0, exact_price=price if order_type == "LIMIT" else None,
                                        order_type=order_type, urgent=True)
            if filled <= 0:
                return "Order was not filled and has been cancelled"
            self._settle_sale(symbol, filled, avg, "Manual sell")
            return f"Sold {filled} {symbol} @ ₹{avg:,.2f}"

    def _settle_sale(self, symbol: str, filled: int, avg: float, reason: str) -> None:
        remaining = filled
        for p in self._open():
            if p.symbol == symbol and remaining > 0:
                take = min(p.qty, remaining)
                self._finish(p, take, avg, reason)
                remaining -= take
        self.log("info", f"{reason}: sold {filled} {symbol} @ {avg:,.2f}")
        self._persist()

    def exit_symbol(self, symbol: str) -> str:
        """Sell everything held in one contract (marketable limit with retries). Works for any broker position."""
        with self._io:
            held = self._broker_qty(symbol)
            if not held or held <= 0:
                return "Nothing to exit: no open quantity in this contract"
            ltp = (self.broker.ltp([symbol]) or {}).get(symbol)
            if not ltp:
                return "No live price for this contract right now"
            filled = 0
            for attempt in range(self.cfg.market_after_attempts + 1):
                got, avg = self._execute("SELL", symbol, held - filled, ltp, attempt=attempt, urgent=True)
                if got:
                    self._settle_sale(symbol, got, avg, "Manual exit")
                    filled += got
                if filled >= held:
                    break
            return f"Sold {filled} of {held} {symbol}" if filled else "Exit order was not filled; try again"

    # ------------------------------------------------------------------ view
    def snapshot(self) -> dict:
        with self._state:
            return {"running": self.running, "mode": self.mode, "armed": self.live_armed, "day": asdict(self.day),
                    "positions": [asdict(p) for p in self.positions.values()], "events": list(self.events)[-80:],
                    "checks": dict(self.checks), "last_error": self.last_error, "cfg": self.cfg,
                    "unrealized": self._unrealized(), "paper_realized": self.paper.realized if self.paper else 0.0}


# ----------------------------------------------------------------------------- production data feeds
def make_analysis_fn(client, app_cfgs: dict, algo_cfg: AlgoConfig, ttl: float = 10.0, bias_fn=None):
    from analysis import BARS_FETCHED, build_analysis
    from config import INTERVAL_MINUTES
    from data_provider import fetch_recent

    cache: dict = {}

    def fn(label: str):
        hit = cache.get(label)
        if hit and time.monotonic() - hit[0] < ttl:
            return hit[1]
        cfg = app_cfgs[label]
        bias = bias_fn(INTERVAL_MINUTES[algo_cfg.interval]) if bias_fn and label == "NIFTY 50" else None
        a = build_analysis(fetch_recent(algo_cfg.pref, client, algo_cfg.interval, BARS_FETCHED, cfg.data), cfg, bias)
        cache[label] = (time.monotonic(), a)
        return a
    return fn


def make_chain_fn(client, app_cfgs: dict):
    from data_provider import now_local
    from options_chain import fetch_chain, list_expiries

    def fn(label: str, avoid_today: bool):
        cfg = app_cfgs[label]
        today = now_local(cfg.data).date()
        exps = list_expiries(client, cfg, today, 4)
        if avoid_today and len(exps) > 1 and exps[0] == today:
            exps = exps[1:]
        if not exps:
            raise RuntimeError("No upcoming expiries")
        return fetch_chain(client, cfg, exps[0])
    return fn
