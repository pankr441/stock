"""Broker layer for the F&O panel: the real Groww account and a paper broker behind one small interface.

Both brokers expose: funds(), positions(), orders(), ltp(symbols), place(...), order(id), cancel(id).
Only long options are ever traded: the engine buys to open and sells to close (reduce-only), never sells to open.
Groww responses are parsed defensively (several field names are tried); the F&O page has a read-only
"Test account access" button that shows the raw responses so a mismatch is visible before any order is placed.
"""
import itertools
import threading
import time
from dataclasses import asdict, dataclass
from datetime import date

from config import CostConfig
from risk_management import leg_charges

TICK = 0.05
FILLED, OPEN, CANCELLED, REJECTED = "FILLED", "OPEN", "CANCELLED", "REJECTED"
_FILLED_WORDS = {"COMPLETE", "COMPLETED", "EXECUTED", "FILLED", "TRADED"}
_CANCEL_WORDS = {"CANCELLED", "CANCELED", "EXPIRED"}
_REJECT_WORDS = {"REJECTED", "FAILED", "REJECT"}


def round_tick(price: float) -> float:
    """Nearest valid option price (NSE tick 0.05), never below one tick."""
    return max(round(round(price / TICK) * TICK, 2), TICK)


def norm_status(raw, filled: float = 0, qty: float = 0) -> str:
    s = str(raw or "").upper().replace(" ", "_")
    if s in _FILLED_WORDS or (qty and filled >= qty > 0):
        return FILLED
    if s in _CANCEL_WORDS or s.startswith("CANCEL"):
        return CANCELLED
    if s in _REJECT_WORDS or s.startswith("REJECT"):
        return REJECTED
    return OPEN


def _num(x, default=None):
    try:
        v = float(x)
        return v if v == v else default
    except (TypeError, ValueError):
        return default


def _net_qty(r: dict) -> float:
    qty = _num(r.get("quantity"))
    if qty is None:
        qty = (_num(r.get("credit_quantity"), 0) or 0) - (_num(r.get("debit_quantity"), 0) or 0)
    return qty or 0


def position_book_pnl(rows: list[dict], ltps: dict[str, float]) -> tuple[float, float]:
    """(closed profit, open profit). Groww sends quantities and prices, not a profit figure."""
    closed_pnl = open_pnl = 0.0
    for r in rows:
        bought, sold = _num(r.get("credit_quantity"), 0) or 0, _num(r.get("debit_quantity"), 0) or 0
        buy_px, sell_px = _num(r.get("credit_price"), 0) or 0, _num(r.get("debit_price"), 0) or 0
        closed = min(bought, sold)
        if closed:
            closed_pnl += (sell_px - buy_px) * closed
        qty = _net_qty(r)
        px = ltps.get(str(r.get("trading_symbol") or ""))
        if not qty or not px:
            continue
        avg = _num(r.get("net_price")) or (buy_px if qty > 0 else sell_px)
        open_pnl += (px - float(avg)) * qty
    return closed_pnl, open_pnl


def _first(d: dict, *keys, default=None):
    for k in keys:
        if d.get(k) not in (None, ""):
            return d[k]
    return default


@dataclass
class Funds:
    available: float
    used: float = 0.0
    note: str = ""


@dataclass
class BrokerPosition:
    symbol: str
    qty: int                      # net quantity (positive = long)
    avg: float
    ltp: float | None = None
    product: str = "MIS"

    @property
    def pnl(self) -> float | None:
        return None if self.ltp is None else (self.ltp - self.avg) * self.qty


@dataclass
class BrokerOrder:
    order_id: str
    symbol: str
    side: str
    qty: int
    filled: int = 0
    price: float = 0.0
    avg_price: float = 0.0
    status: str = OPEN
    order_type: str = "LIMIT"
    created: str = ""
    remark: str = ""


# ----------------------------------------------------------------------------- Groww (real account)
class GrowwBroker:
    name, is_live = "Groww", True

    def __init__(self, client, exchange: str = "NSE", segment: str | None = None):
        self.client, self.exchange = client, exchange
        self._segment = segment
        self._seq = itertools.count(1)

    @property
    def _seg(self) -> str:
        return self._segment or self.client.SEGMENT_FNO

    def funds(self) -> Funds:
        m = self.client.get_available_margin_details(timeout=10) or {}
        fno = m.get("fno_margin_details") or {}
        avail = _num(_first(fno, "option_buy_balance_available", "net_fno_balance_available"))
        if avail is None:
            avail = _num(_first(m, "clear_cash", "available_cash"), 0.0)
        used = _num(_first(m, "net_margin_used"), 0.0)
        return Funds(float(avail), float(used))

    def positions(self) -> list[BrokerPosition]:
        resp = self.client.get_positions_for_user(segment=self._seg, timeout=10) or {}
        out = []
        for r in resp.get("positions") or []:
            qty = _num(r.get("quantity"))
            if qty is None:
                qty = (_num(r.get("credit_quantity"), 0) or 0) - (_num(r.get("debit_quantity"), 0) or 0)
            if not qty:
                continue
            avg = _num(r.get("net_price")) or _num(r.get("credit_price" if qty > 0 else "debit_price"), 0.0)
            out.append(BrokerPosition(str(r.get("trading_symbol", "")), int(qty), float(avg or 0), None, str(r.get("product") or "MIS")))
        return out

    def book_pnl(self) -> tuple[float, float, int]:
        """Groww F&O profit: closed, still open, and how many contracts are open."""
        resp = self.client.get_positions_for_user(segment=self._seg, timeout=10) or {}
        rows = resp.get("positions") or []
        symbols = [str(r.get("trading_symbol") or "") for r in rows if _net_qty(r)]
        closed_pnl, open_pnl = position_book_pnl(rows, self.ltp([s for s in symbols if s]) if symbols else {})
        return closed_pnl, open_pnl, sum(1 for r in rows if _net_qty(r))

    def _order(self, r: dict) -> BrokerOrder:
        qty = int(_num(r.get("quantity"), 0) or 0)
        filled = int(_num(_first(r, "filled_quantity", "traded_quantity"), 0) or 0)
        return BrokerOrder(
            str(_first(r, "groww_order_id", "order_id", default="")), str(r.get("trading_symbol", "")),
            str(r.get("transaction_type", "")).upper(), qty, filled, float(_num(r.get("price"), 0) or 0),
            float(_num(_first(r, "average_fill_price", "average_price", "avg_price"), 0) or 0),
            norm_status(_first(r, "order_status", "status"), filled, qty), str(r.get("order_type", "")),
            str(_first(r, "created_at", "exchange_time", default="")), str(r.get("remark") or ""))

    def orders(self) -> list[BrokerOrder]:
        resp = self.client.get_order_list(page=0, page_size=50, segment=self._seg, timeout=10) or {}
        return [self._order(r) for r in resp.get("order_list") or []]

    def order(self, order_id: str) -> BrokerOrder:
        r = self.client.get_order_status(segment=self._seg, groww_order_id=order_id, timeout=10) or {}
        o = self._order({**r, "groww_order_id": order_id})
        if not o.symbol:                                   # a bare status reply: fill in the details from the order list
            for x in self.orders():
                if x.order_id == order_id:
                    return x
        return o

    def ltp(self, symbols: list[str]) -> dict[str, float]:
        out: dict[str, float] = {}
        for i in range(0, len(symbols), 40):
            chunk = symbols[i:i + 40]
            keys = tuple(f"{self.exchange}_{s}" for s in chunk)
            try:
                resp = self.client.get_ltp(exchange_trading_symbols=keys, segment=self._seg, timeout=10) or {}
            except Exception:
                resp = {}
            for s, k in zip(chunk, keys):
                v = resp.get(k)
                v = _num(v.get("ltp") if isinstance(v, dict) else v)
                if v:
                    out[s] = v
        for s in symbols:                                  # fall back to a full quote when the batch call returned nothing
            if s not in out:
                try:
                    q = self.client.get_quote(exchange=self.exchange, segment=self._seg, trading_symbol=s) or {}
                    v = _num(q.get("last_price"))
                    if v:
                        out[s] = v
                except Exception:
                    pass
        return out

    def place(self, symbol: str, side: str, qty: int, order_type: str, price: float | None = None, product: str = "MIS") -> str:
        c = self.client
        products = {"NRML": c.PRODUCT_NRML, "CNC": getattr(c, "PRODUCT_CNC", "CNC"), "MIS": c.PRODUCT_MIS}
        prefix = "eq" if self._seg == getattr(c, "SEGMENT_CASH", "CASH") else "fo"
        resp = c.place_order(
            validity=c.VALIDITY_DAY, exchange=self.exchange, order_type=c.ORDER_TYPE_MARKET if order_type == "MARKET" else c.ORDER_TYPE_LIMIT,
            product=products.get(product, c.PRODUCT_MIS), quantity=int(qty), segment=self._seg, trading_symbol=symbol,
            transaction_type=c.TRANSACTION_TYPE_BUY if side == "BUY" else c.TRANSACTION_TYPE_SELL,
            price=0.0 if order_type == "MARKET" else float(price), order_reference_id=f"{prefix}{int(time.time() * 1000) % 10**11}{next(self._seq) % 1000:03d}",
            timeout=15)
        oid = (resp or {}).get("groww_order_id")
        if not oid:
            raise RuntimeError(f"Order not accepted: {resp}")
        return str(oid)

    def cancel(self, order_id: str) -> None:
        self.client.cancel_order(groww_order_id=order_id, segment=self._seg, timeout=10)


# ----------------------------------------------------------------------------- paper broker
class PaperBroker:
    """Simulated fills against live option prices, with the app's charge model. Same interface as GrowwBroker."""
    name, is_live = "Paper", False

    def __init__(self, ltp_fn, capital: float = 200_000.0, costs: CostConfig | None = None, slippage: float = 0.5):
        self.ltp_fn, self.costs, self.slippage = ltp_fn, costs or CostConfig(), slippage
        self.cash, self.start_cash = float(capital), float(capital)
        self._pos: dict[str, list[float]] = {}             # symbol -> [qty, avg]
        self._orders: dict[str, BrokerOrder] = {}
        self._seq = itertools.count(1)
        self.realized = 0.0                                # net of charges
        self._lock = threading.RLock()

    # -- interface
    def funds(self) -> Funds:
        with self._lock:
            return Funds(self.cash, max(self.start_cash - self.cash, 0.0), "Paper account")

    def positions(self) -> list[BrokerPosition]:
        with self._lock:
            return [BrokerPosition(s, int(q), float(a)) for s, (q, a) in self._pos.items() if q]

    def orders(self) -> list[BrokerOrder]:
        with self._lock:
            for o in self._orders.values():
                self._try_fill(o)
            return list(self._orders.values())[::-1]

    def order(self, order_id: str) -> BrokerOrder:
        with self._lock:
            o = self._orders[order_id]
            self._try_fill(o)
            return o

    def ltp(self, symbols: list[str]) -> dict[str, float]:
        return self.ltp_fn(symbols)

    def place(self, symbol: str, side: str, qty: int, order_type: str, price: float | None = None, product: str = "MIS") -> str:
        with self._lock:
            oid = f"PAPER{next(self._seq):06d}"
            o = BrokerOrder(oid, symbol, side, int(qty), 0, float(price or 0), 0.0, OPEN, order_type, time.strftime("%Y-%m-%d %H:%M:%S"))
            if side == "SELL" and (self._pos.get(symbol, [0])[0] < qty):
                o.status, o.remark = REJECTED, "Paper broker: cannot sell more than the open quantity"
            self._orders[oid] = o
            self._try_fill(o)
            return oid

    def cancel(self, order_id: str) -> None:
        with self._lock:
            o = self._orders[order_id]
            if o.status == OPEN:
                o.status = CANCELLED

    # -- simulation
    def _try_fill(self, o: BrokerOrder) -> None:
        if o.status != OPEN:
            return
        ltp = self.ltp_fn([o.symbol]).get(o.symbol)
        if not ltp:
            return
        buy = o.side == "BUY"
        if o.order_type != "MARKET" and ((buy and o.price < ltp) or (not buy and o.price > ltp)):
            return                                          # limit not marketable yet
        px = round_tick(ltp + self.slippage if buy else ltp - self.slippage)
        if o.order_type != "MARKET":
            px = round_tick(min(px, o.price) if buy else max(px, o.price))
        cost = px * o.qty
        fee = leg_charges(px, o.qty, o.side, self.costs)
        if buy and cost + fee > self.cash:
            o.status, o.remark = REJECTED, "Paper broker: insufficient funds"
            return
        q, avg = self._pos.get(o.symbol, [0, 0.0])
        if buy:
            self._pos[o.symbol] = [q + o.qty, (q * avg + cost) / (q + o.qty)]
            self.cash -= cost + fee
            self.realized -= fee
        else:
            self._pos[o.symbol] = [q - o.qty, avg]
            self.cash += cost - fee
            self.realized += (px - avg) * o.qty - fee
        o.filled, o.avg_price, o.status = o.qty, px, FILLED

    # -- persistence
    def snapshot(self) -> dict:
        with self._lock:
            return {"cash": self.cash, "start_cash": self.start_cash, "realized": self.realized, "pos": self._pos,
                    "orders": [asdict(o) for o in self._orders.values()][-100:], "seq": next(self._seq)}

    def restore(self, s: dict) -> None:
        with self._lock:
            self.cash, self.start_cash, self.realized = s["cash"], s["start_cash"], s["realized"]
            self._pos = {k: list(v) for k, v in s["pos"].items()}
            self._orders = {o["order_id"]: BrokerOrder(**o) for o in s["orders"]}
            self._seq = itertools.count(int(s.get("seq", 1)))


class ChainQuoteBroker:
    """Paper prices for a Yahoo option: UNDERLYING|YYYY-MM-DD|C|strike. No real orders."""

    name, is_live = "Yahoo", False

    def __init__(self, app_cfgs: dict):
        self.app_cfgs = app_cfgs
        self._cache: dict = {}

    def ltp(self, symbols: list[str]) -> dict[str, float]:
        out = {}
        for raw in symbols:
            parts = str(raw).split("|")
            if len(parts) != 4:
                continue
            underlying, exp, right, strike = parts
            try:
                snap = self._chain(underlying, date.fromisoformat(exp))
                k = float(strike)
                idx = snap.df.index.to_numpy(float)
                i = int(abs(idx - k).argmin())
                if abs(float(idx[i]) - k) > 0.02:
                    continue
                col = "ce_ltp" if right == "C" else "pe_ltp"
                px = float(snap.df.iloc[i][col])
            except Exception:
                continue
            if px == px and px > 0:
                out[raw] = px
        return out

    def _chain(self, underlying: str, expiry: date):
        key = (underlying, expiry)
        hit = self._cache.get(key)
        if hit and time.monotonic() - hit[0] < 20:
            return hit[1]
        cfg = next(c for c in self.app_cfgs.values() if c.data.options_symbol == underlying)
        from options_chain import fetch_chain
        snap = fetch_chain(None, cfg, expiry)
        self._cache[key] = (time.monotonic(), snap)
        return snap

    def funds(self):
        raise RuntimeError("No US broker account")

    def positions(self):
        return []

    def orders(self):
        return []
