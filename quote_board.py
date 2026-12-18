"""Latest prices, polled from Groww in the background and served on localhost.

The page reads this once a second from the browser and updates the numbers in place,
so the option chain and the index price move without a Streamlit rerun.
"""
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def _num(v):
    if isinstance(v, dict):
        v = v.get("ltp")
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if f > 0 else None


class QuoteBoard:
    def __init__(self):
        self._lock = threading.Lock()
        self._px: dict[str, float] = {}
        self.client = None
        self.exchange = "NSE"
        self.index = ""
        self.options: list[str] = []
        self._live = ""
        self.touched = 0.0
        self.port = 0
        self._started = False

    def watch(self, client, exchange: str = "NSE", index: str = "", options: list[str] | None = None) -> str:
        with self._lock:
            self.client = client
            self.exchange = exchange or "NSE"
            if index:
                self.index = index
            if options is not None:
                self.options = [s for s in options if s]
            self.touched = time.time()
        self._ensure()
        return self.url()

    def seen(self) -> None:
        """The open chart asked for prices, so keep polling. A Streamlit rerun is not required."""
        with self._lock:
            self.touched = time.time()

    def _idle(self) -> bool:
        with self._lock:
            return time.time() - self.touched > 90

    def follow(self, symbol: str) -> str:
        """Serve the latest Yahoo tick for `symbol` on the same local quote URL the chart already polls."""
        with self._lock:
            self._live = symbol
            self.touched = time.time()
        self._ensure()
        return self.url()

    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}/quotes" if self.port else ""

    def snapshot(self) -> dict[str, float]:
        with self._lock:
            return dict(self._px)

    def _ensure(self) -> None:
        if self._started:
            return
        self._started = True
        board = self

        class Handler(BaseHTTPRequestHandler):
            def _send(self, code: int, body: bytes = b"") -> None:
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Access-Control-Allow-Private-Network", "true")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                if body:
                    self.wfile.write(body)

            def do_OPTIONS(self):
                self._send(204)

            def do_GET(self):
                board.seen()
                self._send(200, json.dumps(board.snapshot()).encode())

            def log_message(self, *args):
                pass

        httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = httpd.server_address[1]
        threading.Thread(target=httpd.serve_forever, name="fo-quote-http", daemon=True).start()
        threading.Thread(target=self._loop, name="fo-quotes", daemon=True).start()

    def _loop(self) -> None:
        while True:
            idle = self._idle()
            if not idle:
                try:
                    self._pull()
                except Exception:
                    pass
            time.sleep(5 if idle else 1)

    def _pull(self) -> None:
        with self._lock:
            client, exchange, index, options, live = self.client, self.exchange, self.index, list(self.options), self._live
        got: dict[str, float] = {}
        if live:
            try:
                from live_stream import get_hub
                hub = get_hub()
                hub.watch_yahoo(live)
                tick = hub.last(live)
                prev = self.snapshot().get(live)
                if tick and tick.price > 0 and (prev is None or abs(tick.price - prev) / prev <= 0.004):
                    got[live] = float(tick.price)
            except Exception:
                pass
        if client is None:
            if got:
                with self._lock:
                    self._px.update(got)
            return
        if index:
            try:
                q = client.get_quote(exchange=getattr(client, f"EXCHANGE_{exchange}"), segment=client.SEGMENT_CASH,
                                     trading_symbol=index) or {}
                px = _num(q.get("last_price"))
                if px:
                    got[index] = px
            except Exception:
                pass
        for i in range(0, len(options), 40):
            chunk = options[i:i + 40]
            keys = tuple(f"{exchange}_{s}" for s in chunk)
            try:
                resp = client.get_ltp(exchange_trading_symbols=keys, segment=client.SEGMENT_FNO, timeout=10) or {}
            except Exception:
                resp = {}
            for s, k in zip(chunk, keys):
                px = _num(resp.get(k))
                if px:
                    got[s] = px
        if got:
            with self._lock:
                self._px.update(got)
