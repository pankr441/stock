"""Watchlist instruments and their symbols on Yahoo Finance / Groww."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Instrument:
    name: str
    yahoo: str            # Yahoo Finance symbol
    groww: str = ""       # Groww symbol, e.g. NSE-RELIANCE (India only)
    exchange: str = "NSE"

    @property
    def trading_symbol(self) -> str:
        return self.groww.split("-", 1)[1] if self.groww else self.yahoo.removesuffix(".NS")


def stock(symbol: str, name: str | None = None, market: str = "IN") -> Instrument:
    symbol = symbol.strip().upper()
    if market == "US":
        return Instrument(name or symbol, symbol, exchange="US")
    symbol = symbol.removesuffix(".NS")
    return Instrument(name or symbol, f"{symbol}.NS", f"NSE-{symbol}")


INDICES = [
    Instrument("Nifty 50", "^NSEI", "NSE-NIFTY"),
    Instrument("Bank Nifty", "^NSEBANK", "NSE-BANKNIFTY"),
    Instrument("Sensex", "^BSESN", "BSE-SENSEX", exchange="BSE"),
]

STOCK_SYMBOLS = [
    "RELIANCE", "TCS", "HDFCBANK", "INFY", "ICICIBANK",
    "SBIN", "ITC", "BHARTIARTL", "LT", "WIPRO", "AXISBANK",
]

US_INDICES = [
    Instrument("S&P 500", "^GSPC", exchange="US"),
    Instrument("Nasdaq Composite", "^IXIC", exchange="US"),
    Instrument("Dow Jones", "^DJI", exchange="US"),
]

US_SYMBOLS = ["SPY", "QQQ", "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA", "JPM", "V"]

_PRESETS: dict[str, dict[str, Instrument]] = {
    "IN": {**{i.name: i for i in INDICES}, **{s: stock(s) for s in STOCK_SYMBOLS}},
    "US": {**{i.name: i for i in US_INDICES}, **{s: stock(s, market="US") for s in US_SYMBOLS}},
}
_DEFAULTS = {
    "IN": ["Nifty 50", "Bank Nifty", "RELIANCE", "TCS", "HDFCBANK", "INFY"],
    "US": ["S&P 500", "Nasdaq Composite", "AAPL", "MSFT", "NVDA", "TSLA"],
}


def presets(market: str) -> dict[str, Instrument]:
    return _PRESETS[market]


def default_watchlist(market: str) -> list[str]:
    return list(_DEFAULTS[market])
