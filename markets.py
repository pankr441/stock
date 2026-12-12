"""Market definitions (India / US) and the per-market default configuration.

Adding a market means adding one `MarketSpec`; the rest of the app reads everything market-specific
(hours, time zone, currency, contract size, costs, instruments) from the `AppConfig` built here.
"""
from dataclasses import dataclass, field, replace

from config import (AppConfig, CostConfig, DatabaseConfig, DataConfig, OptionsConfig, RiskConfig, SignalConfig)


@dataclass(frozen=True)
class Underlying:
    label: str
    yahoo: str
    name: str
    options_symbol: str | None = None
    strike_step: float = 1.0
    groww_symbol: str | None = None
    groww_trading_symbol: str | None = None
    groww_exchange: str = "NSE"
    lot_size: int | None = None        # units per option lot (None -> market default). Verify against the NSE/BSE circular.
    premium_pct: float | None = None   # rough ATM premium as % of spot, used by the backtest's option model


@dataclass(frozen=True)
class MarketSpec:
    key: str
    label: str
    tz: str
    tz_label: str
    open: tuple
    close: tuple
    currency: str
    contract_size: int
    lot_word: str
    underlyings: tuple
    has_groww: bool
    default_custom: str          # default custom symbol in forms
    custom_suffix: str = ""      # appended to plain symbols (".NS" for NSE)
    custom_label: str = "Custom symbol..."
    index_names: dict = field(default_factory=dict)


def _nse_stock(symbol: str, lot: int | None) -> Underlying:
    """An NSE stock with F&O. Option details come from Groww; lot sizes change - check the NSE circular."""
    return Underlying(f"{symbol} (stock)", f"{symbol}.NS", symbol, options_symbol=None, strike_step=1.0,
                      groww_symbol=f"NSE-{symbol}", groww_trading_symbol=symbol, lot_size=lot, premium_pct=2.5)


# Common F&O stocks and their option lot sizes at the time of writing (they are revised periodically).
_NSE_STOCKS = {"RELIANCE": 500, "TCS": 175, "HDFCBANK": 550, "INFY": 400, "ICICIBANK": 700, "SBIN": 750,
               "ITC": 1600, "AXISBANK": 625, "LT": 175, "BHARTIARTL": 475}

MARKETS: dict[str, MarketSpec] = {
    "IN": MarketSpec(
        key="IN", label="🇮🇳 Indian Stock Market (NSE)", tz="Asia/Kolkata", tz_label="IST", open=(9, 15), close=(15, 30),
        currency="₹", contract_size=65, lot_word="lot", has_groww=True, default_custom="WIPRO", custom_suffix=".NS",
        custom_label="Custom NSE stock...",
        underlyings=(
            Underlying("NIFTY 50", "^NSEI", "NIFTY 50", strike_step=50.0, groww_symbol="NSE-NIFTY", groww_trading_symbol="NIFTY",
                       lot_size=65, premium_pct=0.5),
            Underlying("BANK NIFTY", "^NSEBANK", "BANK NIFTY", strike_step=100.0, groww_symbol="NSE-BANKNIFTY",
                       groww_trading_symbol="BANKNIFTY", lot_size=30, premium_pct=0.6),
            Underlying("SENSEX", "^BSESN", "SENSEX", strike_step=100.0, groww_symbol="BSE-SENSEX", groww_trading_symbol="SENSEX",
                       groww_exchange="BSE", lot_size=20, premium_pct=0.5),
            *[_nse_stock(s, lot) for s, lot in _NSE_STOCKS.items()],
        )),
    "US": MarketSpec(
        key="US", label="🇺🇸 US Stock Market (NYSE / Nasdaq)", tz="America/New_York", tz_label="ET", open=(9, 30), close=(16, 0),
        currency="$", contract_size=100, lot_word="contract", has_groww=False, default_custom="AAPL",
        underlyings=(
            Underlying("SPY - S&P 500 ETF", "SPY", "SPY", options_symbol="SPY"),
            Underlying("QQQ - Nasdaq-100 ETF", "QQQ", "QQQ", options_symbol="QQQ"),
            Underlying("IWM - Russell 2000 ETF", "IWM", "IWM", options_symbol="IWM"),
            Underlying("DIA - Dow Jones ETF", "DIA", "DIA", options_symbol="DIA"),
            Underlying("S&P 500 index (no volume)", "^GSPC", "S&P 500", options_symbol="^SPX"),
        )),
}


def custom_underlying(market: MarketSpec, symbol: str) -> Underlying:
    sym = symbol.strip().upper()
    if market.key == "IN":
        base = sym.removesuffix(".NS")
        u = _nse_stock(base, _NSE_STOCKS.get(base, 1))   # unknown stock: lot size 1 until the user sets it in Settings
        return Underlying(f"{base} (custom)", u.yahoo, base, strike_step=1.0, groww_symbol=u.groww_symbol,
                          groww_trading_symbol=base, lot_size=u.lot_size, premium_pct=2.5)
    if market.custom_suffix and not sym.startswith("^") and "." not in sym:
        sym += market.custom_suffix
    return Underlying(sym, sym, sym, options_symbol=sym)


def build_config(market: MarketSpec, u: Underlying) -> AppConfig:
    """Defaults appropriate to the market and instrument. The UI may override any value."""
    is_in = market.key == "IN"
    data = DataConfig(
        market=market.key, tz=market.tz, tz_label=market.tz_label, session_open=market.open, session_close=market.close,
        currency=market.currency, lot_word=market.lot_word, name=u.name, yahoo_symbol=u.yahoo, options_symbol=u.options_symbol,
        call_label="CE" if is_in else "CALL", put_label="PE" if is_in else "PUT",
        options_source="groww" if is_in else ("yahoo" if u.options_symbol else "none"), groww_enabled=market.has_groww,
        groww_exchange=u.groww_exchange, groww_symbol=u.groww_symbol or "", groww_trading_symbol=u.groww_trading_symbol or "",
        strike_step=u.strike_step, use_futures_volume=is_in)
    if is_in:
        risk = replace(RiskConfig(), lot_size=u.lot_size or market.contract_size, atm_premium_pct=u.premium_pct or RiskConfig().atm_premium_pct)
        costs, opts = CostConfig(), OptionsConfig()
        db = DatabaseConfig(mongo_db="signals_in", local_dir="data/in")
    else:
        risk = RiskConfig(capital=25_000.0, lot_size=market.contract_size, atm_premium_pct=0.5, square_off=(15, 45))
        costs = CostConfig(brokerage_per_order=0.0, stt_sell_pct=0.0, exchange_txn_pct=0.0, sebi_pct=0.0, stamp_buy_pct=0.0,
                           gst_pct=0.0, slippage_points=0.02, per_unit_fee=0.0065)
        opts = OptionsConfig(strikes_each_side=6, min_oi=500, min_volume=100, min_premium=0.30, max_spread_pct=8.0,
                             max_chain_age_s=180)
        db = DatabaseConfig(mongo_db="signals_us", local_dir="data/us")
    return AppConfig(data=data, risk=risk, costs=costs, options=opts, db=db, signal=SignalConfig())
