"""Central, immutable configuration for the NIFTY options signal analyzer.

Everything tunable lives here. The Streamlit UI builds an `AppConfig` from widgets with
`dataclasses.replace`, so no module reads global mutable state.
"""
import os
from dataclasses import dataclass, field

INTERVAL_MINUTES = {"1m": 1, "3m": 3, "5m": 5, "15m": 15, "30m": 30, "1h": 60}


@dataclass(frozen=True)
class DataConfig:
    """Market + underlying being analysed. Built per market by `markets.build_config`."""
    market: str = "IN"                    # IN | US
    tz: str = "Asia/Kolkata"              # IANA zone of the exchange
    tz_label: str = "IST"
    session_open: tuple = (9, 15)
    session_close: tuple = (15, 30)
    currency: str = "₹"
    lot_word: str = "lot"
    name: str = "NIFTY 50"
    call_label: str = "CE"                # how the market names the instruments
    put_label: str = "PE"
    yahoo_symbol: str = "^NSEI"
    options_symbol: str | None = None     # Yahoo ticker used for the options chain (US)
    options_source: str = "groww"         # groww | yahoo | none
    groww_enabled: bool = True            # Groww only covers Indian markets
    groww_exchange: str = "NSE"
    groww_symbol: str = "NSE-NIFTY"
    groww_trading_symbol: str = "NIFTY"
    strike_step: float = 50.0
    use_futures_volume: bool = True       # index has no volume; borrow NIFTY futures volume (Groww only)
    refresh_seconds: int = 15
    chain_refresh_seconds: int = 60


@dataclass(frozen=True)
class IndicatorConfig:
    ema_periods: tuple = (9, 20, 50)
    rsi_period: int = 14
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    bb_period: int = 20
    bb_std: float = 2.0
    atr_period: int = 14
    volume_ma_period: int = 20


@dataclass(frozen=True)
class PatternConfig:
    trend_lookback: int = 3           # bars that must have moved against the pattern beforehand
    min_range_atr: float = 0.4        # ignore candles smaller than this fraction of ATR
    extra: tuple = ()                 # extended patterns allowed to feed signals (the original 10 always do)


@dataclass(frozen=True)
class SRConfig:
    pivot_window: int = 5             # bars each side; a pivot is only usable `pivot_window` bars later
    cluster_tol_pct: float = 0.0015   # pivots within 0.15% are merged into one level
    min_touches: int = 2
    lookback_bars: int = 300
    breakout_buffer_atr: float = 0.15 # close must clear the level by this many ATR
    breakout_hold_bars: int = 3       # breakout stays valid this many bars while price holds beyond it
    use_prev_day_levels: bool = True


def _default_weights() -> dict:
    # Spec: candle 25, trend/EMA 20, volume 15, S/R 15, RSI+MACD 10 together. Option chain stays options_weight.
    return {"vwap": 0, "ema": 20, "rsi": 5, "macd": 5, "pattern": 25, "breakout": 15, "volume": 15}


@dataclass(frozen=True)
class SignalConfig:
    weights: dict = field(default_factory=_default_weights)
    strong_threshold: float = 80.0    # setup-strength bands, NOT win probabilities
    moderate_threshold: float = 60.0
    options_weight: float = 15.0      # option-chain factor (OI, change in OI, PCR); counts only on bars where live chain data was recorded, 0 = off
    min_confirmations: int = 4        # independent factors that must agree
    require_trigger: bool = True      # need a pattern or a breakout, not just trend alignment
    score_margin: float = 15.0        # winning side must beat the other side by this much
    cooldown_bars: int = 5            # suppress same-direction repeats
    signal_valid_bars: int = 2        # a signal is "live" for this many completed bars
    rsi_bull: float = 50.0
    rsi_bear: float = 50.0
    rsi_overbought: float = 75.0
    rsi_oversold: float = 25.0
    volume_mult: float = 1.2
    pattern_lookback: int = 3
    avoid_open_minutes: int = 15      # no signals in the opening noise
    avoid_close_minutes: int = 20     # nor into the close
    reversal_enabled: bool = False    # opt-in: a year of NIFTY backtests lost more with it on (strict or loose)
    reversal_score: float = 66.0      # score given to a reversal setup (just above the moderate threshold)
    reversal_drop_atr: float = 3.0    # washout size, in ATR, before a bounce counts
    reversal_bounce_atr: float = 1.0  # how far price must recover from the extreme, in ATR
    reversal_strict: bool = True      # washout only, plus a hammer/engulfing candle and (if volume exists) a volume spike
    reversal_volume_mult: float = 1.5 # volume spike (x average) needed within the last 3 bars in strict mode
    chase_penalty: float = 0.85       # score multiplier when buying above upper BB / selling below lower BB
    block_opposite_pattern: bool = True   # no CE with a recent bearish pattern, no PE with a recent bullish one (e.g. hammer at the low)
    opposite_pattern_bars: int = 2        # how many bars back (incl. the signal bar) an opposing pattern vetoes the signal
    chop_filter: bool = True              # skip tangled / flat EMAs where trend votes whipsaw
    chop_ema_atr: float = 0.35            # EMA spread (highest - lowest EMA) below this many ATR = chop
    # Candle-only session-context vetoes (see context_filters.py). They only block signals.
    or_filter: bool = True                # no PE above / CE below the opening range after it has formed
    or_minutes: int = 15
    prev_day_filter: bool = False         # off: cost P&L in a 3-month NIFTY 5m backtest
    gap_filter: bool = True               # no trade against an unfilled opening gap in the first gap_minutes
    gap_pct: float = 0.3
    gap_minutes: int = 60
    structure_filter: bool = True         # no CE in lower-highs/lower-lows, no PE in higher-highs/higher-lows (intraday pivots)
    structure_pivot: int = 3
    lull_filter: bool = False             # off: cost P&L in the same backtest. India only: in the mid-day lull take breakout signals only
    lull_start: tuple = (11, 30)
    lull_end: tuple = (13, 30)
    strategy_weight: float = 10.0         # weight of the 18-strategy consensus factor (strategies/ package); 0 = off
    confirm_candle: bool = True           # signal candle must close in the trade's direction (no PE on a green bounce candle, no CE on a red dip candle)
    strategy_veto_score: float = 0.0      # block a signal when the 18-strategy consensus leans the other way by this much (0 = off; it lowered backtest profit)


@dataclass(frozen=True)
class RiskConfig:
    capital: float = 200_000.0
    max_risk_pct: float = 1.0         # max loss per trade, % of capital
    daily_loss_limit_pct: float = 3.0
    max_trades_per_day: int = 1       # fewer trades lost less in both halves of a year of backtests (each trade pays costs and decay)
    sl_atr_mult: float = 1.2
    sl_min_atr: float = 0.7
    sl_max_atr: float = 2.0
    t1_r: float = 1.5
    t2_r: float = 2.5
    min_rr: float = 1.5
    min_room_r: float = 1.0           # nearest opposing S/R must be at least this many R away
    lot_size: int = 65                # NIFTY lot size changes by exchange circular - verify and edit
    delta_assumption: float = 0.5     # option delta used to translate index points into premium
    atm_premium_pct: float = 0.5      # backtest only: ATM premium as % of spot
    theta_decay_pct_per_hour: float = 2.0  # backtest only: rough decay of entry premium per hour held
    square_off: tuple = (15, 15)      # intraday positions are closed at this time


@dataclass(frozen=True)
class CostConfig:
    """Indicative Indian options charges. Rates change - verify against your broker/exchange."""
    brokerage_per_order: float = 20.0
    stt_sell_pct: float = 0.1         # on sell-side premium
    exchange_txn_pct: float = 0.03503
    sebi_pct: float = 0.0001
    stamp_buy_pct: float = 0.003
    gst_pct: float = 18.0             # on brokerage + exchange + SEBI
    slippage_points: float = 1.0      # adverse premium points per fill
    per_unit_fee: float = 0.0         # flat fee per unit of quantity (US options: ~$0.65 per contract / 100)


@dataclass(frozen=True)
class OptionsConfig:
    strikes_each_side: int = 6        # strikes around ATM enriched with per-contract quotes
    target_delta: float = 0.50       # at-the-money buy; a strong setup buys in-the-money instead (0.60 to 1.00)
    min_oi: int = 10_000
    min_volume: int = 1_000
    min_premium: float = 20.0
    max_spread_pct: float = 3.0
    max_chain_age_s: int = 120
    max_spot_diff_pct: float = 0.3    # chain underlying must agree with the candle price


@dataclass(frozen=True)
class DatabaseConfig:
    mongo_uri: str = field(default_factory=lambda: os.environ.get("MONGODB_URI", ""))
    mongo_db: str = "nifty_signals"
    local_dir: str = "data"           # JSON-lines fallback when MongoDB is not configured


@dataclass(frozen=True)
class AppConfig:
    data: DataConfig = field(default_factory=DataConfig)
    indicators: IndicatorConfig = field(default_factory=IndicatorConfig)
    patterns: PatternConfig = field(default_factory=PatternConfig)
    sr: SRConfig = field(default_factory=SRConfig)
    signal: SignalConfig = field(default_factory=SignalConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    costs: CostConfig = field(default_factory=CostConfig)
    options: OptionsConfig = field(default_factory=OptionsConfig)
    db: DatabaseConfig = field(default_factory=DatabaseConfig)
