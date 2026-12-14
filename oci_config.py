"""Configuration of Option Chain Intelligence. Everything tunable lives here; the Streamlit page builds an `OciConfig`
from widgets with `dataclasses.replace`, so no module reads global mutable state.

Weights are relative: they are normalised to sum to 1 when used, so any positive numbers work.
"""
from dataclasses import dataclass, field

COMPONENTS = ("oi", "oi_change", "price_action", "pcr", "technical")
COMPONENT_LABEL = {"oi": "Option-chain OI structure", "oi_change": "Change in OI (flow)", "price_action": "Candlestick / price action",
                   "pcr": "PCR", "technical": "VWAP + RSI + EMA"}


def _default_weights() -> dict:
    return {"oi": 30.0, "oi_change": 25.0, "price_action": 20.0, "pcr": 10.0, "technical": 15.0}


@dataclass(frozen=True)
class DataRules:
    refresh_seconds: int = 30             # how often the chain is fetched
    candle_refresh_seconds: int = 60      # how often the NIFTY candles (technicals) are refreshed
    candle_interval: str = "5m"
    max_data_age_s: int = 120             # older chain data is unreliable -> NO TRADE
    max_spot_diff_pct: float = 0.30       # chain underlying vs candle price disagreement allowed
    allow_delayed_data: bool = False      # delayed feeds (NSE public site, Yahoo) can analyse but never trade
    quote_strikes_each_side: int = 8      # strikes around ATM that get per-contract quotes (bid/ask, quantities, day change in OI)
    history_lookback_min: int = 5         # compare with the snapshot this many minutes ago (change in PCR, premium direction)
    history_keep_min: int = 400           # in-memory history window


@dataclass(frozen=True)
class AnalysisRules:
    band_strikes: int = 8                 # strikes each side of ATM that feed the aggregates
    levels_each_side: int = 3             # support / resistance candidates kept on each side of the spot
    level_min_strength: float = 0.35      # a level needs this share of the largest OI on its side
    buildup_pct: float = 5.0              # day change in OI >= this % of a strike's OI = significant build-up / unwinding
    min_flow_ratio_pct: float = 0.5       # total |change in OI| below this % of band OI is treated as no real flow
    price_move_pct: float = 1.0           # premium moves smaller than this % do not count as a direction
    volume_spike_mult: float = 2.0        # strike volume this many times the band average = spike
    iv_skew_pts: float = 1.0              # put IV - call IV at ATM beyond this = skew reading
    iv_high_pct: float = 25.0             # ATM IV above this: options are expensive
    iv_low_pct: float = 11.0              # ATM IV below this: options are cheap
    pcr_bull: float = 1.2
    pcr_bear: float = 0.8
    pcr_extreme_high: float = 1.7         # extreme readings are contrarian: the move may be exhausted
    pcr_extreme_low: float = 0.5
    pcr_change_scale: float = 0.05        # a PCR change of this size counts as a full-strength move
    near_level_pct: float = 0.5           # "near support / resistance" = within this % of the spot


@dataclass(frozen=True)
class SignalRules:
    weights: dict = field(default_factory=_default_weights)
    min_dominant_score: float = 60.0      # winning side must score at least this (0-100)
    min_margin: float = 15.0              # ... and beat the other side by this much
    component_confirm: float = 58.0       # a component "confirms" a side when it scores at least this for it
    min_confirming_components: int = 3    # of the 5 components
    conflict_level: float = 62.0          # a component scoring this much for the OTHER side is a conflict
    max_conflicts: int = 1                # more conflicting components than this = NO TRADE
    min_conditions: int = 4               # of the 6 CALL / PUT conditions below
    require_cross_confirmation: bool = True   # need both an option-chain condition and a price/indicator condition
    min_confidence: float = 55.0
    strong_score: float = 75.0
    moderate_score: float = 65.0
    sentiment_strong_gap: float = 25.0    # |bull - bear| for "Bullish" / "Bearish"
    sentiment_mild_gap: float = 8.0       # ... for "Mildly ..."
    # indicator conditions
    rsi_bull_min: float = 52.0
    rsi_bear_max: float = 48.0
    rsi_overbought: float = 75.0
    rsi_oversold: float = 25.0
    vwap_buffer_atr: float = 0.1          # price must clear VWAP by this many ATR
    momentum_min_pct: float = 0.03        # spot change over the lookback window that counts as momentum
    avoid_open_minutes: int = 10          # no signals in the opening noise
    avoid_close_minutes: int = 25         # nor into the close
    cooldown_minutes: int = 10            # the same direction is not issued again inside this window


@dataclass(frozen=True)
class StrikeRules:
    itm_strikes: int = 1                  # candidates: this many ITM strikes ...
    otm_strikes: int = 2                  # ... the ATM strike, and this many OTM strikes
    min_premium: float = 20.0
    max_premium_pct_capital: float = 10.0  # one lot must not cost more than this % of capital
    min_oi: int = 20_000
    min_volume: int = 2_000
    max_spread_pct: float = 3.0
    min_quote_lots: float = 1.0           # best bid / ask must show at least this many lots (when quantities are known)
    allow_unknown_spread: bool = False    # a strike without a live bid/ask is rejected
    delta_min: float = 0.30
    delta_max: float = 0.70
    target_delta: float = 0.50
    max_iv_vs_atm: float = 1.35           # reject a strike whose IV is this many times the ATM IV
    w_delta: float = 30.0
    w_liquidity: float = 30.0
    w_spread: float = 25.0
    w_iv: float = 15.0


@dataclass(frozen=True)
class RiskRules:
    capital: float = 200_000.0
    max_daily_loss_pct: float = 3.0
    max_trades_per_day: int = 3
    risk_per_trade_pct: float = 1.0
    max_exposure_pct: float = 30.0        # premium paid for open positions, % of capital
    max_lots: int = 10
    sl_atr_mult: float = 1.0              # index stop distance in ATR, translated to premium by delta
    min_sl_pct: float = 15.0              # premium stop is never tighter than this % ...
    max_sl_pct: float = 35.0              # ... nor wider than this %
    t1_r: float = 1.5
    t2_r: float = 2.5
    min_rr: float = 1.5                   # reward to the nearest opposing level / risk must reach this
    partial_at_t1: bool = True            # book half at target 1 (when 2+ lots) and move the stop to entry
    no_entry_after: tuple = (14, 45)
    square_off: tuple = (15, 15)
    lot_size: int = 65
    funds_buffer_pct: float = 3.0         # keep this much of the order value free for charges


@dataclass(frozen=True)
class MlRules:
    horizons_min: tuple = (5, 15, 30)
    min_snapshots: int = 600              # below this the model is not trained
    min_test_rows: int = 150              # below this no probability is ever shown
    train_frac: float = 0.60
    calib_frac: float = 0.20              # the rest is the untouched test set
    label_tolerance_frac: float = 0.5     # future price must be found within this fraction of the horizon
    min_move_pct: float = 0.0             # moves smaller than this are dropped (noise) when training
    max_ece: float = 0.08                 # probabilities are shown only if calibration error on the test set is below this
    min_auc: float = 0.52
    entry_prob: float = 0.58              # ML strategy enters when calibrated P(up) >= this (CALL) or <= 1 - this (PUT)
    random_state: int = 7


@dataclass(frozen=True)
class ExecutionRules:
    """Execution assumptions used by the paper trader and the backtest."""
    slippage_points: float = 1.0          # adverse premium points per fill, on top of crossing the spread
    entry_delay_snapshots: int = 1        # the order reaches the market one snapshot after the signal
    use_bid_ask: bool = True              # buy at the ask, sell at the bid when quotes exist
    live_enabled: bool = False            # real orders are OFF by default and have no switch in the UI


@dataclass(frozen=True)
class OciConfig:
    data: DataRules = field(default_factory=DataRules)
    analysis: AnalysisRules = field(default_factory=AnalysisRules)
    signal: SignalRules = field(default_factory=SignalRules)
    strike: StrikeRules = field(default_factory=StrikeRules)
    risk: RiskRules = field(default_factory=RiskRules)
    ml: MlRules = field(default_factory=MlRules)
    execution: ExecutionRules = field(default_factory=ExecutionRules)
    expiry_index: int = 0                 # 0 = nearest expiry
    auto_paper: bool = False              # open paper positions on fresh signals automatically


def normalised_weights(weights: dict) -> dict:
    """Weights scaled to sum to 1. Missing / negative entries count as 0; all-zero falls back to equal weights."""
    w = {k: max(float(weights.get(k, 0.0) or 0.0), 0.0) for k in COMPONENTS}
    total = sum(w.values())
    return {k: v / total for k, v in w.items()} if total > 0 else {k: 1 / len(COMPONENTS) for k in COMPONENTS}
