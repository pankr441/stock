"""Market Intelligence settings: factor weights, decision thresholds, freshness limits and backtest rules.

Every number that shapes a score or a decision lives here so it can be changed from the page (Settings tab) without
touching code. Scores are a transparent weighted summary of evidence - they are NOT probabilities of profit.
"""
from dataclasses import dataclass, field

# Factor groups. Correlated indicators are folded into ONE group score so the same information is not counted twice
# (e.g. S&P 500, Nasdaq and Dow are one "US" reading; PCR, OI walls and max pain are one "options" group).
GROUPS = ["global", "india", "volatility", "breadth", "institutional", "macro", "options", "technical", "news"]

GROUP_LABEL = {
    "global": "Global cues", "india": "India trend", "volatility": "Volatility (VIX)", "breadth": "Breadth & sectors",
    "institutional": "FII / DII flows", "macro": "Currency, crude & yields", "options": "Options market",
    "technical": "Technical analysis", "news": "News sentiment",
}

DEFAULT_WEIGHTS = {"global": 18.0, "india": 12.0, "volatility": 8.0, "breadth": 10.0, "institutional": 16.0, "macro": 8.0,
                   "options": 14.0, "technical": 12.0, "news": 2.0}

# Weights of the readings inside each group (re-normalised over the readings that have data).
DEFAULT_SUB = {
    "global": {"gift": 0.40, "us": 0.25, "asia": 0.20, "europe": 0.15},
    "india": {"momentum": 0.60, "structure": 0.40},
    "volatility": {"change": 0.60, "level": 0.40},
    "breadth": {"advance_decline": 0.55, "sectors": 0.45},
    "institutional": {"fii_cash": 0.40, "fii_futures": 0.40, "dii_cash": 0.20},
    "macro": {"usdinr": 0.30, "dollar_yields": 0.30, "crude": 0.40},
    "options": {"pcr": 0.30, "oi_change": 0.35, "walls": 0.20, "max_pain": 0.15},
    "technical": {"intraday": 0.50, "daily": 0.50},
    "news": {"sentiment": 1.0},
}

SUB_LABEL = {
    "gift": "GIFT Nifty gap", "us": "US markets", "asia": "Asian markets", "europe": "European markets",
    "momentum": "Nifty + Bank Nifty move", "structure": "Position vs previous day range",
    "change": "India VIX change", "level": "India VIX level",
    "advance_decline": "Nifty 50 advances vs declines", "sectors": "Sectors up vs down",
    "fii_cash": "FII cash flow", "fii_futures": "FII index-futures positioning", "dii_cash": "DII cash flow",
    "usdinr": "USD/INR", "dollar_yields": "Dollar index & US 10Y yield", "crude": "Crude oil",
    "pcr": "Put-call ratio", "oi_change": "OI change near the money", "walls": "Position between OI walls", "max_pain": "Max pain pull",
    "intraday": "Intraday signal engine", "daily": "Daily trend (SMA, MACD, RSI)", "sentiment": "Headline sentiment",
}


@dataclass(frozen=True)
class MIConfig:
    weights: dict = field(default_factory=lambda: dict(DEFAULT_WEIGHTS))
    sub: dict = field(default_factory=lambda: {g: dict(v) for g, v in DEFAULT_SUB.items()})
    # ---- decision rules (a candidate needs ALL of these)
    min_bull_score: float = 35.0          # the winning side's score (0-100)
    min_net_score: float = 25.0           # winning side minus the other side
    # (set from the distribution of historical scores, ~the upper-middle of days - never tuned on returns)
    min_confidence: float = 40.0          # data coverage x agreement x strength (NOT a win probability)
    min_groups_agree: int = 4             # factor groups leaning the same way
    group_lean: float = 0.12              # a group "leans" when |score| exceeds this
    event_confidence_penalty: float = 0.80   # multiply confidence when a high-impact event is due within 24h
    # ---- trend / volatility labels
    strong_net: float = 35.0
    mild_net: float = 12.0
    # ---- freshness: data older than this (hours) is treated as stale -> neutral score
    max_age_hours: dict = field(default_factory=lambda: {
        "quotes": 96.0, "gift": 48.0, "institutional": 100.0, "options": 96.0, "macro": 24 * 60.0, "news": 48.0})
    # ---- backtest (daily, next-day open to close; costs come from the app's cost settings)
    bt_years: int = 5
    bt_stop_atr: float = 1.0              # stop distance in daily ATRs
    bt_t1_r: float = 1.0
    bt_t2_r: float = 2.0
    bt_normalize: bool = True             # rescale over the groups that have history (otherwise missing = neutral)


DEFAULT_MI = MIConfig()
