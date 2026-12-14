"""Shared, cached analysis pipeline: data -> completed candles -> indicators -> signals -> decision."""
from dataclasses import dataclass

import pandas as pd
import streamlit as st

from config import INTERVAL_MINUTES, AppConfig
from data_provider import DataUnavailable, MarketData, completed_only, fetch_recent, now_local
from signal_engine import Decision, evaluate_latest, generate_signals, market_state, prepare
from support_resistance import Level, current_levels

MIN_COMPLETED_BARS = 120
BARS_FETCHED = 450


@dataclass
class Analysis:
    md: MarketData
    d: pd.DataFrame                  # completed candles with indicators, scores and signals
    forming: pd.DataFrame            # the candle still in progress (never used for signals)
    decision: Decision
    state: dict
    levels: list[Level]
    interval: str
    interval_min: int
    price: float
    day_change_pct: float
    computed_at: pd.Timestamp
    prev_close: float                # official previous close when the source gives one, else from candles

    @property
    def change_pts(self) -> float:
        return self.price - self.prev_close


def _with_option_bias(d: pd.DataFrame, bias: dict) -> pd.DataFrame:
    """Attach the recorded option-chain bias ({'YYYY-MM-DD HH:MM': (bull, bear)}, each 0-1) to the matching candles."""
    keys = d.index.strftime("%Y-%m-%d %H:%M")
    nan = (float("nan"), float("nan"))
    d = d.copy()
    d["opt_bull"] = [bias.get(k, nan)[0] for k in keys]
    d["opt_bear"] = [bias.get(k, nan)[1] for k in keys]
    return d


def build_analysis(md: MarketData, cfg: AppConfig, option_bias: dict | None = None) -> Analysis:
    m = INTERVAL_MINUTES[md.interval]
    done = completed_only(md.df, m, now_local(cfg.data))
    forming = md.df.loc[~md.df.index.isin(done.index)]
    if len(done) < MIN_COMPLETED_BARS:
        raise DataUnavailable(f"Only {len(done)} completed candles are available (need {MIN_COMPLETED_BARS}) "
                              "- try a smaller interval or another provider.")
    prepared = prepare(done, cfg)
    if option_bias:
        prepared = _with_option_bias(prepared, option_bias)
    d = generate_signals(prepared, cfg, m)
    state = market_state(d, cfg)
    price = float(md.ltp) if md.ltp else float(md.df["Close"].iloc[-1])
    prev = float(md.prev_close) if md.prev_close else float(state["prev_close"])
    chg = md.day_change_pct if md.day_change_pct is not None else (price / prev - 1) * 100
    return Analysis(md, d, forming, evaluate_latest(d, cfg, m), state, current_levels(d, d["atr"], cfg.sr),
                    md.interval, m, price, float(chg), pd.Timestamp(now_local(cfg.data)), prev)


@st.cache_data(ttl=8, show_spinner=False)
def analyze(pref: str, token: str, interval: str, cfg: AppConfig, _client=None, option_bias: dict | None = None) -> Analysis:
    """Cached for a few seconds so every tab/fragment shares one fetch + computation."""
    md = fetch_recent(pref, _client, interval, BARS_FETCHED, cfg.data)
    return build_analysis(md, cfg, option_bias)
