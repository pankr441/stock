"""StrategyEngine: runs every enabled strategy on an OHLCV frame and aggregates a consensus."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .base import BUY, SELL, BaseStrategy, SignalOutput, StrategyConfig
from .breakout_momentum import BBKCSqueeze, GapAndGo, InsideBarNR7, OpeningRangeBreakout, PDHPDLBreakout
from .indicators import add_indicators
from .reversal_mean_reversion import BBMeanReversion, Divergence, GapFill, LiquiditySweep, PivotCPRRejection
from .trend_pullback import EMACrossRibbon, FibonacciPullback, StructureContinuation, SupertrendADX, VWAPPullback
from .volume_orderflow import AnchoredVWAP, RVOLSpikeBreakout, VolumeProfileBounce

log = logging.getLogger(__name__)

ALL_STRATEGIES: tuple[type[BaseStrategy], ...] = (
    FibonacciPullback, VWAPPullback, EMACrossRibbon, SupertrendADX, StructureContinuation,
    OpeningRangeBreakout, PDHPDLBreakout, BBKCSqueeze, InsideBarNR7, GapAndGo,
    LiquiditySweep, Divergence, BBMeanReversion, GapFill, PivotCPRRejection,
    RVOLSpikeBreakout, AnchoredVWAP, VolumeProfileBounce,
)


class StrategyEngine:
    def __init__(self, config: StrategyConfig | None = None, enabled: list[str] | None = None):
        """`enabled` is a list of strategy names (or class names); default is all 18."""
        self.config = config or StrategyConfig()
        wanted = {e.lower() for e in enabled} if enabled else None
        self.strategies = [cls(self.config) for cls in ALL_STRATEGIES
                           if wanted is None or cls.name.lower() in wanted or cls.__name__.lower() in wanted]
        self.errors: dict[str, str] = {}

    def prepare(self, ohlcv: pd.DataFrame) -> pd.DataFrame:
        """OHLCV (timestamp, open, high, low, close, volume) -> frame with every shared indicator."""
        return add_indicators(ohlcv, self.config)

    def evaluate(self, ohlcv: pd.DataFrame, prepared: bool = False) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
        """Per-strategy result frames (side/entry/stop/target/risk/conf per bar). A failing strategy is logged and skipped, never fatal."""
        df = ohlcv if prepared else self.prepare(ohlcv)
        self.errors = {}
        out: dict[str, pd.DataFrame] = {}
        for s in self.strategies:
            try:
                out[s.name] = s.evaluate(df)
            except Exception as exc:                          # one bad strategy must not take the engine down
                self.errors[s.name] = f"{type(exc).__name__}: {exc}"
                log.exception("strategy %s failed", s.name)
        return df, out

    def consensus_frame(self, ohlcv: pd.DataFrame, prepared: bool = False) -> pd.DataFrame:
        """Per-bar consensus: strategy counts, summed confidence and a -100..+100 score.

        A strategy signal stays active for `hold_bars` bars. score = 100 * clip((sum BUY conf - sum SELL conf) / agree_n, -1, 1),
        so `agree_n` strategies agreeing at full confidence give +/-100.
        """
        df, res = self.evaluate(ohlcv, prepared)
        return self._consensus(df, res)

    def _consensus(self, df: pd.DataFrame, res: dict[str, pd.DataFrame]) -> pd.DataFrame:
        hold = max(1, self.config.hold_bars)
        z = pd.Series(0.0, index=df.index)
        buy_n, sell_n, buy_c, sell_c = z.copy(), z.copy(), z.copy(), z.copy()
        for r in res.values():
            b = r["conf"].where(r["side"] == 1, 0.0).rolling(hold, min_periods=1).max()
            s = r["conf"].where(r["side"] == -1, 0.0).rolling(hold, min_periods=1).max()
            buy_n, sell_n, buy_c, sell_c = buy_n + (b > 0), sell_n + (s > 0), buy_c + b, sell_c + s
        score = 100 * ((buy_c - sell_c) / self.config.agree_n).clip(-1, 1)
        out = pd.DataFrame({"buy_count": buy_n.astype(int), "sell_count": sell_n.astype(int), "buy_conf": buy_c, "sell_conf": sell_c,
                            "consensus_score": score}, index=df.index)
        out.attrs["n_strategies"] = len(res)
        return out

    def run_signals(self, ohlcv: pd.DataFrame, symbol: str = "SYMBOL", active_bars: int = 1) -> list[SignalOutput]:
        """Signals fired on the last `active_bars` completed bars, newest first within each strategy."""
        df, res = self.evaluate(ohlcv, prepared=False)
        cons = self._consensus(df, res)
        tail = df.index[-max(1, active_bars):]
        signals: list[SignalOutput] = []
        for s in self.strategies:
            r = res.get(s.name)
            if r is None:
                continue
            for ts in tail:
                row = r.loc[ts]
                if row["side"] == 0:
                    continue
                meta = {k[2:]: row[k] for k in r.columns if k.startswith("m_") and row[k] is not None and not (isinstance(row[k], float) and np.isnan(row[k]))}
                meta.update(risk=float(row["risk"]), rr=float((abs(row["target"] - row["entry"])) / row["risk"]) if row["risk"] else None,
                            consensus_score=float(cons.loc[ts, "consensus_score"]), buy_count=int(cons.loc[ts, "buy_count"]), sell_count=int(cons.loc[ts, "sell_count"]))
                signals.append(SignalOutput(ts, symbol, s.name, s.category, BUY if row["side"] == 1 else SELL, float(row["entry"]), float(row["stop"]),
                                            float(row["target"]), float(row["conf"]), meta))
        return signals

    def run(self, ohlcv: pd.DataFrame, symbol: str = "SYMBOL", active_bars: int = 1) -> pd.DataFrame:
        """Signals as a DataFrame (empty frame with the schema columns if nothing is active). Consensus is in `.attrs`."""
        sigs = self.run_signals(ohlcv, symbol, active_bars)
        cols = ["timestamp", "symbol", "strategy_name", "category", "signal", "entry_price", "stop_loss", "take_profit", "confidence", "metadata"]
        out = pd.DataFrame([s.as_dict() for s in sigs], columns=cols)
        buys, sells = sum(s.signal == BUY for s in sigs), sum(s.signal == SELL for s in sigs)
        net = sum(s.confidence if s.signal == BUY else -s.confidence for s in sigs)
        out.attrs["consensus"] = {"buy": buys, "sell": sells, "score": float(100 * np.clip(net / self.config.agree_n, -1, 1)),
                                  "bias": BUY if net > 0 else SELL if net < 0 else "NONE"}
        return out
