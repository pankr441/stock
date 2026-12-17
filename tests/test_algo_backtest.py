"""The backtest follows the algo: BUY/SELL tags, a flip, and another buy on the same side."""
import unittest
from datetime import date

import pandas as pd

from backtesting import run_backtest
from config import AppConfig
from fo_algo import AlgoConfig

DAY = date(2026, 1, 5)


def _frame(scores, signals=None):
    n = len(scores)
    ix = pd.date_range("2026-01-05 09:15", periods=n, freq="5min")
    close = [100.0] * n
    df = pd.DataFrame({
        "Open": close, "High": [101.0] * n, "Low": [99.0] * n, "Close": close,
        "atr": [10.0] * n, "res_level": [float("nan")] * n, "sup_level": [float("nan")] * n,
        "strat_score": scores, "signal": signals or [""] * n, "sig_score": [70.0] * n,
    }, index=ix)
    return df


class TestAlgoBacktest(unittest.TestCase):
    def _run(self, scores, signals=None, max_open_positions=10):
        cfg = AlgoConfig(lots=2, max_open_positions=max_open_positions, sl_pct=0, target_pct=0,
                         auto_exit=False, cooldown_min_after_loss=0, max_chase_atr=5)
        return run_backtest(_frame(scores, signals), AppConfig(), 5, DAY, DAY, algo=cfg)

    def test_a_second_buy_keeps_the_first_call(self):
        res = self._run([0, 20, 20, 0, 20, 20, 20])
        held = [t for t in res.trades.to_dict("records") if t["exit_reason"] == "Data end"]
        self.assertEqual([t["direction"] for t in held], ["CE", "CE"])
        self.assertEqual([t["rule"] for t in held], ["BUY", "BUY"])
        self.assertTrue(all("flipped" not in t["exit_reason"] for t in held))

    def test_a_sell_closes_the_call_and_buys_a_put(self):
        res = self._run([0, 20, 20, -20, -20, -20])
        rows = res.trades.to_dict("records")
        closed = [t for t in rows if "flipped" in t["exit_reason"]]
        self.assertEqual(len(closed), 1)
        self.assertEqual(closed[0]["direction"], "CE")
        self.assertIn("sold the call to buy the put", closed[0]["exit_reason"])
        puts = [t for t in rows if t["direction"] == "PE"]
        self.assertEqual(len(puts), 1)
        self.assertEqual(puts[0]["rule"], "SELL")

    def test_the_open_trade_cap_blocks_another_buy(self):
        res = self._run([0, 20, 0, 20, 0, 20, 20], max_open_positions=2)
        self.assertEqual(len(res.trades), 2)
        self.assertIn("maximum", " ".join(res.skipped))

    def test_buy_ce_still_opens_a_call(self):
        res = self._run([0, 0, 0, 0, 0], ["", "CE", "", "", ""])
        self.assertEqual(res.trades["rule"].tolist(), ["BUY CE"])
        self.assertEqual(res.trades["direction"].tolist(), ["CE"])
        self.assertEqual(int(res.trades["lots"].iloc[0]), 2)


if __name__ == "__main__":
    unittest.main()
