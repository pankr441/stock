"""Strategy engine: schema, risk levels and - above all - no look-ahead.

Run from the app folder:  python -m unittest tests.test_strategies -v
"""
import unittest

import numpy as np

from run_demo import synthetic_ohlcv
from strategies import ALL_STRATEGIES, BUY, SELL, StrategyConfig, StrategyEngine

DATA = synthetic_ohlcv(days=25, seed=11)
ENGINE = StrategyEngine(StrategyConfig())
DF, RESULTS = ENGINE.evaluate(DATA)


class StrategyEngineTests(unittest.TestCase):
    def test_all_eighteen_strategies_run_without_errors(self):
        self.assertEqual(len(ALL_STRATEGIES), 18)
        self.assertEqual(len(RESULTS), 18)
        self.assertEqual(ENGINE.errors, {})

    def test_every_signal_has_correct_side_stop_and_minimum_two_r(self):
        for name, r in RESULTS.items():
            fired = r[r["side"] != 0]
            for side, sign in ((1, 1), (-1, -1)):
                f = fired[fired["side"] == side]
                self.assertTrue((sign * (f["entry"] - f["stop"]) > 0).all(), f"{name}: stop on the wrong side")
                self.assertTrue((sign * (f["target"] - f["entry"]) > 0).all(), f"{name}: target on the wrong side")
                self.assertTrue(((f["target"] - f["entry"]).abs() / f["risk"] >= 2 - 1e-9).all(), f"{name}: reward/risk below 1:2")

    def test_no_lookahead_signals_do_not_change_when_future_bars_are_added(self):
        cut = 1500
        short_df, short_res = ENGINE.evaluate(DATA.iloc[:cut])
        for name, r in short_res.items():
            full = RESULTS[name].iloc[:cut]
            np.testing.assert_array_equal(r["side"].to_numpy(), full["side"].to_numpy(), err_msg=f"{name}: signals changed with future data")
            same = r["side"] != 0
            np.testing.assert_allclose(r.loc[same, "stop"], full.loc[same, "stop"], err_msg=f"{name}: stop changed with future data")

    def test_daily_levels_reset_at_session_open(self):
        first = DF[DF["sess_bar"] == 0]
        self.assertTrue((first["since_open"] == 0).all())
        self.assertTrue(np.allclose(first["vwap"], (first["high"] + first["low"] + first["close"]) / 3))
        day2 = DF[DF["session"] == DF["session"].unique()[1]]
        self.assertAlmostEqual(day2["pdh"].iloc[0], DF[DF["session"] == DF["session"].unique()[0]]["high"].max())

    def test_run_returns_schema_and_consensus(self):
        out = ENGINE.run(DATA, symbol="TEST", active_bars=200)
        self.assertEqual(list(out.columns), ["timestamp", "symbol", "strategy_name", "category", "signal", "entry_price", "stop_loss",
                                             "take_profit", "confidence", "metadata"])
        self.assertTrue(set(out["signal"]) <= {BUY, SELL})
        self.assertIn("score", out.attrs["consensus"])

    def test_no_volume_data_still_runs_and_volume_only_strategy_stays_quiet(self):
        res = StrategyEngine().evaluate(DATA.assign(volume=0.0))[1]
        self.assertEqual(int((res["RVOL Spike Breakout"]["side"] != 0).sum()), 0)


if __name__ == "__main__":
    unittest.main()
