"""The buy uses the delta table: at the money near 0.50, in the money 0.60–1.00 when the setup is strong."""
import unittest
from datetime import date

import pandas as pd

from config import AppConfig
from data_provider import now_local
from options_chain import ChainSnapshot, recommend_strike
from risk_management import TradePlan


def _chain(deltas: dict[float, float]) -> ChainSnapshot:
    rows = {}
    for strike, delta in deltas.items():
        rows[strike] = {"ce_ltp": 100.0, "ce_oi": 20_000, "ce_vol": 5_000, "ce_bid": 99.0, "ce_ask": 101.0,
                        "ce_delta": delta, "ce_iv": 12.0,
                        "pe_ltp": 100.0, "pe_oi": 20_000, "pe_vol": 5_000, "pe_bid": 99.0, "pe_ask": 101.0,
                        "pe_delta": -delta, "pe_iv": 12.0}
    cfg = AppConfig()
    return ChainSnapshot(pd.DataFrame.from_dict(rows, orient="index"), 24000.0, date(2026, 12, 24), now_local(cfg.data),
                         24000.0, 50.0, None, None, None, None, None)


class StrikeBuyTests(unittest.TestCase):
    def setUp(self):
        self.cfg = AppConfig()
        self.snap = _chain({23850: 0.80, 23900: 0.70, 23950: 0.62, 24000: 0.50, 24050: 0.40, 24100: 0.30, 24150: 0.20})
        self.plan = TradePlan("CE", 24000, 23900, 24200, 24400, 40)

    def test_normal_buy_is_at_the_money(self):
        rec, why = recommend_strike(self.snap, "CE", self.plan, 24000, self.cfg, score=65)
        self.assertEqual(why, "")
        self.assertEqual(rec.strike, 24000)
        self.assertEqual(rec.delta, 0.50)
        self.assertTrue(rec.reasons[0].startswith("At the money"))

    def test_strong_buy_is_in_the_money_near_070(self):
        rec, _ = recommend_strike(self.snap, "CE", self.plan, 24000, self.cfg, score=85)
        self.assertEqual(rec.strike, 23900)
        self.assertEqual(rec.delta, 0.70)
        self.assertTrue(rec.reasons[0].startswith("In the money"))

    def test_put_uses_the_same_size_of_delta(self):
        plan = TradePlan("PE", 24000, 24100, 23800, 23600, 40)
        rec, _ = recommend_strike(self.snap, "PE", plan, 24000, self.cfg, score=65)
        self.assertEqual(rec.strike, 24000)
        self.assertEqual(rec.delta, 0.50)


if __name__ == "__main__":
    unittest.main()
