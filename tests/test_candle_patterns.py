"""Patterns from the NIFTY candlestick spec: each new shape fires once, and a flat run fires none."""
import unittest

import pandas as pd

from candlestick_patterns import PATTERNS, detect_patterns
from tv_chart import _SHAPES, apply_chart_show, pattern_read, pattern_svg
from config import PatternConfig

NEW = ["Standard Doji", "Long-Legged Doji", "Gravestone Doji", "Spinning Top",
       "Bullish Marubozu", "Bearish Marubozu", "Falling Three Methods"]


def _run(rows):
    ix = pd.date_range("2026-01-05 09:15", periods=len(rows), freq="5min")
    df = pd.DataFrame(rows, index=ix, columns=["Open", "High", "Low", "Close"])
    return detect_patterns(df, pd.Series(10.0, index=ix), PatternConfig())


def _bar(o, h, l, c):
    return {"Open": o, "High": h, "Low": l, "Close": c}


def _flat(n=16):
    return [_bar(100, 101, 99.5, 100.4) for _ in range(n)]


class TestSpecPatterns(unittest.TestCase):
    def test_every_pattern_says_what_happens_next(self):
        self.assertEqual(len(PATTERNS), 45)
        for name, (direction, _, text) in PATTERNS.items():
            self.assertIn(direction, ("bull", "bear", "flat"), name)
            self.assertIn("What:", text, name)
            self.assertIn("Next:", text, name)

    def test_a_flat_market_matches_none_of_the_new_patterns(self):
        got = _run(_flat())
        for name in NEW:
            self.assertFalse(bool(got[name].any()), name)

    def test_each_new_pattern_fires_on_its_own_candles(self):
        cases = {
            "Standard Doji": _flat()[:-1] + [_bar(100, 106, 98, 100)],
            "Long-Legged Doji": _flat()[:-1] + [_bar(100, 104, 96, 100)],
            "Spinning Top": _flat()[:-1] + [_bar(100, 104, 97, 101.5)],
            "Bullish Marubozu": _flat()[:-1] + [_bar(100, 110.2, 100, 110)],
            "Bearish Marubozu": _flat()[:-1] + [_bar(110, 110, 99.8, 100)],
        }
        grave = _flat()
        for i, close in enumerate(range(80, 96)):
            grave[i] = _bar(close - 1, close + 0.4, close - 1.2, close)
        grave[-1] = _bar(100, 110, 99.5, 100)
        cases["Gravestone Doji"] = grave

        fall = _flat()
        for i, close in enumerate((140, 138, 136, 134, 132, 130, 128, 126, 124, 122, 118)):
            fall[i] = _bar(close + 1, close + 1.4, close - 0.4, close)
        fall[11] = _bar(120, 121, 99, 100)          # long red candle
        fall[12] = _bar(110, 111, 107, 108)
        fall[13] = _bar(109, 110, 106, 107)
        fall[14] = _bar(108, 109, 105, 106)
        fall[15] = _bar(104, 105, 89, 90)           # closes under the long red candle's low
        cases["Falling Three Methods"] = fall

        for name, rows in cases.items():
            got = _run(rows)
            self.assertTrue(bool(got[name].iloc[-1]), name)

    def test_unticked_items_leave_the_chart(self):
        payload = {
            "lines": [{"name": "EMA 9"}, {"name": "VWAP"}],
            "has_volume": True, "volume": [[1, 2, True]], "has_rsi": True, "rsi": [[1, 50]],
            "markers": [{"text": "BUY CE"}], "last_price": 100,
            "labels": [{"kind": "pat", "text": "Hammer"}, {"kind": "strat", "text": "BUY 2"}],
            "info": {1: {"pat": [["Hammer", "bull", "x"]], "strat": [1, 0, 10], "sig": ["CE"]}},
            "levels": [{"title": "R"}, {"title": "Entry"}],
        }
        show = {"EMA 9": False, "VWAP": True, "Volume": False, "RSI": True, "Buy arrows": False,
                "BUY / SELL": False, "Last price": False, "Support / resistance": False, "Trade plan": True,
                "Candle patterns": False}
        apply_chart_show(payload, show)
        self.assertEqual([ln["name"] for ln in payload["lines"]], ["VWAP"])
        self.assertFalse(payload["has_volume"])
        self.assertEqual(payload["labels"], [])
        self.assertEqual(payload["markers"], [])
        self.assertIsNone(payload["last_price"])
        self.assertEqual(payload["levels"], [{"title": "Entry"}])
        self.assertEqual(payload["info"][1], {})

    def test_pattern_read_splits_the_next_step_and_the_net_call(self):
        lean, what, nxt, net = pattern_read("Hammer")
        self.assertEqual(lean, "Bullish")
        self.assertTrue(what.startswith("after a fall"))
        self.assertIn("close above this high", nxt)
        self.assertTrue(net.startswith("Buy a call"))
        lean, _, _, net = pattern_read("Standard Doji")
        self.assertEqual(lean, "Indecision")
        self.assertTrue(net.startswith("Do not trade"))
        self.assertEqual(pattern_read("not a pattern"), ("", "", "", ""))

    def test_every_pattern_has_a_picture(self):
        missing = [name for name in PATTERNS if name not in _SHAPES]
        self.assertEqual(missing, [])
        picture = pattern_svg("Hammer")
        self.assertIn("<svg", picture)
        self.assertIn("#22c55e", picture)


if __name__ == "__main__":
    unittest.main()
