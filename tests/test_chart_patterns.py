"""Swing patterns flag on the breakout bar, candle patterns wait for a confirming close, and the backtest splits."""
import unittest

import pandas as pd

from backtesting import split_report
from candlestick_patterns import ALREADY_CONFIRMED, confirmed_flags, pattern_strength
from chart_patterns import CHART_PATTERNS, SHAPES, detect_chart_patterns
from config import _default_weights
from tv_chart import pattern_read, pattern_svg


def _frame(rows):
    ix = pd.date_range("2026-01-05 09:15", periods=len(rows), freq="5min")
    return pd.DataFrame(rows, index=ix, columns=["Open", "High", "Low", "Close"])


def _flat(n=40):
    return [(100, 101, 99, 100.2)] * n


class TestSwingPatterns(unittest.TestCase):
    def test_each_swing_pattern_is_explained_and_drawn(self):
        self.assertGreaterEqual(len(CHART_PATTERNS), 14)
        for name, (direction, _, text) in CHART_PATTERNS.items():
            self.assertIn(direction, ("bull", "bear"), name)
            self.assertIn("What:", text, name)
            self.assertIn("Next:", text, name)
            self.assertIn(name, SHAPES)
            self.assertIn("<svg", pattern_svg(name))
        lean, what, _, net = pattern_read("Double Top")
        self.assertEqual(lean, "Bearish")
        self.assertTrue(what.startswith("price hits the same high twice"))
        self.assertTrue(net.startswith("Buy a put"))
        self.assertIn("breaks down", pattern_svg("Symmetrical Triangle Down"))
        self.assertIn("polyline", pattern_svg("Symmetrical Triangle Up"))

    def test_a_flat_run_flags_nothing(self):
        got = detect_chart_patterns(_frame(_flat()))
        self.assertFalse(bool(got.to_numpy().any()))

    def test_each_shape_flags_on_its_break(self):
        for name, rows, at in _cases():
            with self.subTest(name=name):
                got = detect_chart_patterns(_frame(rows))
                fired = [n for n in got.columns if bool(got[n].iloc[at])]
                self.assertIn(name, fired, f"{name} at {at}, saw {fired}")
                self.assertFalse(bool(got[name].iloc[:at].any()), name)

    def test_a_later_bar_does_not_change_the_break(self):
        rows = _double_top()
        full = detect_chart_patterns(_frame(rows))
        cut = detect_chart_patterns(_frame(rows[:32]))
        self.assertTrue(bool(full["Double Top"].iloc[30]))
        self.assertListEqual(list(cut["Double Top"]), list(full["Double Top"].iloc[:32]))


class TestConfirmationAndWeights(unittest.TestCase):
    def test_a_hammer_counts_only_after_a_close_beyond_its_high(self):
        ix = pd.date_range("2026-01-05 09:15", periods=3, freq="5min")
        df = pd.DataFrame({"Open": [10, 9, 11], "High": [11, 10, 12], "Low": [8, 7, 10.5], "Close": [9, 9.5, 11.5]}, index=ix)
        pats = pd.DataFrame({"Hammer": [False, True, False]}, index=ix)
        got = confirmed_flags(df, pats)
        self.assertFalse(bool(got["Hammer"].iloc[1]))
        self.assertTrue(bool(got["Hammer"].iloc[2]))
        held = df.copy()
        held.loc[ix[2], "Close"] = 9.8
        self.assertFalse(bool(confirmed_flags(held, pats)["Hammer"].iloc[2]))

    def test_a_morning_star_counts_on_its_own_bar(self):
        self.assertIn("Morning Star", ALREADY_CONFIRMED)
        ix = pd.date_range("2026-01-05 09:15", periods=3, freq="5min")
        df = pd.DataFrame({"Open": [10, 8, 8], "High": [11, 9, 9], "Low": [7, 7, 7], "Close": [8, 8, 8]}, index=ix)
        pats = pd.DataFrame({"Morning Star": [False, False, True]}, index=ix)
        self.assertTrue(bool(confirmed_flags(df, pats)["Morning Star"].iloc[2]))

    def test_a_confirmed_pattern_is_what_the_score_uses(self):
        ix = pd.date_range("2026-01-05 09:15", periods=3, freq="5min")
        df = pd.DataFrame({"Open": [10, 9, 11], "High": [11, 10, 12], "Low": [8, 7, 10.5], "Close": [9, 9.5, 11.5]}, index=ix)
        pats = pd.DataFrame({"Hammer": [False, True, False]}, index=ix)
        strength = pattern_strength(confirmed_flags(df, pats), ["Hammer"])
        self.assertEqual(strength["pat_bull_name"].iloc[1], "")
        self.assertEqual(strength["pat_bull_name"].iloc[2], "Hammer")

    def test_weights_match_the_spec(self):
        w = _default_weights()
        self.assertEqual(w["pattern"], 25)
        self.assertEqual(w["ema"], 20)
        self.assertEqual(w["volume"], 15)
        self.assertEqual(w["breakout"], 15)
        self.assertEqual(w["rsi"] + w["macd"], 10)
        self.assertEqual(w["vwap"], 0)

    def test_the_backtest_split_groups_pattern_timeframe_and_market(self):
        trades = pd.DataFrame([
            {"pattern": "Hammer", "timeframe": "5m", "market_type": "Trending", "net_pnl": 10.0},
            {"pattern": "Hammer", "timeframe": "5m", "market_type": "Quiet", "net_pnl": -4.0},
            {"pattern": "Double Top", "timeframe": "15m", "market_type": "Trending", "net_pnl": 6.0},
        ])
        got = split_report(trades)
        self.assertEqual(set(got["pattern"]["Pattern"]), {"Hammer", "Double Top"})
        self.assertEqual(set(got["timeframe"]["Timeframe"]), {"5m", "15m"})
        self.assertEqual(set(got["market_type"]["Market type"]), {"Trending", "Quiet"})
        hammer = got["pattern"].set_index("Pattern").loc["Hammer"]
        self.assertEqual(int(hammer["Trades"]), 2)
        self.assertEqual(float(hammer["Net P&L"]), 6.0)


def _swing(anchors, n=36):
    """Close follows the anchors. Peaks and troughs get a wick so they are real pivots."""
    anchors = sorted(anchors)
    closes = [None] * n
    for (i0, p0), (i1, p1) in zip(anchors, anchors[1:]):
        for i in range(i0, i1 + 1):
            closes[i] = p0 + (p1 - p0) * (i - i0) / (i1 - i0)
    filled = pd.Series(closes, dtype=float).ffill().bfill()
    kind = {}
    for k, (i, p) in enumerate(anchors):
        prev_p = anchors[k - 1][1] if k else p
        next_p = anchors[k + 1][1] if k + 1 < len(anchors) else p
        if p >= prev_p and p >= next_p and p > min(prev_p, next_p):
            kind[i] = "H"
        elif p <= prev_p and p <= next_p and p < max(prev_p, next_p):
            kind[i] = "L"
    rows, prev = [], float(filled.iloc[0])
    for i, c in enumerate(filled):
        c = float(c)
        h = c + (1.8 if kind.get(i) == "H" else 0.2)
        l = c - (1.8 if kind.get(i) == "L" else 0.2)
        rows.append((round(prev, 2), round(h, 2), round(l, 2), round(c, 2)))
        prev = c
    return rows


def _double_top():
    return _swing([(0, 105), (10, 120), (16, 100), (22, 120), (29, 108), (30, 90)])


def _pole(up, pennant):
    rows = _swing([(0, 100), (6, 94), (12, 132)] if up else [(0, 140), (6, 146), (12, 100)], n=24)
    if up:
        bars = [(128, 118), (125, 121), (123, 122), (122, 123)] if pennant else [(128, 122), (125, 119), (122, 117), (120, 116)]
        last = 140
    else:
        bars = [(116, 104), (113, 107), (111, 109), (109, 110)] if pennant else [(106, 102), (110, 105), (113, 108), (116, 111)]
        last = 90
    for i, (hh, ll) in enumerate(bars):
        mid = (hh + ll) / 2
        rows[13 + i] = (mid, hh, ll, mid)
    rows[17] = (rows[16][3], last + 1, last - 1, last)
    return rows


def _cases():
    """(name, rows, bar index of the break). The pivot is known before that bar."""
    return [
        ("Double Top", _double_top(), 30),
        ("Double Bottom", _swing([(0, 105), (10, 90), (16, 110), (22, 90), (29, 102), (30, 120)]), 30),
        ("Head and Shoulders", _swing([(0, 105), (8, 112), (12, 100), (16, 130), (20, 100), (24, 112), (29, 106), (30, 90)], 40), 30),
        ("Inverse Head and Shoulders", _swing([(0, 110), (8, 100), (12, 112), (16, 80), (20, 112), (24, 100), (29, 106), (30, 122)], 40), 30),
        ("Ascending Triangle", _swing([(0, 110), (8, 100), (12, 120), (18, 108), (22, 120), (29, 116), (30, 132)]), 30),
        ("Descending Triangle", _swing([(0, 110), (8, 124), (12, 100), (16, 112), (22, 100), (29, 106), (30, 88)]), 30),
        ("Symmetrical Triangle Up", _swing([(0, 110), (8, 90), (12, 124), (18, 100), (24, 114), (29, 110), (30, 126)]), 30),
        ("Symmetrical Triangle Down", _swing([(0, 110), (8, 124), (12, 90), (18, 116), (24, 100), (29, 106), (30, 86)]), 30),
        ("Rising Wedge", _swing([(0, 100), (8, 110), (12, 98), (18, 120), (24, 112), (29, 116), (30, 100)]), 30),
        ("Falling Wedge", _swing([(0, 110), (8, 128), (12, 114), (18, 120), (24, 112), (29, 114), (30, 132)]), 30),
        ("Rectangle Breakout", _swing([(0, 110), (8, 100), (12, 120), (18, 100), (24, 120), (29, 112), (30, 132)]), 30),
        ("Rectangle Breakdown", _swing([(0, 110), (8, 120), (12, 100), (18, 120), (24, 100), (29, 108), (30, 88)]), 30),
        ("Bull Flag", _pole(True, False), 17),
        ("Bullish Pennant", _pole(True, True), 17),
        ("Bear Flag", _pole(False, False), 17),
        ("Bearish Pennant", _pole(False, True), 17),
    ]


if __name__ == "__main__":
    unittest.main()
