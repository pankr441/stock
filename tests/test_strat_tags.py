"""STRAT BUY / STRAT SELL tags stay on the candle they were first drawn on."""
import unittest

from tv_chart import keep_strat_labels


class KeepStratTests(unittest.TestCase):
    def test_a_tag_stays_when_a_later_pass_does_not_find_it(self):
        saved = {100: {"t": 100, "text": "STRAT BUY 3", "kind": "strat"}}
        self.assertEqual(keep_strat_labels(saved, [])[100]["text"], "STRAT BUY 3")

    def test_one_chip_per_call_and_the_next_flip_is_shown(self):
        from tv_chart import CALL, PUT, chart_calls
        labels = [
            {"t": 0, "text": "STRAT BUY 1", "kind": "strat"},
            {"t": 300, "text": "STRAT BUY 2", "kind": "strat"},
            {"t": 600, "text": "STRAT SELL 1", "kind": "strat"},
            {"t": 900, "text": "STRAT BUY 1", "kind": "strat"},
        ]
        shown = chart_calls(labels, 5)
        self.assertEqual([lb["text"] for lb in shown], ["BUY 2", "SELL 1", "BUY 1"])
        self.assertEqual([lb["color"] for lb in shown], [CALL, PUT, CALL])

    def test_a_new_tag_is_added_beside_the_ones_already_kept(self):
        saved = {100: {"t": 100, "text": "STRAT BUY 3", "kind": "strat"}}
        fresh = [{"t": 200, "text": "STRAT SELL 2", "kind": "strat"}]
        kept = keep_strat_labels(saved, fresh)
        self.assertEqual(set(kept), {100, 200})
        self.assertEqual(kept[200]["text"], "STRAT SELL 2")


if __name__ == "__main__":
    unittest.main()
