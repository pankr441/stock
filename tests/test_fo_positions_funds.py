"""Groww-style Positions and Orders card helpers."""
import unittest
from types import SimpleNamespace

from fo_broker import position_book_pnl
from fo_view import _first_buy_sell, _opt_parts, _order_card_html, _order_status_view, _order_title, _pnl_pct, _pos_card_html


class PositionsOrdersTests(unittest.TestCase):
    def test_groww_book_counts_a_closed_trade_and_an_open_one(self):
        closed = {"trading_symbol": "NIFTY26D2225750CE", "credit_quantity": 65, "credit_price": 100,
                  "debit_quantity": 65, "debit_price": 110, "quantity": 0}
        still = {"trading_symbol": "NIFTY26D2225750PE", "credit_quantity": 65, "credit_price": 100,
                 "debit_quantity": 0, "debit_price": 0, "quantity": 65, "net_price": 100}
        self.assertEqual(position_book_pnl([closed], {}), (650, 0))
        self.assertEqual(position_book_pnl([closed, still], {"NIFTY26D2225750PE": 120}), (650, 1300))

    def test_pnl_pct_buy_and_sell(self):
        self.assertAlmostEqual(_pnl_pct(100, 110, "BUY"), 10.0)
        self.assertAlmostEqual(_pnl_pct(100, 90, "SELL"), 10.0)
        self.assertIsNone(_pnl_pct(0, 10, "BUY"))

    def test_pos_card_has_groww_bits(self):
        html = _pos_card_html(dict(symbol="NIFTY25DEC25900CE", side="BUY", qty=75, entry=120.5, ltp=135.0,
                                   pnl=1087.5, sl=108.45, target=144.6, note="algo", why="", kind="CE"))
        self.assertIn("NIFTY25DEC25900CE", html)
        self.assertIn("gp-badge buy", html)
        self.assertIn("Qty 75", html)
        self.assertIn("Avg", html)
        self.assertIn("LTP", html)
        self.assertIn("SL", html)
        self.assertIn("TGT", html)
        self.assertIn("gp-card", html)

    def test_opt_parts_and_title(self):
        self.assertEqual(_opt_parts("NIFTY26DEC26500CE"), ("NIFTY", 26500.0, "CE"))
        self.assertEqual(_opt_parts("NIFTY25N1823400PE"), ("NIFTY", 23400.0, "PE"))
        self.assertEqual(_order_title("NIFTY26DEC26500CE"), "NIFTY 26,500 CE")

    def test_first_buy_sell_strikes(self):
        orders = [
            SimpleNamespace(symbol="NIFTY26DEC26550CE", side="SELL", status="FILLED", created="2026-12-17 11:00:00"),
            SimpleNamespace(symbol="NIFTY26DEC26500CE", side="BUY", status="FILLED", created="2026-12-17 10:00:00"),
            SimpleNamespace(symbol="NIFTY26DEC26600CE", side="BUY", status="OPEN", created="2026-12-17 09:00:00"),
        ]
        self.assertEqual(_first_buy_sell(orders), ("26,500 BUY", "26,550 SELL"))

    def test_order_status_labels(self):
        self.assertEqual(_order_status_view("FILLED"), ("Executed", "ok"))
        self.assertEqual(_order_status_view("OPEN"), ("Open", "open"))
        self.assertEqual(_order_status_view("CANCELLED"), ("Cancelled", "mut"))
        self.assertEqual(_order_status_view("REJECTED"), ("Rejected", "bad"))

    def test_order_card_has_groww_bits(self):
        o = SimpleNamespace(symbol="NIFTY26DEC26500CE", side="BUY", qty=75, filled=75, price=120.0,
                            avg_price=119.5, status="FILLED", order_type="LIMIT",
                            created="2026-12-17 10:15:22", remark="")
        html = _order_card_html(o)
        self.assertIn("NIFTY 26,500 CE", html)
        self.assertIn("gp-badge buy", html)
        self.assertIn("Executed", html)
        self.assertIn("26,500", html)
        self.assertIn("BUY", html)
        self.assertIn("Qty 75", html)
        self.assertIn("Avg", html)
        self.assertIn("10:15:22", html)


if __name__ == "__main__":
    unittest.main()
