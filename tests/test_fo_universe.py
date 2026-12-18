"""F&O dropdown: indices first, then every other stock the instruments list contains."""
import unittest

import pandas as pd

from fo_broker import GrowwBroker
from fo_contracts import equity_from, names_from
from fo_view import _choice_labels, _fo_underlyings, _opt_parts, _order_title


class UniverseTests(unittest.TestCase):
    def test_names_keep_one_exchange_and_prefer_nse(self):
        df = pd.DataFrame({
            "segment": ["FNO", "FNO", "FNO", "CASH"],
            "instrument_type": ["CE", "PE", "CE", "EQ"],
            "underlying_symbol": ["RELIANCE", "RELIANCE", "NIFTY", "WIPRO"],
            "exchange": ["BSE", "NSE", "NSE", "NSE"],
            "lot_size": ["1", "500", "65", "1"],
        })
        rows = dict((s, (e, n)) for s, e, n in names_from(df))
        self.assertEqual(rows["RELIANCE"], ("NSE", 500))
        self.assertEqual(rows["NIFTY"], ("NSE", 65))
        self.assertNotIn("WIPRO", rows)

    def test_choices_put_nifty_first_and_keep_stocks(self):
        names = _fo_underlyings([
            ("TCS", "NSE", 175),
            ("NIFTY", "NSE", 65),
            ("SENSEX", "BSE", 20),
            ("RELIANCE", "NSE", 500),
        ])
        labels = [u.label for u in names]
        self.assertEqual(labels[:2], ["NIFTY 50", "SENSEX"])
        self.assertEqual(labels[2:], ["RELIANCE", "TCS"])
        by = {u.label: u for u in names}
        self.assertEqual(by["NIFTY 50"].groww_trading_symbol, "NIFTY")
        self.assertEqual(by["RELIANCE"].groww_trading_symbol, "RELIANCE")
        self.assertEqual(by["RELIANCE"].lot_size, 500)
        self.assertEqual(by["SENSEX"].groww_exchange, "BSE")

    def test_us_names_and_contract_symbol(self):
        class Ctx:
            market_key = "US"
        self.assertIn("SPY - S&P 500 ETF", _choice_labels(Ctx()))
        self.assertEqual(_opt_parts("SPY|2026-12-19|C|590.0000"), ("SPY", 590.0, "CALL"))
        self.assertEqual(_order_title("SPY|2026-12-19|P|590.0000"), "SPY 590 PUT")

    def test_equity_names_are_nse_shares_only(self):
        df = pd.DataFrame({
            "segment": ["CASH", "CASH", "CASH", "FNO", "CASH"],
            "instrument_type": ["EQ", "EQ", "EQ", "CE", "IDX"],
            "exchange": ["NSE", "BSE", "NSE", "NSE", "NSE"],
            "trading_symbol": ["WIPRO", "RELIANCE", "TCS", "NIFTY26DEC25000CE", "NIFTY"],
            "series": ["EQ", "EQ", "BE", "EQ", "EQ"],
        })
        self.assertEqual(equity_from(df), ["TCS", "WIPRO"])


class CashOrderTests(unittest.TestCase):
    def test_delivery_order_uses_the_cash_segment(self):
        class Client:
            SEGMENT_CASH, SEGMENT_FNO = "CASH", "FNO"
            EXCHANGE_NSE, VALIDITY_DAY = "NSE", "DAY"
            ORDER_TYPE_MARKET, ORDER_TYPE_LIMIT = "MARKET", "LIMIT"
            PRODUCT_CNC, PRODUCT_MIS, PRODUCT_NRML = "CNC", "MIS", "NRML"
            TRANSACTION_TYPE_BUY, TRANSACTION_TYPE_SELL = "BUY", "SELL"

            def place_order(self, **kw):
                self.kw = kw
                return {"groww_order_id": "99"}

        client = Client()
        oid = GrowwBroker(client, segment="CASH").place("RELIANCE", "BUY", 3, "MARKET", product="CNC")
        self.assertEqual(oid, "99")
        self.assertEqual(client.kw["segment"], "CASH")
        self.assertEqual(client.kw["product"], "CNC")
        self.assertEqual(client.kw["trading_symbol"], "RELIANCE")
        self.assertEqual(client.kw["quantity"], 3)
        self.assertEqual(client.kw["transaction_type"], "BUY")


if __name__ == "__main__":
    unittest.main()
