"""Quote board stores the latest index and option prices from one Groww poll."""
import unittest

from quote_board import QuoteBoard


class Fake:
    EXCHANGE_NSE = "NSE"
    SEGMENT_CASH = "CASH"
    SEGMENT_FNO = "FNO"

    def get_quote(self, **kw):
        return {"last_price": 25920.5}

    def get_ltp(self, **kw):
        return {"NSE_NIFTY26DEC25900CE": {"ltp": 155.9}, "NSE_NIFTY26DEC25900PE": 40.25}


class QuoteTests(unittest.TestCase):
    def test_pull_keeps_index_and_option_prices(self):
        b = QuoteBoard()
        b.client = Fake()
        b.exchange = "NSE"
        b.index = "NIFTY"
        b.options = ["NIFTY26DEC25900CE", "NIFTY26DEC25900PE"]
        b._pull()
        self.assertEqual(b.snapshot(), {"NIFTY": 25920.5, "NIFTY26DEC25900CE": 155.9, "NIFTY26DEC25900PE": 40.25})


if __name__ == "__main__":
    unittest.main()
