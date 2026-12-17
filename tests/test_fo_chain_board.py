"""Option chain rows: calls left, puts right, spot marker between strikes."""
import unittest

import pandas as pd

from fo_view import _oi_cell, _oi_txt, _parse_pick, chain_rows


def _rows():
    df = pd.DataFrame({
        "ce_ltp": [400.0, 250.0, 120.0, 40.0, 0.0],
        "pe_ltp": [10.0, 30.0, 120.0, 250.0, 400.0],
        "ce_oi": [100_000, 200_000, 500_000, 150_000, 50_000],
        "pe_oi": [50_000, 150_000, 500_000, 800_000, 200_000],
        "ce_chg_pct": [1.5, -0.4, None, None, None],
        "pe_chg_pct": [None, None, None, 2.0, -1.0],
    }, index=[25800.0, 25850.0, 25900.0, 25950.0, 26000.0])
    return chain_rows(df, 25920.0, 25900.0)


class BoardTests(unittest.TestCase):
    def test_itm_spot_and_oi(self):
        rows = _rows()
        order = ["spot" if "spot" in r else r["k"] for r in rows]
        self.assertEqual(order, [25800.0, 25850.0, 25900.0, "spot", 25950.0, 26000.0])
        by = {r["k"]: r for r in rows if "k" in r}
        self.assertTrue(by[25850.0]["call_itm"])
        self.assertFalse(by[25850.0]["put_itm"])
        self.assertTrue(by[25950.0]["put_itm"])
        self.assertFalse(by[25950.0]["call_itm"])
        self.assertTrue(by[25900.0]["atm"])
        self.assertTrue(by[25900.0]["call_itm"])
        self.assertEqual(by[25850.0]["ce_chg"], -0.4)
        self.assertEqual(by[26000.0]["ce_ltp"], 0.0)
        low = _oi_cell(by[25800.0]["ce_oi"], by[25800.0]["ce_max"], "ce", True)
        atm = _oi_cell(by[25900.0]["ce_oi"], by[25900.0]["ce_max"], "ce", True)
        self.assertIn("width:20%", low)
        self.assertIn("width:100%", atm)
        self.assertIn("5.00L", atm)
        self.assertIn('title="500,000"', atm)

    def test_parse_pick(self):
        self.assertEqual(_parse_pick("25900-CE"), (25900.0, "CE"))
        self.assertEqual(_parse_pick("25900.5-PE"), (25900.5, "PE"))
        self.assertIsNone(_parse_pick(""))
        self.assertIsNone(_parse_pick("25900"))
        self.assertIsNone(_parse_pick("25900-XX"))
        self.assertEqual(_oi_txt(500_000), "5.00L")
        self.assertEqual(_oi_txt(50_000), "50.0K")


if __name__ == "__main__":
    unittest.main()
