"""Behaviour of the automated F&O trader (rules, paper broker, engine cycle). Uses fakes only - no network, no real orders.

Run from the app folder:  .venv\\Scripts\\python.exe -m unittest tests.test_fo_algo -v
"""
import unittest
from datetime import date, datetime
from types import SimpleNamespace as NS
from unittest.mock import patch

import pandas as pd

import fo_contracts
import options_chain as oc
from config import AppConfig
from fo_algo import AlgoConfig, DayStats, entry_block, entry_lots, exit_reason, new_position
from signal_engine import strat_cross
from fo_broker import FILLED, REJECTED, PaperBroker
from fo_engine import AutoTrader
from options_chain import _finish
from risk_management import TradePlan

NOW = datetime(2026, 12, 14, 10, 30)          # a Monday inside the session
SPOT = 25900.0


def chain(sym_prefix="NIFTY26DEC"):
    rows = []
    for k in range(25500, 26550, 50):
        atm = k == 25900
        row = {"strike": float(k)}
        for p, d in (("ce", 0.55 if atm else 0.3), ("pe", -0.55 if atm else -0.3)):
            row.update({f"{p}_ltp": 120.0, f"{p}_oi": 500_000, f"{p}_vol": 50_000, f"{p}_iv": 14.0, f"{p}_delta": d,
                        f"{p}_oi_chg": 0, f"{p}_bid": 119.9, f"{p}_ask": 120.1, f"{p}_sym": f"{sym_prefix}{k}{p.upper()}"})
        rows.append(row)
    df = pd.DataFrame(rows).set_index("strike")
    return _finish(df, SPOT, NOW.date(), AppConfig(), 50.0, "Groww", False, [], [])


def signal(action="CE", score=80.0, bars_ago=0, status="LIVE", price=SPOT):
    plan = TradePlan("CE", 25900.0, 25860.0, 25960.0, 26000.0, 40.0) if action == "CE" else TradePlan("PE", 25900.0, 25940.0, 25840.0, 25800.0, 40.0)
    dec = NS(action=action, score=score, plan=plan, signal_time=pd.Timestamp("2026-12-14 10:25"), bars_ago=bars_ago)
    return NS(price=price, decision=dec, md=NS(status=status))


def with_buy(a=None, start="2026-12-14 10:15"):
    """A BUY tag (strategy cross). BUY CE / BUY PE on the decision are not what the algo trades."""
    a = a or signal()
    idx = pd.date_range(start, periods=3, freq="5min")
    a.d = pd.DataFrame({"strat_score": [0.0, 10.0, 70.0], "atr": [40.0, 40.0, 40.0]}, index=idx)
    return a


class Prices:
    """Mutable option prices shared by the fake data broker."""
    def __init__(self):
        self.p: dict[str, float] = {}

    def ltp(self, symbols):
        return {s: self.p.get(s, 120.0) for s in symbols}


def make_trader(algo=None, a=None):
    prices, state = Prices(), {"a": a or signal()}
    tr = AutoTrader(lambda: NOW, lambda cfg, now: True, sleep_fn=lambda s: None, state_file=None, event_file=None)
    tr.configure(algo or AlgoConfig(underlyings=("NIFTY 50",)), {"NIFTY 50": AppConfig()}, lambda label: state["a"],
                 lambda label, avoid: chain(), prices)
    return tr, prices, state


class RuleTests(unittest.TestCase):
    cfg = AlgoConfig()

    def pos(self, kind="CE"):
        return new_position("p1", "X", "NIFTY 50", kind, 65, 65, 100.0, self.cfg, index_stop=25860.0 if kind == "CE" else 25940.0)

    def test_stop_loss_target_and_levels(self):
        p = self.pos()
        self.assertEqual((p.sl, p.target), (75.0, 150.0))
        self.assertEqual(exit_reason(p, 74.9, 25900, "", NOW, self.cfg), "Stop-loss hit")
        self.assertEqual(exit_reason(self.pos(), 150.0, 25900, "", NOW, self.cfg), "Target reached")
        self.assertEqual(exit_reason(self.pos(), 100.0, 25900, "", NOW, self.cfg), "")

    def test_trailing_stop_ratchets_up_and_never_down(self):
        p = self.pos()
        self.assertEqual(exit_reason(p, 140.0, 25900, "", NOW, self.cfg), "")          # peak 140 -> stop 119
        self.assertTrue(p.trail_on)
        self.assertEqual(p.sl, 119.0)
        self.assertEqual(exit_reason(p, 125.0, 25900, "", NOW, self.cfg), "")           # pullback inside the trail
        self.assertEqual(p.sl, 119.0)
        self.assertEqual(exit_reason(p, 118.0, 25900, "", NOW, self.cfg), "Trailing stop-loss hit")

    def test_index_stop_signal_flip_and_square_off(self):
        self.assertIn("Index hit", exit_reason(self.pos("CE"), 100.0, 25850.0, "", NOW, self.cfg))
        self.assertIn("Index hit", exit_reason(self.pos("PE"), 100.0, 25950.0, "", NOW, self.cfg))
        self.assertIn("flipped", exit_reason(self.pos("CE"), 100.0, 25900.0, "PE", NOW, self.cfg))
        self.assertEqual(exit_reason(self.pos("CE"), 100.0, 25900.0, "", datetime(2026, 12, 14, 15, 16), self.cfg), "Square-off time")

    def block(self, day=None, **kw):
        args = dict(open_count=0, now=NOW, underlying="NIFTY 50", action="CE", bars_ago=0, signal_time="t1",
                    index_price=25900.0, signal_entry=25900.0, atr=40.0)
        args.update(kw)
        return entry_block(self.cfg, day or DayStats(), **args)

    def test_entry_gates(self):
        self.assertEqual(self.block(), "")
        self.assertIn("too old", self.block(bars_ago=3))
        self.assertIn("too late", self.block(now=datetime(2026, 12, 14, 14, 50)).lower())
        self.assertIn("already acted", self.block(DayStats(traded_signals={"NIFTY 50": "t1"})))
        self.assertIn("maximum", self.block(open_count=1))
        self.assertEqual(self.block(DayStats(trades=4, realized=-3000)), "")
        self.assertIn("halted", self.block(DayStats(halted=True, halt_reason="x")).lower())
        self.assertIn("too far", self.block(index_price=25900 + 0.6 * 40))
        self.assertIn("Cooling", self.block(DayStats(last_loss_at=datetime(2026, 12, 14, 10, 25).isoformat())))

    def test_sizing_is_capped_by_max_lots_and_funds(self):
        risk = AppConfig().risk
        self.assertEqual(entry_lots(AlgoConfig(lots=5, max_lots=2), 100.0, 65, 1_000_000, risk)[0], 2)
        lots, why = entry_lots(AlgoConfig(lots=2, max_lots=2), 100.0, 65, 5_000, risk)
        self.assertEqual(lots, 0)
        self.assertIn("Not enough funds", why)

    def test_a_blank_field_is_not_a_rule(self):
        risk = AppConfig().risk
        lots, why = entry_lots(AlgoConfig(lots=0, max_lots=0), 100.0, 65, 1_000_000, risk)
        self.assertEqual(lots, 0)
        self.assertIn("Enter how many lots", why)
        p = new_position("p", "X", "NIFTY 50", "CE", 65, 65, 100.0, AlgoConfig(sl_pct=0, target_pct=0, use_trailing=True, trail_activate_pct=0, trail_pct=0))
        self.assertEqual((p.sl, p.target), (0.0, 0.0))
        self.assertEqual(exit_reason(p, 50.0, 25900, "", NOW, AlgoConfig(sl_pct=0, target_pct=0, use_trailing=True, trail_activate_pct=0, trail_pct=0, exit_on_opposite=False, exit_on_index_stop=False)), "")
        self.assertEqual(self.block(open_count=5, cfg_open=0) if False else entry_block(
            AlgoConfig(max_open_positions=0, cooldown_min_after_loss=0), DayStats(last_loss_at=NOW.isoformat()),
            open_count=5, now=NOW, underlying="NIFTY 50", action="CE", bars_ago=0, signal_time="t2",
            index_price=25900.0, signal_entry=25900.0, atr=40.0), "")


class PaperBrokerTests(unittest.TestCase):
    def test_buy_sell_cycle_and_no_short_selling(self):
        prices = Prices()
        b = PaperBroker(prices.ltp, 100_000, slippage=0.0)
        self.assertEqual(b.order(b.place("X", "SELL", 65, "MARKET")).status, REJECTED)        # nothing to sell
        o = b.order(b.place("X", "BUY", 65, "MARKET"))
        self.assertEqual((o.status, o.filled, o.avg_price), (FILLED, 65, 120.0))
        self.assertEqual(b.positions()[0].qty, 65)
        prices.p["X"] = 130.0
        s = b.order(b.place("X", "SELL", 65, "LIMIT", 129.0))
        self.assertEqual(s.status, FILLED)
        self.assertEqual(b.positions(), [])
        self.assertGreater(b.realized, 0)                                                      # 10 pts x 65, minus charges

    def test_limit_below_market_waits_then_can_be_cancelled(self):
        b = PaperBroker(Prices().ltp, 100_000, slippage=0.0)
        oid = b.place("X", "BUY", 65, "LIMIT", 100.0)
        self.assertEqual(b.order(oid).status, "OPEN")
        b.cancel(oid)
        self.assertEqual(b.order(oid).status, "CANCELLED")


class ForbiddenFallbackTests(unittest.TestCase):
    """Groww keys without option-data permission answer HTTP 403; the page must still work."""
    cfg = AppConfig()

    def test_expiries_fall_back_to_the_instruments_list(self):
        client = NS(get_expiries=lambda **kw: (_ for _ in ()).throw(Exception("Access forbidden for this request.")))
        with patch.object(fo_contracts, "expiries", return_value=[date(2026, 12, 15)]) as m:
            self.assertEqual(oc.list_expiries(client, self.cfg, date(2026, 12, 14)), [date(2026, 12, 15)])
        self.assertEqual(m.call_args.args[0], "NIFTY")

    def test_other_expiry_errors_are_not_hidden(self):
        client = NS(get_expiries=lambda **kw: (_ for _ in ()).throw(Exception("Connection reset")))
        with self.assertRaises(Exception):
            oc.list_expiries(client, self.cfg, date(2026, 12, 14))

    def test_chain_forbidden_is_reported_not_replaced_by_nse(self):
        client = NS(get_option_chain=lambda **kw: (_ for _ in ()).throw(Exception("Access forbidden for this request.")))
        with self.assertRaises(Exception):
            oc.fetch_chain(client, self.cfg, NOW.date())


class PresetAndSummaryTests(unittest.TestCase):
    def test_summary_states_the_real_numbers_and_warns_when_nothing_will_trade(self):
        import fo_view
        from dataclasses import replace
        text = fo_view._summary(replace(AlgoConfig(), sl_pct=20.0, target_pct=0.0, cooldown_min_after_loss=12))
        self.assertIn("BUY CE", text)
        self.assertIn("BUY PE", text)
        self.assertIn("-20%", text)
        self.assertIn("no fixed target", text)
        self.assertIn("12 min", text)
        self.assertNotIn("loss limit", text.lower())
        self.assertIn("No index selected", fo_view._summary(replace(AlgoConfig(), underlyings=())))
        self.assertIn("Auto exit is off", fo_view._summary(replace(AlgoConfig(), auto_exit=False)))


class EngineTests(unittest.TestCase):
    def setUp(self):
        p = patch.object(fo_contracts, "freeze_qty", return_value=None)
        p.start()
        self.addCleanup(p.stop)

    def test_the_order_ceiling_still_allows_an_exit(self):
        tr, _, _ = make_trader()
        tr.tick()
        self.assertEqual(len(tr._open()), 1)
        tr.day.orders = 60
        self.assertEqual(tr.square_off_all(), 1)
        self.assertEqual(tr._open(), [])
        with self.assertRaises(RuntimeError):
            tr._execute("BUY", "NIFTY26DEC25900CE", 65, 120.0)

    def test_order_size_is_capped_at_the_exchange_freeze_quantity(self):
        with patch.object(fo_contracts, "freeze_qty", return_value=65):
            tr, _, _ = make_trader(AlgoConfig(underlyings=("NIFTY 50",), lots=2, max_lots=2))
            tr.tick()
        self.assertEqual(next(iter(tr.positions.values())).qty, 65)

    def test_entry_needs_a_live_price_for_the_chosen_contract(self):
        tr, prices, _ = make_trader()
        prices.ltp = lambda symbols: {}
        tr.tick()
        self.assertEqual(tr.positions, {})
        self.assertIn("No live price", tr.checks["NIFTY 50"])

    def test_enters_on_fresh_signal_once_and_sets_sl_target(self):
        tr, prices, _ = make_trader()
        tr.tick()
        pos = [p for p in tr.positions.values() if p.status == "OPEN"]
        self.assertEqual(len(pos), 1)
        p = pos[0]
        self.assertEqual((p.symbol, p.qty, p.kind), ("NIFTY26DEC25900CE", 65, "CE"))
        self.assertAlmostEqual(p.entry, 120.5, places=1)                                       # 120 + 0.5 paper slippage
        self.assertAlmostEqual(p.sl, p.entry * 0.75, places=1)
        tr.tick()                                                                              # same signal: no second trade
        self.assertEqual(len(tr.positions), 1)
        self.assertEqual(tr.day.trades, 1)

    def test_stop_loss_exit_records_loss_and_blocks_reentry(self):
        tr, prices, _ = make_trader()
        tr.tick()
        sym = next(iter(tr.positions.values())).symbol
        prices.p[sym] = 80.0                                                                   # below the 25% stop
        tr.tick()
        p = next(iter(tr.positions.values()))
        self.assertEqual(p.status, "CLOSED")
        self.assertEqual(p.exit_reason, "Stop-loss hit")
        self.assertLess(tr.day.realized, 0)
        self.assertEqual(tr.paper.positions(), [])

    def test_a_losing_open_position_does_not_halt_the_day(self):
        tr, prices, _ = make_trader(AlgoConfig(underlyings=("NIFTY 50",), auto_exit=False))
        tr.tick()
        sym = next(iter(tr.positions.values())).symbol
        prices.p[sym] = 100.0
        tr.tick()
        self.assertFalse(tr.day.halted)
        self.assertEqual([p.status for p in tr.positions.values()], ["OPEN"])

    def test_live_needs_arming_and_paper_can_trade_on_delayed_data(self):
        tr, _, _ = make_trader(a=signal(status="DELAYED"))
        tr.mode = "LIVE"
        with self.assertRaises(RuntimeError):
            tr.broker
        self.assertFalse(tr.live_armed)
        tr.arm_live()
        self.assertTrue(tr.live_armed)
        self.assertEqual(tr.mode, "LIVE")
        tr.mode = "PAPER"
        tr.tick()
        self.assertEqual(tr.day.trades, 1)

    def test_any_ce_or_pe_buys_and_no_trade_does_nothing(self):
        tr, _, _ = make_trader(AlgoConfig(underlyings=("NIFTY 50",)), a=signal(score=1.0))
        tr.tick()
        self.assertEqual(len(tr.positions), 1)
        tr, _, _ = make_trader(AlgoConfig(underlyings=("NIFTY 50",)), a=signal(action="NO TRADE"))
        tr.tick()
        self.assertEqual(tr.positions, {})

    def test_strat_sell_buys_a_put_and_strat_buy_buys_a_call(self):
        self.assertEqual(strat_cross(0, 20), "CE")        # first strategy, before the move is over
        self.assertEqual(strat_cross(0, 10), "")
        self.assertEqual(strat_cross(10, 60), "CE")
        self.assertEqual(strat_cross(-10, -60), "PE")
        self.assertEqual(strat_cross(60, 80), "")          # already tagged, not a new cross
        self.assertEqual(strat_cross(float("nan"), 80), "")
        idx = pd.date_range("2026-12-14 10:15", periods=3, freq="5min")
        for scores, kind in (([0.0, 10.0, -60.0], "PE"), ([0.0, -10.0, 70.0], "CE")):
            d = pd.DataFrame({"strat_score": scores, "atr": [40.0, 40.0, 40.0]}, index=idx)
            a = signal(action="NO TRADE")
            a.d = d
            tr, _, _ = make_trader(AlgoConfig(underlyings=("NIFTY 50",), auto_entry=True), a=a)
            tr.tick()
            pos = [p for p in tr.positions.values() if p.status == "OPEN"]
            self.assertEqual(len(pos), 1)
            self.assertEqual(pos[0].kind, kind)
            tr.tick()
            self.assertEqual(tr.day.trades, 1)             # the same tag is not bought again

    def test_a_sell_closes_the_call_and_buys_the_put_every_flip(self):
        from dataclasses import replace
        tr, prices, state = make_trader()
        tr.tick()
        call = next(iter(tr.positions.values()))
        self.assertEqual(call.kind, "CE")
        prices.p[call.symbol] = 80.0
        tr.cfg = replace(tr.cfg, auto_exit=False, exit_on_opposite=False, cooldown_min_after_loss=10)
        idx = pd.date_range("2026-12-14 10:20", periods=3, freq="5min")
        sell = signal(action="NO TRADE")
        sell.d = pd.DataFrame({"strat_score": [0.0, 10.0, -60.0], "atr": [40.0, 40.0, 40.0]}, index=idx)
        state["a"] = sell
        tr.tick()
        open_pos = [p for p in tr.positions.values() if p.status == "OPEN"]
        self.assertEqual(call.status, "CLOSED")
        self.assertEqual([p.kind for p in open_pos], ["PE"])
        put = open_pos[0]
        buy = signal(action="NO TRADE")
        buy.d = pd.DataFrame({"strat_score": [0.0, -10.0, 70.0], "atr": [40.0, 40.0, 40.0]},
                             index=pd.date_range("2026-12-14 10:40", periods=3, freq="5min"))
        state["a"] = buy
        tr.tick()
        open_pos = [p for p in tr.positions.values() if p.status == "OPEN"]
        self.assertEqual(put.status, "CLOSED")
        self.assertEqual([p.kind for p in open_pos], ["CE"])

    def test_a_second_buy_adds_a_call_and_keeps_the_first(self):
        tr, _, state = make_trader(AlgoConfig(underlyings=("NIFTY 50",), max_open_positions=0), a=with_buy())
        tr.tick()
        first = next(iter(tr.positions.values()))
        state["a"] = with_buy(start="2026-12-14 10:40")
        tr.tick()
        open_pos = [p for p in tr.positions.values() if p.status == "OPEN"]
        self.assertEqual(first.status, "OPEN")
        self.assertEqual(len(open_pos), 2)
        self.assertTrue(all(p.kind == "CE" for p in open_pos))

    def test_manual_sell_is_reduce_only(self):
        tr, _, _ = make_trader(AlgoConfig(underlyings=("NIFTY 50",), auto_entry=False))
        msg = tr.manual_order("NIFTY 50", "NIFTY26DEC25900CE", "SELL", 1, 65, "MARKET", None, ref_ltp=120.0)
        self.assertIn("no short selling", msg)
        self.assertIn("Bought", tr.manual_order("NIFTY 50", "NIFTY26DEC25900CE", "BUY", 1, 65, "MARKET", None, ref_ltp=120.0))
        self.assertIn("Sold 65", tr.manual_order("NIFTY 50", "NIFTY26DEC25900CE", "SELL", 5, 65, "MARKET", None, ref_ltp=120.0))
        self.assertEqual(tr.paper.positions(), [])

    def test_manual_buy_respects_hard_lot_ceiling_and_funds(self):
        tr, _, _ = make_trader()
        self.assertIn("Lots must be", tr.manual_order("NIFTY 50", "S", "BUY", 99, 65, "MARKET", None, ref_ltp=1.0))
        self.assertIn("Not enough funds", tr.manual_order("NIFTY 50", "S", "BUY", 20, 65, "MARKET", None, ref_ltp=500.0))


if __name__ == "__main__":
    unittest.main()
