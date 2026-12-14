"""Option Chain Intelligence: analysis, strike selection, signals, risk, paper trading, storage, ML leakage / calibration and backtest.

Uses synthetic fixtures only - no network, no real orders. Run from the app folder:
    .venv\\Scripts\\python.exe -m unittest tests.test_oci -v
"""
import tempfile
import unittest
from dataclasses import replace
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from config import CostConfig
from oci_analysis import (LONG_BUILDUP, LONG_UNWINDING, NEUTRAL, OI_BUILDUP, SHORT_BUILDUP, SHORT_COVERING, analyze_chain, classify, normalize_chain)
from oci_backtest import compare, load_replay, rules_decider, simulate
from oci_config import AnalysisRules, ExecutionRules, MlRules, OciConfig, normalised_weights
from oci_ml import FEATURES, add_labels, build_features, split_chronological, train_horizon
from oci_risk import DayState, build_plan, sizing_lots, validate_order
from oci_signals import BUY_CALL, BUY_PUT, NO_TRADE, Context, TechState, evaluate
from oci_store import OciStore
from oci_strikes import select_strike
from oci_trader import OciTrader

NOW = datetime(2026, 12, 14, 11, 0)             # a Monday inside the session
EXPIRY = date(2026, 12, 17)
SPOT = 25900.0
STEP = 50.0
CFG = OciConfig()


def make_chain(spot=SPOT, put_writing=True, call_unwinding=True, bid_ask=0.4, put_wall=25800.0, call_wall=26100.0, oi_chg=True) -> pd.DataFrame:
    """A liquid synthetic chain with a put wall below and a call wall above the spot."""
    rows = []
    for k in np.arange(25400.0, 26500.0, STEP):
        row = {"strike": float(k)}
        for s, sign in (("ce", 1), ("pe", -1)):
            intrinsic = max(sign * (spot - k), 0)
            ltp = round(intrinsic + 120 * np.exp(-abs(spot - k) / 150), 2)
            wall = (s == "pe" and k == put_wall) or (s == "ce" and k == call_wall)
            oi = 2_000_000 if wall else 400_000
            chg, pct = np.nan, np.nan
            if oi_chg:
                if s == "pe" and k == put_wall and put_writing:
                    chg, pct = 300_000.0, -6.0                 # puts written: OI up, premium down
                elif s == "ce" and k == call_wall and call_unwinding:
                    chg, pct = -250_000.0, 4.0                 # calls covered: OI down, premium up
                else:
                    chg, pct = 0.0, 0.0
            row.update({f"{s}_ltp": ltp, f"{s}_oi": float(oi), f"{s}_oi_chg": chg, f"{s}_chg_pct": pct, f"{s}_vol": 80_000.0, f"{s}_iv": 14.0,
                        f"{s}_bid": round(ltp - bid_ask, 2), f"{s}_ask": round(ltp + bid_ask, 2), f"{s}_bid_qty": 5000.0, f"{s}_ask_qty": 5000.0,
                        f"{s}_delta": (0.5 - (k - spot) / 600) * sign if s == "ce" else -(0.5 + (k - spot) / 600)})
        rows.append(row)
    return pd.DataFrame(rows).set_index("strike")


def bull_tech() -> TechState:
    return TechState(close=25905.0, vwap=25880.0, ema_fast=25890.0, ema_slow=25870.0, ema_long=25840.0, rsi=60.0, atr=25.0, pat_bull=0.8, pat_bear=0.0,
                     candles=0.5, structure=0.6, bar_time="2026-12-14T10:55:00")


def bear_tech() -> TechState:
    return TechState(close=25895.0, vwap=25920.0, ema_fast=25910.0, ema_slow=25930.0, ema_long=25960.0, rsi=40.0, atr=25.0, pat_bull=0.0, pat_bear=0.8,
                     candles=-0.5, structure=-0.6, bar_time="2026-12-14T10:55:00")


def context(df=None, tech=None, momentum=0.08, block="", prev=None, **kw) -> Context:
    base = dict(df=make_chain() if df is None else df, spot=SPOT, step=STEP, expiry=EXPIRY, now=NOW, tech=bull_tech() if tech is None else tech, prev_df=prev,
                momentum_pct=momentum, data_block=block, funds=500_000.0, open_exposure=0.0, day=DayState(), lot_size=65, years=3 / 365)
    base.update(kw)
    return Context(**base)


class AnalysisTests(unittest.TestCase):
    def test_classify_four_way(self):
        r = AnalysisRules()
        self.assertEqual(classify(100_000, 1_000_000, 5, r), LONG_BUILDUP)
        self.assertEqual(classify(100_000, 1_000_000, -5, r), SHORT_BUILDUP)
        self.assertEqual(classify(-100_000, 1_000_000, 5, r), SHORT_COVERING)
        self.assertEqual(classify(-100_000, 1_000_000, -5, r), LONG_UNWINDING)
        self.assertEqual(classify(100_000, 1_000_000, None, r), OI_BUILDUP)       # premium change unavailable -> generic label
        self.assertEqual(classify(1_000, 1_000_000, 5, r), NEUTRAL)               # too small to matter
        self.assertEqual(classify(float("nan"), 1_000_000, 5, r), "n/a")

    def test_levels_pcr_and_flow(self):
        an = analyze_chain(make_chain(), SPOT, STEP, AnalysisRules())
        self.assertEqual(an.support.strike, 25800.0)
        self.assertEqual(an.resistance.strike, 26100.0)
        self.assertEqual(an.put_wall, 25800.0)
        self.assertEqual(an.call_wall, 26100.0)
        self.assertAlmostEqual(an.pcr_oi, normalize_chain(make_chain())["pe_oi"].sum() / normalize_chain(make_chain())["ce_oi"].sum())
        self.assertGreater(an.flow_net, 0)                                         # put writing + call covering = bullish flow
        self.assertEqual(an.table.at[25800.0, "pe_class"], SHORT_BUILDUP)
        self.assertEqual(an.table.at[26100.0, "ce_class"], SHORT_COVERING)

    def test_change_in_pcr_from_previous_snapshot(self):
        prev = make_chain()
        prev["pe_oi"] = prev["pe_oi"] * 0.9
        an = analyze_chain(make_chain(), SPOT, STEP, AnalysisRules(), prev)
        self.assertGreater(an.d_pcr, 0)

    def test_missing_fields_are_reported_not_invented(self):
        df = make_chain(oi_chg=False).drop(columns=["ce_bid", "pe_bid", "ce_bid_qty", "pe_bid_qty", "ce_iv", "pe_iv"])
        an = analyze_chain(df, SPOT, STEP, AnalysisRules())
        self.assertIsNone(an.flow_net)
        self.assertIsNone(an.iv["atm_iv"])
        self.assertEqual(an.iv["reading"], "IV unavailable")
        self.assertTrue(an.table["ce_bid"].isna().all())
        self.assertTrue(any("Change in OI" in n for n in an.notes))


class StrikeTests(unittest.TestCase):
    def pick(self, df, kind="CE", **rules):
        from oci_config import StrikeRules
        return select_strike(df, kind, SPOT, SPOT, STEP, 3 / 365, 65, 200_000.0, replace(StrikeRules(), **rules))

    def test_picks_liquid_strike_near_atm(self):
        choice, _ = self.pick(make_chain())
        self.assertIsNotNone(choice)
        self.assertLessEqual(abs(choice.strike - SPOT), 100)
        self.assertGreater(choice.entry, choice.bid)                                # buys at the ask

    def test_rejects_wide_spread_and_illiquid(self):
        choice, why = self.pick(make_chain(bid_ask=8.0))
        self.assertIsNone(choice)
        self.assertTrue(any("spread" in m for _, m in why))
        thin = make_chain()
        thin[["ce_vol", "pe_vol"]] = 10.0
        choice, why = self.pick(thin)
        self.assertIsNone(choice)
        self.assertTrue(any("volume" in m for _, m in why))

    def test_no_quote_is_rejected_unless_allowed(self):
        df = make_chain().drop(columns=["ce_bid", "ce_ask"])
        self.assertIsNone(self.pick(df)[0])
        self.assertIsNotNone(self.pick(df, allow_unknown_spread=True)[0])

    def test_pe_candidates_have_itm_above(self):
        choice, _ = self.pick(make_chain(), "PE")
        self.assertEqual(choice.kind, "PE")


class SignalTests(unittest.TestCase):
    def test_bullish_alignment_gives_buy_call_with_reasons_and_plan(self):
        sig, _ = evaluate(context(), CFG)
        self.assertEqual(sig.action, BUY_CALL, sig.blockers)
        self.assertGreater(sig.bull_score, sig.bear_score)
        self.assertTrue(sig.reasons)
        self.assertIsNotNone(sig.plan)
        self.assertLess(sig.plan.sl, sig.plan.entry)
        self.assertLess(sig.plan.entry, sig.plan.t1)
        self.assertLess(sig.plan.t1, sig.plan.t2)
        self.assertGreaterEqual(sig.plan.rr_effective, CFG.risk.min_rr)
        self.assertIn("Bullish", sig.sentiment)

    def test_bearish_alignment_gives_buy_put(self):
        df = make_chain(put_writing=False, call_unwinding=False, put_wall=25700.0, call_wall=26000.0)
        df.loc[26000.0, ["ce_oi_chg", "ce_chg_pct"]] = [250_000.0, -6.0]               # calls written at resistance
        df.loc[25700.0, ["pe_oi_chg", "pe_chg_pct"]] = [-300_000.0, -5.0]              # puts unwound at support
        df.loc[25700.0, "pe_oi"] = 3_000_000.0
        sig, _ = evaluate(context(df=df, tech=bear_tech(), momentum=-0.08), CFG)
        self.assertEqual(sig.action, BUY_PUT, sig.blockers)

    def test_single_indicator_cannot_trigger(self):
        weights = {"oi": 0, "oi_change": 0, "price_action": 0, "pcr": 0, "technical": 100}
        cfg = replace(CFG, signal=replace(CFG.signal, weights=weights, min_confirming_components=1))
        sig, _ = evaluate(context(), cfg)
        self.assertEqual(sig.action, NO_TRADE)
        self.assertTrue(any("indicator group" in b for b in sig.blockers))

    def test_conflicting_indicators_give_no_trade(self):
        sig, _ = evaluate(context(tech=bear_tech(), momentum=-0.1), CFG)               # bullish chain, bearish price and indicators
        self.assertEqual(sig.action, NO_TRADE)
        self.assertTrue(sig.blockers)

    def test_unreliable_data_blocks_trading_but_keeps_analysis(self):
        sig, an = evaluate(context(block="Option-chain data is stale (200s old)"), CFG)
        self.assertEqual(sig.action, NO_TRADE)
        self.assertIn("stale", sig.blockers[0])
        self.assertIsNotNone(an.support)

    def test_missing_oi_change_leaves_chain_conditions_unmet(self):
        sig, _ = evaluate(context(df=make_chain(oi_chg=False)), CFG)
        self.assertEqual(sig.action, NO_TRADE)

    def test_opening_and_closing_windows_are_quiet(self):
        sig, _ = evaluate(context(now=datetime(2026, 12, 14, 9, 20)), CFG)
        self.assertEqual(sig.action, NO_TRADE)
        sig, _ = evaluate(context(now=datetime(2026, 12, 14, 15, 15)), CFG)
        self.assertEqual(sig.action, NO_TRADE)

    def test_weights_are_normalised_and_configurable(self):
        w = normalised_weights({"oi": 30, "oi_change": 25, "price_action": 20, "pcr": 10, "technical": 15})
        self.assertAlmostEqual(sum(w.values()), 1.0)
        self.assertAlmostEqual(w["oi"], 0.30)
        self.assertAlmostEqual(sum(normalised_weights({}).values()), 1.0)

    def test_same_inputs_same_key(self):
        a, _ = evaluate(context(), CFG)
        b, _ = evaluate(context(), CFG)
        self.assertEqual(a.key, b.key)


class RiskTests(unittest.TestCase):
    def choice(self):
        c, _ = select_strike(make_chain(), "CE", SPOT, SPOT, STEP, 3 / 365, 65, 200_000.0, CFG.strike)
        return c

    def test_plan_sizing_respects_limits(self):
        rules = replace(CFG.risk, lot_size=65)
        plan, why = build_plan(self.choice(), 25.0, SPOT, 26200.0, rules, 500_000.0)
        self.assertIsNotNone(plan, why)
        self.assertLessEqual(plan.max_loss, rules.capital * rules.risk_per_trade_pct / 100 + 1e-6)
        self.assertLessEqual(plan.cost, rules.capital * rules.max_exposure_pct / 100 + 1e-6)
        self.assertEqual(plan.qty, plan.lots * 65)

    def test_no_room_before_resistance_is_refused(self):
        plan, why = build_plan(self.choice(), 25.0, SPOT, SPOT + 10, CFG.risk, 500_000.0)
        self.assertIsNone(plan)
        self.assertIn("Reward/risk", why)

    def test_missing_atr_refuses(self):
        plan, why = build_plan(self.choice(), None, SPOT, None, CFG.risk, 500_000.0)
        self.assertIsNone(plan)

    def test_insufficient_funds_gives_zero_lots(self):
        lots, why = sizing_lots(100.0, 80.0, CFG.risk, 65, 1_000.0)
        self.assertEqual(lots, 0)
        self.assertIn("funds", why)

    def test_validate_order_blocks_each_problem(self):
        plan, _ = build_plan(self.choice(), 25.0, SPOT, None, replace(CFG.risk, lot_size=65), 500_000.0)
        ok = validate_order(CFG.risk, plan, 65, plan.symbol, 500_000.0, DayState(), NOW, 0, 0.0)
        self.assertEqual(ok, [])
        self.assertTrue(any("Lot size" in p for p in validate_order(CFG.risk, plan, 75, plan.symbol, 500_000.0, DayState(), NOW, 0, 0.0)))
        self.assertTrue(any("Instrument" in p for p in validate_order(CFG.risk, plan, 65, None, 500_000.0, DayState(), NOW, 0, 0.0)))
        self.assertTrue(any("funds" in p for p in validate_order(CFG.risk, plan, 65, plan.symbol, 100.0, DayState(), NOW, 0, 0.0)))
        self.assertTrue(any("Daily loss" in p for p in validate_order(CFG.risk, plan, 65, plan.symbol, 500_000.0, DayState(realized=-10_000), NOW, 0, 0.0)))
        self.assertTrue(any("Maximum trades" in p for p in validate_order(CFG.risk, plan, 65, plan.symbol, 500_000.0, DayState(trades=3), NOW, 0, 0.0)))
        self.assertTrue(any("already open" in p for p in validate_order(CFG.risk, plan, 65, plan.symbol, 500_000.0, DayState(), NOW, 1, 0.0)))
        self.assertTrue(any("freeze" in p for p in validate_order(CFG.risk, plan, 65, plan.symbol, 500_000.0, DayState(), NOW, 0, 0.0, freeze_qty=10)))


class TraderTests(unittest.TestCase):
    def setUp(self):
        self.now = NOW
        self.trader = OciTrader(CostConfig(), 200_000.0, ExecutionRules(), lambda: self.now, state_file=None)
        self.df = make_chain()
        self.trader.update_quotes(self.df, "17DEC26")
        sig, _ = evaluate(context(df=self.df), CFG)
        self.assertEqual(sig.action, BUY_CALL, sig.blockers)
        self.sig = sig

    def test_paper_entry_fills_at_ask_plus_slippage_and_tracks_state(self):
        msg = self.trader.enter(self.sig, 65, None, replace(CFG.risk, lot_size=65), self.now)
        self.assertTrue(msg.startswith("Bought"), msg)
        pos = self.trader.open_positions()[0]
        ask = self.df.at[self.sig.strike.strike, "ce_ask"]
        self.assertGreaterEqual(pos.entry, ask)                                    # never better than the ask
        self.assertEqual(self.trader.day.trades, 1)
        self.assertLess(pos.sl, pos.entry)

    def test_stop_loss_exit_and_realised_loss_includes_charges(self):
        self.trader.enter(self.sig, 65, None, replace(CFG.risk, lot_size=65), self.now)
        pos = self.trader.open_positions()[0]
        crash = self.df.copy()
        k = pos.strike
        crash.loc[k, ["ce_ltp", "ce_bid", "ce_ask"]] = [pos.sl - 5, pos.sl - 5.2, pos.sl - 4.8]
        self.trader.update_quotes(crash, "17DEC26")
        self.trader.manage(CFG.risk, self.now, True)
        self.assertEqual(self.trader.open_positions(), [])
        self.assertLess(self.trader.day.realized, 0)
        self.assertEqual(self.trader.positions[0].exit_reason, "Stop-loss hit")

    def test_target_two_exit_is_a_profit(self):
        self.trader.enter(self.sig, 65, None, replace(CFG.risk, lot_size=65), self.now)
        pos = self.trader.open_positions()[0]
        up = self.df.copy()
        up.loc[pos.strike, ["ce_ltp", "ce_bid", "ce_ask"]] = [pos.t2 + 3, pos.t2 + 2.8, pos.t2 + 3.2]
        self.trader.update_quotes(up, "17DEC26")
        self.trader.manage(CFG.risk, self.now, True)
        self.assertEqual(self.trader.positions[0].exit_reason, "Target 2 reached")
        self.assertGreater(self.trader.day.realized, 0)

    def test_stale_data_does_not_trade_exits(self):
        self.trader.enter(self.sig, 65, None, replace(CFG.risk, lot_size=65), self.now)
        pos = self.trader.open_positions()[0]
        crash = self.df.copy()
        crash.loc[pos.strike, ["ce_ltp", "ce_bid", "ce_ask"]] = [1.0, 0.9, 1.1]
        self.trader.update_quotes(crash, "17DEC26")
        self.trader.manage(CFG.risk, self.now, False)
        self.assertEqual(len(self.trader.open_positions()), 1)

    def test_second_entry_refused_while_a_position_is_open(self):
        self.trader.enter(self.sig, 65, None, replace(CFG.risk, lot_size=65), self.now)
        msg = self.trader.enter(self.sig, 65, None, replace(CFG.risk, lot_size=65), self.now)
        self.assertIn("already open", msg)

    def test_wrong_lot_size_is_refused(self):
        msg = self.trader.enter(self.sig, 75, None, replace(CFG.risk, lot_size=65), self.now)
        self.assertTrue(msg.startswith("Entry refused"))
        self.assertEqual(self.trader.day.trades, 0)

    def test_live_broker_is_refused_while_disabled(self):
        class Live:
            is_live = True
            name = "Groww"

            def funds(self):
                raise AssertionError("a disabled live broker must not even be queried")

            def place(self, *a, **k):
                raise AssertionError("no real order may be placed")
        t = OciTrader(CostConfig(), 200_000.0, ExecutionRules(live_enabled=False), lambda: self.now, state_file=None, broker=Live())
        self.assertIn("disabled", t.enter(self.sig, 65, None, CFG.risk, self.now))

    def test_state_survives_restart(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "paper.json"
            t = OciTrader(CostConfig(), 200_000.0, ExecutionRules(), lambda: self.now, state_file=f)
            t.update_quotes(self.df, "17DEC26")
            t.enter(self.sig, 65, None, replace(CFG.risk, lot_size=65), self.now)
            again = OciTrader(CostConfig(), 200_000.0, ExecutionRules(), lambda: self.now, state_file=f)
            self.assertEqual(len(again.open_positions()), 1)
            self.assertEqual(again.day.trades, 1)
            self.assertLess(again.broker.funds().available, 200_000.0)


class StoreTests(unittest.TestCase):
    def test_duplicate_signals_are_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            s = OciStore(Path(d) / "h.sqlite")
            self.assertTrue(s.add_signal("CE|2026-12-17|25900|10:55", NOW, "BUY CALL", {"direction": "CE"}))
            self.assertFalse(s.add_signal("CE|2026-12-17|25900|10:55", NOW, "BUY CALL", {"direction": "CE"}))
            self.assertEqual(len(s.signals()), 1)

    def test_snapshot_round_trip(self):
        with tempfile.TemporaryDirectory() as d:
            s = OciStore(Path(d) / "h.sqlite")
            chain = normalize_chain(make_chain())
            sid = s.add_snapshot(NOW, "NIFTY", EXPIRY, SPOT, chain, {"atm": SPOT, "step": STEP, "pcr_oi": 1.1, "max_pain": SPOT, "source": "Groww", "delayed": False},
                                 bull_tech().to_dict())
            self.assertIsNotNone(sid)
            self.assertIsNone(s.add_snapshot(NOW, "NIFTY", EXPIRY, SPOT, chain, {}, None))        # same timestamp: not stored twice
            back = s.chain(sid)
            self.assertEqual(len(back), len(chain))
            self.assertAlmostEqual(back.at[25800.0, "pe_oi"], chain.at[25800.0, "pe_oi"])
            self.assertEqual(s.stats()["snapshots"], 1)
            self.assertEqual(TechState.from_dict(__import__("json").loads(s.snapshots().iloc[0]["tech"])).rsi, 60.0)


def synthetic_history(store: OciStore, days=4, per_day=150, seed=1, signal=0.0) -> None:
    """Random-walk NIFTY with a chain per snapshot. `signal` > 0 makes the next move depend on the current put-call ratio (a learnable edge)."""
    rng = np.random.default_rng(seed)
    spot = 25900.0
    pcr = 1.0
    for d in range(days):
        day = datetime(2026, 12, 1 + d)
        while day.weekday() >= 5:
            day += timedelta(days=1)
        t = day.replace(hour=9, minute=20)
        for i in range(per_day):
            pcr = float(np.clip(pcr + rng.normal(0, 0.03), 0.5, 1.8))
            spot += rng.normal(0, 4) + signal * (pcr - 1.0) * 6
            chain = make_chain(spot=round(spot / STEP) * STEP, put_wall=round(spot / STEP) * STEP - 100, call_wall=round(spot / STEP) * STEP + 200)
            chain["pe_oi"] = chain["pe_oi"] * pcr
            tech = bull_tech().to_dict() | {"close": spot, "rsi": float(50 + rng.normal(0, 8)), "vwap": spot - rng.normal(0, 10)}
            store.add_snapshot(t, "NIFTY", date(2026, 12, 17), spot, normalize_chain(chain), {"atm": round(spot / STEP) * STEP, "step": STEP, "pcr_oi": pcr, "max_pain": spot,
                                                                                         "source": "Groww", "delayed": False}, tech)
            t += timedelta(minutes=2)


class MlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.store = OciStore(Path(cls.tmp.name) / "h.sqlite")
        synthetic_history(cls.store)
        cls.meta = cls.store.snapshots()
        cls.strikes = cls.store.strikes_bulk(cls.meta["id"].tolist())

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_features_use_only_the_past(self):
        full = build_features(self.meta, self.strikes)
        cut = self.meta.iloc[:300]
        part = build_features(cut, self.strikes[self.strikes["snapshot_id"].isin(cut["id"])])
        pd.testing.assert_frame_equal(full.loc[part.index, FEATURES], part[FEATURES], check_exact=False, rtol=1e-9)

    def test_changing_the_future_does_not_change_past_features(self):
        base = build_features(self.meta, self.strikes)
        m2 = self.meta.copy()
        m2.loc[m2.index[-100:], "spot"] = m2["spot"].iloc[-100:] * 1.2                     # rewrite the last 100 snapshots
        again = build_features(m2, self.strikes)
        keep = base.index[:-110]
        pd.testing.assert_frame_equal(base.loc[keep, FEATURES], again.loc[keep, FEATURES], check_exact=False, rtol=1e-9)

    def test_labels_look_forward_within_the_day_only(self):
        data = add_labels(build_features(self.meta, self.strikes), (5, 15), 0.5)
        self.assertTrue(data["ret_5m"].notna().sum() > 100)
        last_of_day = data.groupby(data["ts"].dt.date)["ts"].idxmax()
        self.assertTrue(data.loc[last_of_day, "ret_15m"].isna().all())                     # nothing to look at after the close
        ok = data["t_exit_15m"].notna()
        self.assertTrue(((data.loc[ok, "t_exit_15m"] - data.loc[ok, "ts"]) >= pd.Timedelta(minutes=15)).all())

    def test_split_is_chronological_with_embargo(self):
        data = add_labels(build_features(self.meta, self.strikes), (15,), 0.5)
        d = data[data["ret_15m"].notna()]
        train, cal, test = split_chronological(d, 15, MlRules())
        self.assertLess(train["ts"].max(), cal["ts"].min())
        self.assertLess(cal["ts"].max(), test["ts"].min())
        self.assertTrue((train["t_exit_15m"] <= cal["ts"].min()).all())                    # no training label reaches into the calibration set
        self.assertTrue((cal["t_exit_15m"] <= test["ts"].min()).all())

    def test_pure_noise_never_earns_a_probability(self):
        data = add_labels(build_features(self.meta, self.strikes), (15,), 0.5)
        res = train_horizon(data, 15, MlRules(min_snapshots=200, min_test_rows=100))
        self.assertIsNotNone(res.model)
        self.assertFalse(res.probability_ok, res.metrics)
        self.assertTrue(res.metrics["not_ok_reasons"])
        for p in (res.test_prob.min(), res.test_prob.max()):
            self.assertTrue(0 <= p <= 1)

    def test_too_little_history_is_not_trained(self):
        data = add_labels(build_features(self.meta.iloc[:50], self.strikes[self.strikes["snapshot_id"].isin(self.meta.iloc[:50]["id"])]), (15,), 0.5)
        res = train_horizon(data, 15, MlRules())
        self.assertIsNone(res.model)
        self.assertIn("needed", res.message)


class BacktestTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.store = OciStore(Path(cls.tmp.name) / "h.sqlite")
        synthetic_history(cls.store, days=3, per_day=120, seed=3)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_rule_replay_charges_costs_and_never_exceeds_limits(self):
        cfg = replace(CFG, risk=replace(CFG.risk, lot_size=65), signal=replace(CFG.signal, avoid_open_minutes=0))
        meta = self.store.snapshots()
        start = meta["ts"].iloc[0].to_pydatetime()
        replay = load_replay(self.store, start)
        res = simulate(replay, rules_decider(replay, cfg, cfg.risk.capital), cfg, CostConfig(), start, 15, "Rule-based")
        t = res.trades
        if len(t):
            self.assertTrue((t["charges"] > 0).all())
            self.assertTrue(np.allclose(t["net"], t["gross"] - t["charges"]))
            self.assertTrue((t["entry"] > 0).all())
            per_day = t.groupby(t["entry_time"].dt.date).size()
            self.assertTrue((per_day <= cfg.risk.max_trades_per_day).all())
            self.assertTrue((t["exit_time"] >= t["entry_time"]).all())
            same_day = (t["exit_time"].dt.date == t["entry_time"].dt.date)
            self.assertTrue(same_day.all())                                                # nothing is carried overnight
        self.assertIn("trades", res.metrics)

    def test_execution_costs_reduce_profit(self):
        cfg = replace(CFG, risk=replace(CFG.risk, lot_size=65), signal=replace(CFG.signal, avoid_open_minutes=0))
        start = self.store.snapshots()["ts"].iloc[0].to_pydatetime()
        replay = load_replay(self.store, start)
        cheap = simulate(replay, rules_decider(replay, cfg, cfg.risk.capital), cfg, CostConfig(brokerage_per_order=0, stt_sell_pct=0, exchange_txn_pct=0, sebi_pct=0,
                                                                                               stamp_buy_pct=0, gst_pct=0, slippage_points=0), start, 15, "a")
        dear = simulate(replay, rules_decider(replay, cfg, cfg.risk.capital), replace(cfg, execution=replace(cfg.execution, slippage_points=3.0)), CostConfig(), start, 15, "b")
        if cheap.metrics.get("trades") and dear.metrics.get("trades"):
            self.assertLessEqual(dear.metrics["net_pnl"], cheap.metrics["net_pnl"])

    def test_compare_runs_without_a_model(self):
        start = self.store.snapshots()["ts"].iloc[0].to_pydatetime()
        out = compare(self.store, replace(CFG, risk=replace(CFG.risk, lot_size=65)), CostConfig(), start, 15, None, pd.DataFrame())
        self.assertEqual(list(out), ["Rule-based"])


class ServiceTests(unittest.TestCase):
    """The orchestration layer without any network: a pre-loaded capture is evaluated, de-duplicated and optionally paper-traded."""

    def setUp(self):
        from unittest.mock import patch
        from oci_data import Capture, TechCapture
        from oci_service import OciService
        from config import AppConfig
        self.tmp = tempfile.TemporaryDirectory()
        self.now = NOW
        self.trader = OciTrader(CostConfig(), 200_000.0, ExecutionRules(), lambda: self.now, state_file=None)
        self.svc = OciService(OciStore(Path(self.tmp.name) / "h.sqlite"), self.trader)
        self.svc.configure(None, AppConfig())
        self.svc.now = lambda: self.now
        self.chain = normalize_chain(make_chain())
        self.Capture, self.TechCapture = Capture, TechCapture
        self.load(1)
        self.cfg = replace(CFG, risk=replace(CFG.risk, lot_size=65))
        p = patch("oci_service.data_block", lambda *a, **k: "")
        p.start()
        self.addCleanup(p.stop)
        self.addCleanup(self.tmp.cleanup)

    def load(self, seq, bar="2026-12-14T10:55:00"):
        self.svc.capture = self.Capture(seq, self.now, self.chain, SPOT, STEP, SPOT, EXPIRY, [EXPIRY], "Groww", False, [], [], 1.1, SPOT, 65, 1800, True)
        self.svc.tech = self.TechCapture(self.now, replace(bull_tech(), bar_time=bar), None, "LIVE", SPOT)
        self.trader.update_quotes(self.chain, "17DEC26")

    def test_signal_is_new_once_then_duplicate(self):
        first = self.svc._evaluate(self.cfg)
        self.assertEqual(first.signal.action, BUY_CALL, first.signal.blockers)
        self.assertTrue(first.is_new)
        again = self.svc._evaluate(replace(self.cfg, auto_paper=False, expiry_index=0, ml=replace(self.cfg.ml, entry_prob=0.6)))   # new settings: re-evaluated
        self.assertFalse(again.is_new)
        self.assertTrue(again.note)
        self.assertEqual(len(self.svc.store.signals()), 1)

    def test_same_direction_is_held_back_by_the_cooldown_then_allowed(self):
        self.assertTrue(self.svc._evaluate(self.cfg).is_new)
        self.load(2, "2026-12-14T11:00:00")                                          # next candle: a different key
        held = self.svc._evaluate(self.cfg)
        self.assertFalse(held.is_new)
        self.assertIn("cooldown", held.note)
        self.now += timedelta(minutes=self.cfg.signal.cooldown_minutes + 1)
        self.load(3, "2026-12-14T11:10:00")
        self.assertTrue(self.svc._evaluate(self.cfg).is_new)
        self.assertEqual(len(self.svc.store.signals()), 2)

    def test_auto_paper_trades_only_new_signals(self):
        res = self.svc._evaluate(replace(self.cfg, auto_paper=True))
        self.assertTrue(res.is_new)
        self.assertEqual(len(self.trader.open_positions()), 1)
        self.assertIn("Bought", res.note)
        self.svc._evaluate(replace(self.cfg, auto_paper=True, expiry_index=0, ml=replace(self.cfg.ml, entry_prob=0.6)))
        self.assertEqual(len(self.trader.open_positions()), 1)                       # no second order for the same signal

    def test_blocked_data_never_paper_trades(self):
        from unittest.mock import patch
        with patch("oci_service.data_block", lambda *a, **k: "Option-chain data is stale"):
            res = self.svc._evaluate(replace(self.cfg, auto_paper=True))
        self.assertEqual(res.signal.action, NO_TRADE)
        self.assertEqual(self.trader.open_positions(), [])
        self.assertEqual(self.svc.paper_enter(res), "There is no trade plan for the current signal")


class PriceEngineOptionFactorTests(unittest.TestCase):
    def test_option_bias_changes_only_recorded_candles(self):
        import signal_engine as se
        from analysis import _with_option_bias
        from config import AppConfig
        rng = np.random.default_rng(1)
        idx = pd.date_range("2026-12-10 09:15", periods=300, freq="5min", tz="Asia/Kolkata")
        c = 25000 + np.cumsum(rng.normal(0, 8, 300))
        raw = pd.DataFrame({"Open": c - 1, "High": c + 5, "Low": c - 5, "Close": c, "Volume": 1e5}, index=idx)
        cfg = AppConfig()
        d = se.prepare(raw, cfg)
        base = se.score_bars(d, cfg, 5)
        out = se.score_bars(_with_option_bias(d, {idx[-1].strftime("%Y-%m-%d %H:%M"): (0.9, 0.1)}), cfg, 5)
        self.assertTrue(np.allclose(base.bull_score.iloc[:-1], out.bull_score.iloc[:-1]))
        self.assertGreater(out.bull_score.iloc[-1], base.bull_score.iloc[-1])
        self.assertLess(out.bear_score.iloc[-1], base.bear_score.iloc[-1])

    def test_washout_bounce_gives_a_call_signal_only_when_reversal_is_on(self):
        import dataclasses
        import signal_engine as se
        from config import AppConfig
        n = 225
        idx = pd.DatetimeIndex([d0 + pd.Timedelta(minutes=5 * i) for d0 in pd.date_range("2026-12-08 09:15", periods=3, freq="D", tz="Asia/Kolkata")
                                for i in range(75)])
        c = 25900 - np.arange(n) * 2.0
        c[120:] = c[119] - 6 * np.arange(1, n - 119) * 0 + 0   # flat after the drop
        c[120] = c[119] - 150                                   # washout candle
        c[121] = c[120] + 60
        c[122] = c[121] + 25
        c[123:] = c[122]
        hi, lo, op = c + 4, c - 4, np.r_[c[0], c[:-1]]
        lo[120] = c[120] - 40
        raw = pd.DataFrame({"Open": op, "High": np.maximum(hi, op), "Low": lo, "Close": c, "Volume": 1e5}, index=idx)
        off = dataclasses.replace(AppConfig(), signal=dataclasses.replace(AppConfig().signal, reversal_enabled=False))
        on = dataclasses.replace(off, signal=dataclasses.replace(off.signal, reversal_enabled=True, reversal_strict=False))
        d = se.prepare(raw, on)
        rev = se.score_bars(d, on, 5)
        self.assertTrue(rev["bull_reversal"].iloc[120:126].any())
        self.assertNotIn("bull_reversal", se.score_bars(d, off, 5).columns)
        # strict mode also wants a hammer/engulfing candle and a volume spike
        strict = dataclasses.replace(off, signal=dataclasses.replace(off.signal, reversal_enabled=True))
        self.assertFalse(se.score_bars(d, strict, 5)["bull_reversal"].iloc[120:126].any())
        raw2 = raw.copy()
        raw2.iloc[121, raw2.columns.get_loc("Volume")] = 1e6
        raw2.iloc[121, raw2.columns.get_loc("Open")] = raw2["Close"].iloc[120] + 2
        raw2.iloc[121, raw2.columns.get_loc("Low")] = raw2["Close"].iloc[120] - 80
        d2 = se.prepare(raw2, strict)
        self.assertTrue(se.score_bars(d2, strict, 5)["bull_reversal"].iloc[120:126].any())


    def test_backtest_frame_attaches_option_bias_only_where_given(self):
        from datetime import date
        from backtesting import backtest_frame
        from config import AppConfig
        from config import AppConfig
        n = 160
        idx = pd.DatetimeIndex([d0 + pd.Timedelta(minutes=5 * i) for d0 in pd.date_range("2026-12-08 09:15",         periods=2, freq="D")
                                for i in range(80)])
        c = 25900 + np.cumsum(np.random.default_rng(1).normal(0, 6, len(idx)))
        raw = pd.DataFrame({"Open": c, "High": c + 5, "Low": c - 5, "Close": c, "Volume": 1e5}, index=idx)
        key = idx[100].strftime("%Y-%m-%d %H:%M")
        _, d = backtest_frame(raw, AppConfig(), 5, date(2026, 12, 8), date(2026, 12, 9), now=idx[-1] + pd.Timedelta(hours=1), option_bias={key: (0.9, 0.1)})
        self.assertEqual(int(d["opt_bull"].notna().sum()), 1)
        self.assertTrue(pd.notna(d["opt_bull"].iloc[100]))


if __name__ == "__main__":
    unittest.main()
