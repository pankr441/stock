"""Groww login persistence: a refresh must not ask for the key again, and saved credentials must log in by themselves."""
import unittest
from datetime import datetime
from types import SimpleNamespace as NS
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

import groww_panel as gp


def _script() -> None:
    import streamlit as st

    import groww_panel
    groww_panel.restore_session()
    st.write("connected" if st.session_state.get("groww") is not None else "not connected")
    st.write("auto" if st.session_state.get("g_auto") else "manual")


def _run() -> AppTest:
    return AppTest.from_function(_script, default_timeout=30).run()


class TokenFreshness(unittest.TestCase):
    """Groww tokens expire at 06:00 IST."""

    def at(self, now):
        class Fake(datetime):
            @classmethod
            def now(cls, tz=None):
                return now.replace(tzinfo=tz)
        return Fake

    def test_token_from_before_the_6am_reset_is_stale(self):
        with patch.object(gp, "datetime", self.at(datetime(2026, 12, 14, 9, 0))):
            self.assertFalse(gp._token_fresh(datetime(2026, 12, 13, 17, 0)))
            self.assertTrue(gp._token_fresh(datetime(2026, 12, 14, 7, 30)))
            self.assertFalse(gp._token_fresh(None))

    def test_before_6am_yesterdays_evening_token_is_still_valid(self):
        with patch.object(gp, "datetime", self.at(datetime(2026, 12, 14, 5, 0))):
            self.assertTrue(gp._token_fresh(datetime(2026, 12, 13, 17, 0)))
            self.assertFalse(gp._token_fresh(datetime(2026, 12, 13, 5, 0)))


class RefreshKeepsLogin(unittest.TestCase):
    def setUp(self):
        gp._shared().clear()
        self.addCleanup(gp._shared().clear)

    def test_saved_credentials_log_in_automatically_and_a_refresh_reuses_the_client(self):
        client = NS(name="fake")
        with patch.object(gp, "_saved", return_value={"method": gp.TOTP_FLOW, "key": "k", "secret": "s"}), \
                patch.object(gp, "_authenticate", return_value=client) as auth:
            first = _run()
            self.assertEqual([m.value for m in first.markdown], ["connected", "auto"])
            with patch.object(gp, "_saved", return_value=None):
                second = _run()                                  # a browser refresh = a brand-new session
            self.assertEqual([m.value for m in second.markdown], ["connected", "manual"])
            self.assertEqual(auth.call_count, 1)                 # no second login

    def test_failed_auto_login_shows_an_error_and_is_not_retried_on_every_rerun(self):
        with patch.object(gp, "_saved", return_value={"method": gp.TOTP_FLOW, "key": "k", "secret": "s"}), \
                patch.object(gp, "_authenticate", side_effect=RuntimeError("bad key")) as auth:
            at = _run()
            self.assertEqual(at.markdown[0].value, "not connected")
            self.assertIn("Saved login failed", at.session_state["groww_error"])
            at.run()
            self.assertEqual(auth.call_count, 1)

    def test_nothing_saved_means_no_login_attempt(self):
        with patch.object(gp, "_saved", return_value=None), patch.object(gp, "_authenticate") as auth:
            self.assertEqual(_run().markdown[0].value, "not connected")
            auth.assert_not_called()


class PinCheck(unittest.TestCase):
    def tearDown(self):
        gp._shared().pop("pin_hash", None)

    def test_four_digit_pin(self):
        gp._shared().pop("pin_hash", None)
        self.assertFalse(gp.groww_pin_ready())
        self.assertFalse(gp.save_groww_pin("123"))
        self.assertTrue(gp.save_groww_pin("2580"))
        self.assertTrue(gp.verify_groww_pin("2580"))
        self.assertFalse(gp.verify_groww_pin("2581"))
        self.assertFalse(gp.verify_groww_pin("258"))
        self.assertFalse(gp.verify_groww_pin("25801"))


if __name__ == "__main__":
    unittest.main()
