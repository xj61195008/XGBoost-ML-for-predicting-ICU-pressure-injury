"""Smoke-test the public app using synthetic examples only."""

import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest


APP = Path(__file__).resolve().parents[1] / "appnew.py"


class TestDemo(unittest.TestCase):
    def check_result(self, percent, category):
        self.assertFalse(self.app.exception)
        self.assertFalse(self.app.error)
        html = []
        for element in self.app.get("html"):
            body = element.proto.body
            html.append(body if isinstance(body, str) else body.value)
        fragment = "".join(html)
        self.assertIn(percent, fragment)
        self.assertIn(category, fragment)
        self.assertEqual(fragment.count('class="track"'), 10)

    def test_change_and_reset(self):
        self.app = AppTest.from_file(str(APP), default_timeout=25).run()
        self.check_result("35.87", "Below threshold")
        self.app.number_input(key="Days_in_ICU").set_value(0)
        self.app.button[0].click().run()
        self.check_result("26.19", "Below threshold")
        self.assertTrue(any("outside" in c.value for c in self.app.caption))
        self.app.number_input(key="Days_in_ICU").set_value(40)
        self.app.checkbox(key="Department_Transfer").check()
        self.app.button[0].click().run()
        self.check_result("70.06", "Above threshold")
        self.app.button[1].click().run()
        self.check_result("35.87", "Below threshold")


if __name__ == "__main__":
    unittest.main()
