import unittest

from aicrypto.patterns import detect_entry_patterns


class EntryPatternTests(unittest.TestCase):
    def test_lookback_patterns_are_not_misattributed_to_latest_entry(self):
        candles = [
            {"open": 100.0, "high": 100.6, "low": 97.0, "close": 100.5},
            {"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.8},
            {"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.8},
            {"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.8},
            {"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.8},
        ]
        self.assertEqual(detect_entry_patterns(candles, window=5), [])

    def test_latest_closed_bar_detects_inside_bar_and_outside_bar(self):
        base={"open":100.0,"high":105.0,"low":95.0,"close":101.0}
        inside={"open":100.5,"high":104.0,"low":96.0,"close":102.0}
        names={x["name"] for x in detect_entry_patterns([base,inside],window=20)}
        self.assertIn("inside_bar",names)
        outside={"open":100.0,"high":106.0,"low":94.0,"close":103.0}
        names={x["name"] for x in detect_entry_patterns([base,outside],window=20)}
        self.assertIn("outside_bar",names)

    def test_three_candle_reversal_patterns_are_detected_on_latest_bar(self):
        candles=[
            {"open":105.0,"high":106.0,"low":99.0,"close":100.0},
            {"open":100.5,"high":101.0,"low":99.8,"close":100.2},
            {"open":100.0,"high":106.0,"low":99.5,"close":105.0}
        ]
        names={x["name"] for x in detect_entry_patterns(candles,window=20)}
        self.assertIn("morning_star",names)

    def test_latest_candle_pattern_is_attributed(self):
        candles = [
            {"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.8},
            {"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.8},
            {"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.8},
            {"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.8},
            {"open": 100.0, "high": 100.6, "low": 97.0, "close": 100.5},
        ]
        names = {row["name"] for row in detect_entry_patterns(candles, window=5)}
        self.assertIn("hammer_candidate", names)


if __name__ == "__main__":
    unittest.main()
