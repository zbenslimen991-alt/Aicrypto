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
