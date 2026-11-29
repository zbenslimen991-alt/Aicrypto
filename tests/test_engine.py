import unittest
from types import SimpleNamespace

from aicrypto.engine import _quality_entry_tier


class QualityEntryTierTests(unittest.TestCase):
    def setUp(self):
        self.cfg = SimpleNamespace(
            min_signal_score=0.64,
            watch_min_signal_score=0.66,
            watch_min_quality_score=62.0,
            max_signal_spread_pct=0.005,
            min_quote_volume_24h=30000.0,
        )
        self.watch = {
            "decision": "watch", "quality_score": 64.0,
            "top_of_book_spread_pct": 0.001,
            "quote_volume_24h_usdt": 100000.0,
            "trend": {"status": "mixed"},
            "higher_timeframe": {"status": "mixed"},
            "realized_volatility_20": 0.025,
        }

    def test_moderate_watch_can_enter_as_cautious(self):
        self.assertEqual(_quality_entry_tier(self.watch, 0.67, self.cfg), "CAUTIOUS")

    def test_strong_pass_keeps_standard_tier(self):
        quality = {"decision": "pass"}
        self.assertEqual(_quality_entry_tier(quality, 0.65, self.cfg), "STANDARD")

    def test_watch_below_score_is_blocked(self):
        self.assertIsNone(_quality_entry_tier(self.watch, 0.65, self.cfg))

    def test_watch_with_unknown_spread_is_blocked(self):
        quality = {**self.watch, "top_of_book_spread_pct": None}
        self.assertIsNone(_quality_entry_tier(quality, 0.70, self.cfg))

    def test_watch_with_bearish_higher_timeframe_is_blocked(self):
        quality = {**self.watch, "higher_timeframe": {"status": "bearish"}}
        self.assertIsNone(_quality_entry_tier(quality, 0.70, self.cfg))

    def test_watch_with_insufficient_liquidity_is_blocked(self):
        quality = {**self.watch, "quote_volume_24h_usdt": 10000.0}
        self.assertIsNone(_quality_entry_tier(quality, 0.70, self.cfg))

    def test_watch_with_extreme_volatility_is_blocked(self):
        quality = {**self.watch, "realized_volatility_20": 0.05}
        self.assertIsNone(_quality_entry_tier(quality, 0.70, self.cfg))


if __name__ == "__main__":
    unittest.main()
