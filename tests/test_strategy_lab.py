import unittest

from aicrypto.strategy_lab import backtest_pattern_strategies


class StrategyLabTests(unittest.TestCase):
    def test_pattern_rules_are_walk_forward_tested_on_future_candles(self):
        candles = []
        for i in range(300):
            if i % 10 == 5:
                candle = {"open": 100.0, "high": 100.6, "low": 97.0,
                          "close": 100.5, "volume": 1000.0}
            elif i % 10 == 6:
                candle = {"open": 100.0, "high": 104.0, "low": 99.5,
                          "close": 103.5, "volume": 1500.0}
            else:
                candle = {"open": 100.0, "high": 101.0, "low": 99.0,
                          "close": 100.8, "volume": 1000.0}
            candles.append(candle)
        result = backtest_pattern_strategies(
            {"BTC-USDT": {"1H": candles}},
            {"BTC-USDT": {"quote_volume_24h": 1000000}},
            timeframes=("1H",)
        )
        hammer = next(x for x in result["strategies"] if x["strategy"] == "hammer_candidate")
        self.assertEqual(result["status"], "observed")
        self.assertEqual(len(hammer["folds"]), 3)
        self.assertEqual(hammer["status"], "validated_candidate")
        self.assertGreaterEqual(hammer["trades"], 15)
        self.assertEqual(hammer["promotion"], "manual_champion_comparison_required")


if __name__ == "__main__":
    unittest.main()
